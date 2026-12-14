"""Bounded positive binding with constant recurrent state, optional fla-core backend."""
import torch
import torch.nn.functional as F

from lab.kpa_transport import pack, prior_read


def read_sums(z, logits):
    """Unnormalized source sums, so the free-state term is 1, not 1/t."""
    g = logits.transpose(1, 2).sigmoid().unsqueeze(-1)
    a, m = z[..., -2:].split(1, dim=-1)
    return F.pad(z[..., :-2]*(3*g/(1+a+(1+g)*m)), (0, 2)).transpose(1, 2)


def recurrent(q, k, v, logits, state=None, *, prior=False):
    """Portable reference, B,H,T,D inputs, B,T,H logits. State has B,H,D,D entries."""
    if q.dtype in (torch.float16, torch.bfloat16):
        q, k, v, logits = (x.float() for x in (q, k, v, logits))
    q, k = 2*q.sigmoid(), 2*k.sigmoid()
    x = pack(v)
    if state is None:
        state = q.new_zeros(*q.shape[:2], q.size(-1), v.size(-1))
    outputs = []
    for i in range(q.size(2)):
        state = state + k[:, :, i, :, None]*x[:, :, i, None, :]
        outputs.append((q[:, :, i, None, :] @ state) / q.size(-1))
    readout = prior_read if prior else read_sums
    return readout(torch.cat(outputs, 2), logits), state


def linear_fla(q, k, v, logits, state=None, *, return_state=False, prior=False):
    """Unnormalized FLA, carrying both burden terms in the value tensor."""
    from fla.ops.linear_attn import chunk_linear_attn
    from lab.flash_transport import finish, transform
    q, k = (2*x.transpose(1, 2).sigmoid().contiguous() for x in (q, k))
    x = transform(v).transpose(1, 2).contiguous()
    sums, state = chunk_linear_attn(q, k, x, scale=1./q.size(-1), normalize=False,
                                    initial_state=state, output_final_state=return_state)
    return finish(sums.transpose(1, 2), logits, "prior" if prior else "linear"), state
