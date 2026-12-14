"""Optional fla-core 0.6.1 benchmark. Time the attention core, including both VJPs."""
import json
import statistics
from pathlib import Path
from time import perf_counter

import fla
import torch
import torch.nn.functional as F
import triton

from lab.flash_transport import transform, finish
from lab.kpa_linear import linear_fla, read_sums
from lab.kpa_transport import pack


def sample(b, h, t):
    return [torch.randn(s, dtype=torch.bfloat16, device='cuda', requires_grad=True)
            for s in [(b, h, t, 64)]*3+[(b, t, h)]]


def check():
    xs = sample(2, 3, 513)
    y, state = linear_fla(*xs, return_state=True)
    q, k, v, g = [x.detach().float().requires_grad_() for x in xs]
    w = ((q.sigmoid() @ k.sigmoid().transpose(-1, -2))/16).tril()
    ref = read_sums(w @ pack(v), g)
    delta = torch.randn_like(y)
    grads = torch.autograd.grad(y, xs, delta)
    expected = torch.autograd.grad(ref, (q, k, v, g), delta.float())
    errors = [((a.float()-b).norm()/b.norm()).item() for a, b in zip((y, *grads), (ref, *expected))]
    with torch.no_grad():
        q, k, v, g = xs
        def part(s):
            return [u[:, :, s].contiguous() for u in (q, k, v)]+[g[:, s].contiguous()]
        left, carry = linear_fla(*part(slice(None, 255)), return_state=True)
        right, _ = linear_fla(*part(slice(255, None)), state=carry)
        diff = (torch.cat((left, right), 1).float()-y.float()).norm()/y.float().norm()
    return dict(relative_l2=errors, split_l2=diff.item(), state=list(state.shape),
                dtype=str(state.dtype), bytes_per_head=state.element_size()*state.size(-1)*state.size(-2))


def bench(t):
    b, h = max(1, 8192//t), 12
    q, k, v, g = sample(b, h, t)
    delta = torch.randn_like(v.transpose(1, 2).contiguous())

    def step(mode):
        if mode == 'linear':
            y = linear_fla(q, k, v, g)[0]
        else:
            z = F.scaled_dot_product_attention(q, k, transform(v) if mode == 'transport' else v,
                                               is_causal=True)
            y = finish(z, g, mode) if mode != 'base' else z.transpose(1, 2).contiguous()
        torch.autograd.grad(y, (q, k, v) if mode == 'base' else (q, k, v, g), delta)

    modes = ['base', 'gate', 'transport', 'linear']
    ms = {m: [] for m in modes}
    for mode in modes:
        for _ in range(4):
            step(mode)
    torch.cuda.synchronize()
    n = 6 if t < 16384 else 2
    for i in range(8):
        j = i % 4
        for mode in modes[j:]+modes[:j]:
            start = perf_counter()
            for _ in range(n):
                step(mode)
            torch.cuda.synchronize()
            ms[mode].append((perf_counter()-start)*1000/n)
    med = {m: statistics.median(v) for m, v in ms.items()}
    print(t, med, flush=True)
    return dict(t=t, b=b, h=h, repeats=n, ms=ms, median=med)


def main():
    torch.manual_seed(4553)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = Path('out/fla.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, triton=triton.__version__, fla=fla.__version__,
                  check=check(), rows=[])
    print(result, flush=True)
    path.write_text(json.dumps(result, allow_nan=False))
    for t in (512, 2048, 8192, 16384, 32768):
        result['rows'].append(bench(t))
        path.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
