"""A deterministic collision case and a long prefix precision check. No trained weights."""
import json
import math

import torch

from lab.kpa_transport import pack


def collision(length, amplitude=1.):
    """q has 32 +x and 32 -x coordinates. One k=q, the remaining keys equal -q."""
    odds = {"sdpa": math.exp(16*amplitude**2), "linear": math.cosh(amplitude)}
    return {k: r/(r+length-1) for k, r in odds.items()}


def precision(n=32768):
    """Compare the last output against a direct FP64 sum over all n keys."""
    rng = torch.Generator().manual_seed(353)
    q = torch.randn(64, generator=rng, dtype=torch.double)
    k, v = [torch.randn(n, 64, generator=rng, dtype=torch.double) for _ in range(2)]
    q, k = 2*q.sigmoid(), 2*k.sigmoid()
    z = pack(v)
    def finish(s):
        return 1.5*s[:-2]/(1+s[-2]+1.5*s[-1])
    ref = finish(((k @ q)/64) @ z)
    result = {}
    for dtype in (torch.float32, torch.bfloat16):
        state = torch.zeros(64, 64, dtype=dtype)
        for ki, zi in zip(k.float().split(64), z.float().split(64)):
            state = (state.float()+ki.T @ zi).to(dtype)
        out = finish((q.float() @ state.float()).double()/64)
        result[str(dtype)] = ((out-ref).norm()/ref.norm()).item()
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(dict(uniform_rates={t: collision(t) for t in (512, 2048, 8192, 32768)},
                          state_rounding_l2=precision()), indent=2))
