"""Offline SM120 compilation diagnostic for Triton 3.6. No runtime estimates."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

from lab import flash_kpa as f


def analyze(fn, variant, q, k):
    cs = dict(INV_SQRT_DS=.25, INV_DS=.0625, DS=16, DH=64, BLOCK_Q=q, BLOCK_K=k,
              DOT_PREC="tf32", USE_BF16=False, REUSE=variant != "legacy", FIXED=variant == "fixed")
    if "READ" in fn.arg_names:
        cs.update(READ="plain", SPAN=512)
    if "KEY_MAJOR" in fn.arg_names:
        cs["KEY_MAJOR"] = variant in ("key_major", "key_reduce")
        cs["PER_KEY"] = variant in ("reduce", "key_reduce")
    cs.update({x: 1 for x in fn.arg_names if x in ("stride_qd", "stride_vd", "stride_et")})
    sig = {x: "constexpr" if x in cs else "i32" if x.startswith("stride") or x in ("T", "NUM_K_BLKS")
           else "*fp32" for x in fn.arg_names}
    attrs = {(i,): [["tt.divisibility", 16]] for i, x in enumerate(fn.arg_names) if sig[x] == "*fp32"}
    src = ASTSource(fn=fn, signature=sig, constexprs=cs, attrs=attrs)
    compiled = triton.compile(src, target=GPUTarget("cuda", 120, 32),
                              options=dict(num_warps=4, num_stages=2))
    binary = Path(triton.__file__).parent / "backends/nvidia/bin/cuobjdump"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tile.cubin"
        path.write_bytes(compiled.asm["cubin"])
        resources = subprocess.check_output([binary, "-res-usage", path], text=True)
        disasm = subprocess.check_output([binary, "-sass", path], text=True)
    return dict(variant=variant, kernel=fn.__name__, tile=[q, k],
                dynamic_shared=compiled.metadata.shared,
                resources={key: int(val) for key, val in re.findall(r"([A-Z]+):(\d+)", resources)},
                static_rcp=len(re.findall(r"MUFU\.RCP\b", disasm)),
                static_exp2=len(re.findall(r"MUFU\.EX2\b", disasm)))


if __name__ == "__main__":
    rows = []
    for var in ("legacy", "reuse", "fixed"):
        for kernel in (f._flash_kpa_fwd_kernel, f._flash_kpa_bwd_dq_kernel, f._flash_kpa_bwd_dkv_kernel):
            tiles = ((64, 64), (64, 32), (32, 64), (32, 32))
            for q, k in tiles:
                if var == "legacy" and (q, k) != ((64, 64) if "fwd" in kernel.__name__ else (64, 32)):
                    continue
                rows.append(analyze(kernel, var, q, k))
    print(json.dumps({"triton": triton.__version__, "rows": rows}, indent=2))
