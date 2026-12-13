"""Compare TANGENT implementations after training, without changing training results."""
import argparse
from pathlib import Path

import torch
import triton

from scripts.kpa_depth import LINEAR
from scripts.kpa_local_ablation import compare
from scripts.kpa_budget import DEVICE, write
from tests.test_local_gain import parity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out"))
    out = p.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    record = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, triton=triton.__version__, parity={}, timing=[])
    for dtype in (torch.float32, torch.bfloat16):
        for t in (1, 73, 512):
            errors = parity("tangent", DEVICE, dtype, t)
            record["parity"][f"{dtype}_{t}"] = errors
            print(dtype, t, errors, flush=True)
            write(out, "tangent", record)
    for length in (512, 2048):
        row = compare(LINEAR, length)
        record["timing"].append(row)
        print(length, row["tok_s"], flush=True)
        write(out, "tangent", record)


if __name__ == "__main__":
    main()
