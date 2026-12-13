"""Cross TANGENT placement with RoPE width and test bounded reads at 125M."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from lab.kpa_local import TangentAttention

SEEDS = (19, 653, 2027)
PART = "KPA-TANGENT"
FULL = "KPA-TANGENT-FULL"
TOP = "KPA-TANGENT-TOP4"
BOTH = "KPA-TANGENT-FULL-TOP4"
GATE = "ABL-104-GATE"
METHODS = (BOTH, GATE, FULL, TOP, PART)
READS = ("reset", "plain", "window", "first", "second")


def read_mask(mode, length, width, device):
    """Keep the same number of visible keys, replacing the oldest once out of range."""
    if mode not in (*READS[2:], "fade") or width < 2:
        raise ValueError((mode, width))
    pos = torch.arange(length, device=device)
    distance = pos[:, None] - pos[None, :]
    if mode == "fade":
        # Log weights for the SDPA mask. The corresponding KPA intervention
        # multiplies the binding flux and load by exp(mask).
        excess = (distance+1-width).clamp_min(0)
        return (-4.0/width * excess).masked_fill(distance < 0, -torch.inf)
    mask = (distance >= 0) & (distance < width)
    if mode != "window":
        anchor = int(mode == "second")
        rows = pos[width+anchor:]
        mask[rows, rows-width+1] = False
        mask[rows, anchor] = True
    return mask


class BoundedRead(TorchFunctionMode):
    """Change only the causal SDPA read inside the evaluation context."""
    def __init__(self, mask):
        self.mask = mask
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.scaled_dot_product_attention:
            if (len(args) != 3 or not kwargs.get("is_causal") or kwargs.get("attn_mask") is not None
                    or args[0].size(-2) != self.mask.size(0) or torch.is_grad_enabled()):
                raise ValueError("expected a causal self-attention evaluation")
            self.calls += 1
            kwargs = dict(kwargs, is_causal=False, attn_mask=self.mask)
        return func(*args, **kwargs)


@torch.no_grad()
def evaluate(model, dataset, mode):
    device = model.tok_emb.weight.device
    model.eval()
    scores = []
    bounded = mode in (*READS[2:], "fade")
    if bounded:
        mask = read_mask(mode, 2048, 512, device)
    for x, y in dataset.iter_eval_batches(2, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if bounded:
                with BoundedRead(mask) as read:
                    logits = model(x)
                if read.calls != len(model.blocks):
                    raise RuntimeError("not all layers used the specified read")
            else:
                logits = model(x.reshape(-1, 512 if mode == "reset" else 2048))
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        scores.append(loss.reshape(-1, 4, 512).double().mean(-1))
    quarters = torch.cat(scores)
    return dict(n=quarters.size(0)*512, quarter_nll=quarters.mean(0).tolist(),
                tail_nll=quarters[:, 1:].mean(1).tolist())


def main():
    import numpy as np
    import triton
    from lab.tasks_v3 import PublicTokenDataset
    from run_bench_v3 import eval_full_split
    from scripts.kpa_budget import DEVICE, build, rotated, write
    from scripts.kpa_depth import LR, STEPS, train

    p = argparse.ArgumentParser()
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    p.add_argument("--data", type=Path, default=Path("data_v3"))
    p.add_argument("--out", type=Path, default=Path("out"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    seed = args.seed
    files = {s: args.data / f"wt103_{s}.bin.zst" for s in ("train", "val", "test")}
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               cuda=torch.version.cuda, seed=seed, steps=STEPS, lr=LR,
               sha256={s: hashlib.sha256(f.read_bytes()).hexdigest() for s, f in files.items()})
    stem = f"placement{seed}"
    path = args.out / f"{stem}.json"
    state = json.loads(path.read_text()) if path.exists() else dict(env=env, runs=[])
    if env != state["env"]:
        raise ValueError("different environment")
    write(args.out, stem, state)
    data, val, test = [PublicTokenDataset(f, 512) for f in files.values()]
    long_test = PublicTokenDataset(files["test"], 2048)
    for idea in rotated(METHODS, 2*SEEDS.index(seed)):
        if any(r["idea"] == idea for r in state["runs"]):
            continue
        print("start", idea, flush=True)
        model, opt, row = build(idea, "125m", 2048, seed, "short", LR)
        if state["runs"] and row["shared_sha256"] != state["runs"][0]["shared_sha256"]:
            raise ValueError("unmatched shared initialization")
        row["fused_layers"] = []
        row["rotary_dims"] = []
        for i, block in enumerate(model.blocks):
            layer = block.attn
            if isinstance(layer, TangentAttention):
                layer.use_fused_gain = True
                row["fused_layers"].append(i+1)
            cos = layer.rope_cos if idea == GATE else layer.cos
            row["rotary_dims"].append(2*cos.size(-1))
        data.rng = np.random.default_rng(seed*100+1)
        torch.cuda.reset_peak_memory_stats()
        train(model, opt, data, val, row)
        row["peak_mb"] = torch.cuda.max_memory_allocated()/1e6
        row["test"] = eval_full_split(model, test, 8, DEVICE, torch.bfloat16)
        row["context"] = {mode: evaluate(model, long_test, mode) for mode in READS}
        del model, opt
        state["runs"].append(row)
        write(args.out, stem, state)
        print("finished", idea, row["test"]["ppl"], round(row["sec"]), flush=True)
    print("complete", seed, flush=True)


if __name__ == "__main__":
    main()
