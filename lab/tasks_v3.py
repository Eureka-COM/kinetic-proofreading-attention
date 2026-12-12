"""Public dataset loader for Suite V3 (WikiText-103 & GSM8K tokenized with GPT-2 BPE, uint16 + zstd).
Provides:
  - Random-offset training batch sampling (reproducible per seed)
  - Full-split deterministic non-overlapping window evaluation (zero eval sampling noise)
"""
from pathlib import Path
import numpy as np
import torch
import zstandard as zstd


def load_zst_uint16(path: Path) -> np.ndarray:
    dctx = zstd.ZstdDecompressor()
    raw = dctx.decompress(path.read_bytes())
    return np.frombuffer(raw, dtype=np.uint16).copy()


class PublicTokenDataset:
    def __init__(self, bin_path: str, seq_len: int, seed: int = 42):
        self.path = Path(bin_path)
        self.seq_len = seq_len
        self.tokens = load_zst_uint16(self.path)
        self.n_tokens = int(self.tokens.size)
        assert self.n_tokens > seq_len + 2, f"Dataset too small: {self.n_tokens} <= {seq_len}"
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int, device: torch.device):
        max_start = self.n_tokens - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        seqs = np.stack([self.tokens[s : s + self.seq_len + 1] for s in starts], axis=0).astype(np.int64)
        t = torch.from_numpy(seqs).to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    def iter_eval_batches(self, batch_size: int, device: torch.device, max_windows: int = 0):
        """Deterministic non-overlapping contiguous windows across the full official split."""
        n_win = (self.n_tokens - 1) // self.seq_len
        if max_windows > 0:
            n_win = min(n_win, max_windows)
        for s_idx in range(0, n_win, batch_size):
            e_idx = min(n_win, s_idx + batch_size)
            chunk = [
                self.tokens[w * self.seq_len : (w + 1) * self.seq_len + 1]
                for w in range(s_idx, e_idx)
            ]
            arr = np.stack(chunk, axis=0).astype(np.int64)
            t = torch.from_numpy(arr).to(device, non_blocking=True)
            yield t[:, :-1], t[:, 1:]
