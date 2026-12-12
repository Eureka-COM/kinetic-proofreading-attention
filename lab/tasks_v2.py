"""Suite V2 task generators (6 distinct capability arenas):
  1. real_lm (train/val split from real .bin.zst or fallback)
  2. continual (Domain A = real_lm train/val, Domain B = structured arithmetic/bracket rules)
  3. recall8 (8 KV pairs + 4 queries; cleanly learnable by 5M baseline in 800 steps)
  4. state_track (4 vars x 8 overwrite/add ops, mod-8 values; cleanly learnable in 800 steps)
  5. robust_neg (6 candidates - 5 excluded -> 1 survivor, plus 15% random corruption eval)
  6. order_anagram (4-symbol permutation / anagram + non-commutative swap sequence classification)
"""
import os
import numpy as np
import torch
from typing import Tuple, Optional

TOK_BOS = 384
TOK_SEP = 385
TOK_QUERY = 386
TOK_ASSIGN = 387
TOK_ADD = 388
TOK_EXCLUDE = 389
TOK_ANS = 390
TOK_PAD = 391
TOK_SWAP01 = 392
TOK_SWAP12 = 393
TOK_SWAP23 = 394
TOK_EVAL_POS = 395

KEY_BASE = 256  # 256..319
VAL_BASE = 320  # 320..383
SYM_BASE = 400  # 400..431 (for anagram / domain B)

class SuiteV2Sampler:
    def __init__(self, seq_len: int = 128, vocab_size: int = 512, bin_path: Optional[str] = None, seed: int = 42):
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)
        self.train_tokens = None
        self.val_tokens = None
        if bin_path and os.path.exists(bin_path):
            all_tok = self._load_bin(bin_path, vocab_size)
            split = int(len(all_tok) * 0.9)
            self.train_tokens = all_tok[:split]
            self.val_tokens = all_tok[split:]

    def _load_bin(self, path: str, vocab_size: int) -> np.ndarray:
        if path.endswith(".zst"):
            import zstandard as zstd
            with open(path, "rb") as f:
                raw = zstd.ZstdDecompressor().stream_reader(f).read(10_000_000)
        else:
            with open(path, "rb") as f:
                raw = f.read(10_000_000)
        arr = np.frombuffer(raw[: (len(raw) // 2) * 2], dtype=np.uint16).astype(np.int64)
        return arr % vocab_size

    def sample_real_lm(self, batch_size: int, device: torch.device, split: str = "train"):
        T = self.seq_len
        buf = self.train_tokens if split == "train" else self.val_tokens
        if buf is not None and len(buf) > T + 2:
            starts = self.rng.integers(0, len(buf) - T - 2, size=batch_size)
            seqs = np.stack([buf[s : s + T + 1] for s in starts], axis=0)
        else:
            seqs = np.zeros((batch_size, T + 1), dtype=np.int64)
            offset = 0 if split == "train" else 3
            for b in range(batch_size):
                cur = int(self.rng.integers(0, 64))
                for t in range(T + 1):
                    step = int(self.rng.choice([1, 2, 3, -1, 5], p=[0.4, 0.2, 0.15, 0.15, 0.1]))
                    cur = (cur + step + offset) % 64
                    seqs[b, t] = cur
        x = torch.from_numpy(seqs[:, :-1].copy()).to(device)
        y = torch.from_numpy(seqs[:, 1:].copy()).to(device)
        mask = torch.ones_like(y, dtype=torch.bool)
        return x, y, mask

    def sample_domain_b(self, batch_size: int, device: torch.device):
        """Distinct structured symbolic rule domain (token band 400..463) for continual learning shift."""
        T = self.seq_len
        seqs = np.zeros((batch_size, T + 1), dtype=np.int64)
        for b in range(batch_size):
            a = int(self.rng.integers(0, 16))
            d = int(self.rng.integers(1, 7))
            for t in range(T + 1):
                if t % 8 == 0:
                    a = int(self.rng.integers(0, 16))
                    d = int(self.rng.integers(1, 7))
                    tok = SYM_BASE + a
                elif t % 8 == 1:
                    tok = SYM_BASE + 16 + d
                elif t % 8 == 7:
                    tok = TOK_SEP
                else:
                    a = (a + d) % 32
                    tok = SYM_BASE + 32 + a
                seqs[b, t] = tok
        x = torch.from_numpy(seqs[:, :-1].copy()).to(device)
        y = torch.from_numpy(seqs[:, 1:].copy()).to(device)
        mask = torch.ones_like(y, dtype=torch.bool)
        return x, y, mask

    def sample_recall8(self, batch_size: int, device: torch.device, n_pairs: int = 8):
        T = self.seq_len
        x = np.full((batch_size, T), TOK_PAD, dtype=np.int64)
        y = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=np.bool_)
        for b in range(batch_size):
            # Repeat 2 independent episodes per 128-token sequence for dense signal
            pos = 0
            for _ in range(2):
                if pos + 34 >= T:
                    break
                keys = self.rng.choice(32, size=n_pairs, replace=False) + KEY_BASE
                vals = self.rng.integers(0, 32, size=n_pairs) + VAL_BASE
                x[b, pos] = TOK_BOS; pos += 1
                for k, v in zip(keys, vals):
                    x[b, pos] = k
                    x[b, pos + 1] = v
                    pos += 2
                x[b, pos] = TOK_SEP; pos += 1
                q_idxs = self.rng.choice(n_pairs, size=4, replace=False)
                for qi in q_idxs:
                    x[b, pos] = TOK_QUERY
                    x[b, pos + 1] = keys[qi]
                    y[b, pos + 1] = vals[qi]
                    mask[b, pos + 1] = True
                    x[b, pos + 2] = vals[qi]
                    pos += 3
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(mask).to(device)

    def sample_state_track(self, batch_size: int, device: torch.device):
        """4 vars (mod-8 values), 8 sequential overwrite/add ops -> 4 queries (2 episodes per seq)."""
        T = self.seq_len
        x = np.full((batch_size, T), TOK_PAD, dtype=np.int64)
        y = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=np.bool_)
        n_vars = 4
        for b in range(batch_size):
            pos = 0
            for _ in range(2):
                if pos + 52 >= T:
                    break
                state = self.rng.integers(0, 8, size=n_vars)
                x[b, pos] = TOK_BOS; pos += 1
                for v in range(n_vars):
                    x[b, pos] = KEY_BASE + v
                    x[b, pos + 1] = TOK_ASSIGN
                    x[b, pos + 2] = VAL_BASE + state[v]
                    pos += 3
                for _ in range(8):
                    v = int(self.rng.integers(0, n_vars))
                    if self.rng.random() < 0.5:
                        nv = int(self.rng.integers(0, 8))
                        state[v] = nv
                        x[b, pos] = KEY_BASE + v
                        x[b, pos + 1] = TOK_ASSIGN
                        x[b, pos + 2] = VAL_BASE + nv
                    else:
                        delta = int(self.rng.integers(1, 4))
                        state[v] = (state[v] + delta) % 8
                        x[b, pos] = KEY_BASE + v
                        x[b, pos + 1] = TOK_ADD
                        x[b, pos + 2] = VAL_BASE + delta
                    pos += 3
                x[b, pos] = TOK_SEP; pos += 1
                for v in range(n_vars):
                    x[b, pos] = TOK_QUERY
                    x[b, pos + 1] = KEY_BASE + v
                    y[b, pos + 1] = VAL_BASE + state[v]
                    mask[b, pos + 1] = True
                    x[b, pos + 2] = VAL_BASE + state[v]
                    pos += 3
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(mask).to(device)

    def sample_robust_neg(self, batch_size: int, device: torch.device, noise_rate: float = 0.0):
        """6 candidates - 5 excluded -> survivor, optionally corrupting context tokens at `noise_rate`."""
        T = self.seq_len
        x = np.full((batch_size, T), TOK_PAD, dtype=np.int64)
        y = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=np.bool_)
        for b in range(batch_size):
            pos = 0
            x[b, pos] = TOK_BOS; pos += 1
            for _ in range(6):
                if pos + 16 >= T:
                    break
                cands = self.rng.choice(24, size=6, replace=False) + VAL_BASE
                surv_idx = int(self.rng.integers(0, 6))
                survivor = cands[surv_idx]
                excluded = [c for i, c in enumerate(cands) if i != surv_idx]
                self.rng.shuffle(excluded)
                ep_start = pos
                for c in cands:
                    x[b, pos] = c; pos += 1
                x[b, pos] = TOK_EXCLUDE; pos += 1
                for e in excluded:
                    x[b, pos] = e; pos += 1
                if noise_rate > 0.0:
                    # Inject random corruption into candidate/excluded prefix (not ANS/target)
                    for p_idx in range(ep_start, pos):
                        if x[b, p_idx] != TOK_EXCLUDE and self.rng.random() < noise_rate:
                            x[b, p_idx] = int(self.rng.integers(0, 64))
                x[b, pos] = TOK_ANS
                y[b, pos] = survivor
                mask[b, pos] = True
                x[b, pos + 1] = survivor
                pos += 2
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(mask).to(device)

    def sample_order_anagram(self, batch_size: int, device: torch.device):
        """Non-commutative braid/swap permutation tracking over 4 distinct symbols (tests anagram & order sensitivity)."""
        T = self.seq_len
        x = np.full((batch_size, T), TOK_PAD, dtype=np.int64)
        y = np.full((batch_size, T), -100, dtype=np.int64)
        mask = np.zeros((batch_size, T), dtype=np.bool_)
        swaps = [(TOK_SWAP01, 0, 1), (TOK_SWAP12, 1, 2), (TOK_SWAP23, 2, 3)]
        for b in range(batch_size):
            pos = 0
            for _ in range(6):
                if pos + 18 >= T:
                    break
                arr = list(self.rng.choice(16, size=4, replace=False) + SYM_BASE)
                x[b, pos] = TOK_BOS; pos += 1
                for s in arr:
                    x[b, pos] = s; pos += 1
                # Apply 5 non-commutative adjacent braid swaps
                for _ in range(5):
                    tok_s, i, j = swaps[int(self.rng.integers(0, 3))]
                    arr[i], arr[j] = arr[j], arr[i]
                    x[b, pos] = tok_s; pos += 1
                x[b, pos] = TOK_SEP; pos += 1
                # Query 2 positions in final permuted array
                for q_pos in self.rng.choice(4, size=2, replace=False):
                    x[b, pos] = TOK_EVAL_POS
                    x[b, pos + 1] = KEY_BASE + int(q_pos)
                    y[b, pos + 1] = arr[int(q_pos)]
                    mask[b, pos + 1] = True
                    x[b, pos + 2] = arr[int(q_pos)]
                    pos += 3
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(mask).to(device)
