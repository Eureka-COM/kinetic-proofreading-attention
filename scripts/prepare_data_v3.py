#!/usr/bin/env python3
"""Prepare public Suite V3 datasets (WikiText-103 raw & GSM8K) as GPT-2 BPE uint16 + zstd."""
from pathlib import Path
import urllib.request
import numpy as np
import pyarrow.parquet as pq
import tiktoken
import zstandard as zstd

OUT_DIR = Path(__file__).resolve().parent.parent / "data_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "wt103_train_0": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/0.parquet",
    "wt103_train_1": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/1.parquet",
    "wt103_val": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/validation/0.parquet",
    "wt103_test": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/test/0.parquet",
    "gsm8k_train": "https://huggingface.co/api/datasets/openai/gsm8k/parquet/main/train/0.parquet",
    "gsm8k_test": "https://huggingface.co/api/datasets/openai/gsm8k/parquet/main/test/0.parquet",
}


def download_parquet(name: str, url: str) -> Path:
    dst = OUT_DIR / f"{name}.parquet"
    if not dst.exists():
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, dst)
    return dst


def save_zst_uint16(arr: np.ndarray, path: Path) -> None:
    cctx = zstd.ZstdCompressor(level=3)
    path.write_bytes(cctx.compress(arr.astype(np.uint16).tobytes()))
    print(f"Wrote {path.name}: {arr.size:,} tokens ({path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    # WikiText-103
    wt_train_ids = []
    for k in ("wt103_train_0", "wt103_train_1"):
        tbl = pq.read_table(download_parquet(k, URLS[k]))
        for txt in tbl["text"].to_pylist():
            if txt:
                wt_train_ids.extend(enc.encode_ordinary(txt))
    wt_train = np.array(wt_train_ids, dtype=np.uint16)
    save_zst_uint16(wt_train, OUT_DIR / "wt103_train.bin.zst")
    save_zst_uint16(wt_train[:30_000_000], OUT_DIR / "wt103_train_30m.bin.zst")

    for split in ("wt103_val", "wt103_test"):
        tbl = pq.read_table(download_parquet(split, URLS[split]))
        ids = []
        for txt in tbl["text"].to_pylist():
            if txt:
                ids.extend(enc.encode_ordinary(txt))
        save_zst_uint16(np.array(ids, dtype=np.uint16), OUT_DIR / f"{split}.bin.zst")

    # GSM8K
    for split in ("gsm8k_train", "gsm8k_test"):
        tbl = pq.read_table(download_parquet(split, URLS[split]))
        ids = []
        for q, a in zip(tbl["question"].to_pylist(), tbl["answer"].to_pylist()):
            ids.extend(enc.encode_ordinary(f"Question: {q}\nAnswer: {a}\n"))
            ids.append(eot)
        save_zst_uint16(np.array(ids, dtype=np.uint16), OUT_DIR / f"{split}.bin.zst")


if __name__ == "__main__":
    main()
