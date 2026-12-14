"""Verify or materialize the exact Python sources shipped for a triad run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT/"research"/"kpa_triad"/"manifests"


def sources(phase):
    patches = json.loads((DIR/"overrides.json").read_text())
    for line in (DIR/f"{phase}.sha256").read_text().splitlines():
        digest, name = line.split()
        p = Path(name)
        if p.suffix != ".py":
            continue
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(name)
        buf = (ROOT/p).read_bytes()
        if sha256(buf).hexdigest() != digest:
            lines = buf.decode().splitlines(keepends=True)
            for start, end, replacement in reversed(patches[digest]):
                lines[start:end] = [replacement]
            buf = "".join(lines).encode()
            if sha256(buf).hexdigest() != digest:
                raise ValueError(f"check out the archived revision to reproduce {p}")
        yield p, buf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("main", "speed", "disjoint", "extended"))
    parser.add_argument("--out", type=Path, help="create a new directory and copy verified Python files")
    args = parser.parse_args()
    files = dict(sources(args.phase))
    if args.out:
        args.out.mkdir()
        for path, data in files.items():
            dest = args.out/path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    print(args.phase, len(files), "Python file hashes verified")
