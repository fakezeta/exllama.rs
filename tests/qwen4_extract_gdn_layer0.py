#!/usr/bin/env python3
"""Copy the pinned Qwen4 layer-0 GDN tensors, byte-for-byte, into a small fixture.

Usage: python tests/qwen4_extract_gdn_layer0.py CHECKPOINT EMPTY_OUTPUT_DIR

Development-only. The extracted safetensors retains the original encoded tensor
payloads; no weights are requantized. It is not a loadable full decoder model.
"""
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

PINNED_CONFIG = "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02"
SHARDS = {
    "model-00001-of-00002.safetensors": "fc905b4b9fa552e844afdf670859df00068c1de74ed56b6f460fa26cf41a1b6d",
    "model-00002-of-00002.safetensors": "a159b427445ea7ac97945b6b4a24e5277a2920cd34c7af02d892979f95f4aac5",
}
BASE = "model.language_model.layers.0.linear_attn"
NAMES = [f"{BASE}.{name}" for name in (
    "in_proj_b.weight", "in_proj_a.weight", "A_log", "dt_bias", "conv1d.weight", "norm.weight",
)] + [f"{BASE}.{projection}.{suffix}"
     for projection in ("in_proj_qkv", "in_proj_z", "out_proj")
     for suffix in ("trellis", "suh", "svh", "mul1")]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: qwen4_extract_gdn_layer0.py CHECKPOINT EMPTY_OUTPUT_DIR")
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    if not out.is_dir() or any(out.iterdir()):
        raise RuntimeError("output directory must already exist and be empty")
    if digest(root / "config.json") != PINNED_CONFIG:
        raise RuntimeError("unexpected checkpoint config hash")
    for name, expected in SHARDS.items():
        if digest(root / name) != expected:
            raise RuntimeError(f"unexpected checkpoint shard hash: {name}")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    for name in NAMES:
        shard = index[name]
        if shard not in SHARDS:
            raise RuntimeError(f"unexpected source shard {shard}")
        if shard not in files:
            f = (root / shard).open("rb")
            header_len = struct.unpack("<Q", f.read(8))[0]
            if header_len > 100_000_000:
                raise RuntimeError("unexpectedly large safetensors header")
            header = json.loads(f.read(header_len))
            files[shard] = (f, 8 + header_len, header)

    records = []
    offset = 0
    for name in NAMES:
        file, base, header = files[index[name]]
        tensor = header[name]
        start, end = tensor["data_offsets"]
        if not (0 <= start <= end <= (root / index[name]).stat().st_size - base):
            raise RuntimeError(f"invalid offsets: {name}")
        length = end - start
        records.append((name, file, base + start, length, tensor["dtype"], tensor["shape"], offset))
        offset += length
    new_header = {name: {"dtype": dtype, "shape": shape, "data_offsets": [off, off + length]}
                  for name, _, _, length, dtype, shape, off in records}
    encoded = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    target = out / "model.safetensors"
    with target.open("xb") as dest:
        dest.write(struct.pack("<Q", len(encoded)))
        dest.write(encoded)
        for name, src, start, length, _, _, _ in records:
            src.seek(start)
            remaining = length
            while remaining:
                chunk = src.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise RuntimeError(f"truncated tensor {name}")
                dest.write(chunk)
                remaining -= len(chunk)
    # Independently re-read and compare each copied payload byte-for-byte;
    # only header/offset organization may differ from the original shard.
    with target.open("rb") as copied:
        data_base = 8 + len(encoded)
        for name, src, start, length, _, _, off in records:
            src.seek(start)
            copied.seek(data_base + off)
            remaining = length
            while remaining:
                count = min(1024 * 1024, remaining)
                original_chunk = src.read(count)
                copied_chunk = copied.read(count)
                if len(original_chunk) != count or original_chunk != copied_chunk:
                    raise RuntimeError(f"copied tensor does not match source: {name}")
                remaining -= count
    for src, _, _ in files.values():
        src.close()
    shutil.copyfile(root / "config.json", out / "config.json")
    metadata = {"source_config_sha256": PINNED_CONFIG, "source_shard_sha256": SHARDS,
                "copied_tensors": NAMES, "subset_sha256": digest(target)}
    (out / "fixture_provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("EXTRACT_COMPLETE", out, "sha256", metadata["subset_sha256"], flush=True)


if __name__ == "__main__":
    main()
