#!/usr/bin/env python3
"""Inventory Qwen3.5 EXL3 text projection shapes from safetensors headers.

Reads metadata only. Packed byte counts describe trellis storage per forward,
not measured device memory traffic, kernel time, or throughput.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    shards = sorted(args.checkpoint.glob("*.safetensors"))
    if not shards:
        raise SystemExit("no safetensors shards found")
    tensors = {}
    for path in shards:
        with path.open("rb") as stream:
            raw = stream.read(8)
            if len(raw) != 8:
                raise ValueError(f"truncated header in {path}")
            size = struct.unpack("<Q", raw)[0]
            header = json.loads(stream.read(size))
        for name, metadata in header.items():
            if name == "__metadata__":
                continue
            if name in tensors:
                raise ValueError(f"duplicate tensor {name}")
            tensors[name] = metadata
    prefix = "model.language_model."
    totals = defaultdict(lambda: {"count": 0, "trellis_bytes": 0})
    groups = defaultdict(lambda: {"count": 0, "trellis_bytes": 0, "examples": []})
    category_counts = Counter()
    layers = set()
    for name, metadata in sorted(tensors.items()):
        if not name.startswith(prefix + "layers.") or not name.endswith(".trellis"):
            continue
        base = name.removesuffix(".trellis")
        components = base[len(prefix):].split(".")
        layers.add(int(components[1]))
        category = components[2]
        if category not in ("linear_attn", "self_attn", "mlp"):
            category_counts[category] += 1
            continue
        suh, svh = tensors[base + ".suh"], tensors[base + ".svh"]
        if len(suh["shape"]) != 1 or len(svh["shape"]) != 1:
            raise ValueError(f"unexpected scale shape for {base}")
        k, n = suh["shape"][0], svh["shape"][0]
        shape = metadata["shape"]
        if len(shape) != 3 or shape[:2] != [k // 16, n // 16]:
            raise ValueError(f"unexpected trellis geometry for {base}: {shape}")
        markers = [marker for marker in ("mul1", "mcg", "3inst") if base + "." + marker in tensors]
        if len(markers) != 1:
            raise ValueError(f"unexpected codebook markers for {base}: {markers}")
        codebook = markers[0]
        words = shape[2]
        if words % 8:
            raise ValueError(f"unexpected bitrate for {base}")
        bpw = words / 16
        size = metadata["data_offsets"][1] - metadata["data_offsets"][0]
        eligible_import = codebook == "mul1" and words == 64 and 128 <= k <= 8192 and n >= 128 and k % 128 == n % 128 == 0
        key = (category, k, n, words, codebook, eligible_import)
        group = groups[key]
        group["count"] += 1
        group["trellis_bytes"] += size
        if len(group["examples"]) < 2:
            group["examples"].append(base)
        for label in ("all", category, "import_eligible" if eligible_import else "import_ineligible"):
            totals[label]["count"] += 1
            totals[label]["trellis_bytes"] += size
    if not layers or not groups:
        raise ValueError("no packed Qwen3.5 text layers found")
    rows = [dict(category=category, k=k, n=n, words=words, bpw=words / 16,
                 codebook=codebook, import_eligible=eligible, **values)
            for (category, k, n, words, codebook, eligible), values in groups.items()]
    rows.sort(key=lambda row: row["trellis_bytes"], reverse=True)
    result = {"checkpoint": str(args.checkpoint), "shards": len(shards),
              "layers": sorted(layers), "totals": dict(totals),
              "other_packed_categories": dict(category_counts), "groups": rows}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"checkpoint={args.checkpoint} shards={len(shards)} layers={len(layers)}")
    for label, item in sorted(totals.items()):
        print(f"{label}: count={item['count']} trellis_mib={item['trellis_bytes'] / 2**20:.1f}")
    for row in rows[:15]:
        print(f"{row['category']} {row['k']}x{row['n']} {row['bpw']:g}bpw {row['codebook']} "
              f"count={row['count']} trellis_mib={row['trellis_bytes'] / 2**20:.1f} "
              f"import_eligible={row['import_eligible']}")


if __name__ == "__main__":
    main()
