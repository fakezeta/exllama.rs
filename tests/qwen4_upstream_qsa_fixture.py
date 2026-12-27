#!/usr/bin/env python3
"""Optional CPU-only capture from pinned upstream QSA reference methods."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

PIN = "01194eba7a506a160ec9e05c8e172f2361a0b519"
SOURCES = {
    "exllamav3/modules/qsa_indexer.py": "6a4b6ebbd3d5cade60dc6bb8d27c400fb8d8dba8c4e3e2f719e58ad6890e9d12",
    "exllamav3/architecture/qwen4_exp.py": "4714e29f6a001ce7dd81edb7099bc026013961b491ab0486d387d6d98b4fc6eb",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=("baseline", "mixed-heads"), default="baseline")
    args = parser.parse_args()
    root = args.upstream.resolve()
    if any(digest(root / path) != expected for path, expected in SOURCES.items()):
        raise SystemExit("upstream QSA or architecture source does not match the declared pin")
    import torch
    import torch.nn.functional as F

    # Compile the actual reference methods verbatim, without importing the package:
    # its __init__ builds CUDA extensions even for CPU-only reference operations.
    source = root / "exllamav3/modules/qsa_indexer.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "QSAIndexer")
    names = {"block_scores", "token_mask", "select_indices_ref"}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in methods} == names
    isolated = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="Reference", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    namespace = {"torch": torch, "F": F}
    exec(compile(isolated, str(source), "exec"), namespace)
    indexer = namespace["Reference"]()
    indexer.compress_ratio = 4
    indexer.block_topk = 1
    indexer.scale = 1.0 / (2 ** 0.5)
    # Predeclared mixed-heads screen: CPU FP16 exact-binary-fraction inputs,
    # bsz=2, seq=10, heads=2, dim=2, three pools, past=1, stride=13,
    # ratio=4, budget=4. Both heads contribute positively to pools 0 and 2;
    # pool 1 has a negative second-head dot suppressed by ReLU. All visible
    # block scores are distinct, including every top-1 cutoff. Compare every
    # FP32 score with abs <= 1e-5 + 1e-5*abs(reference), every bool mask and
    # every padded int32 index exactly. No tie, GPU, cache, or decoder claim.
    if args.case == "mixed-heads":
        q_values = [1.5, 0.5, -0.5, 1.25]
        key_values = [1, 0.5, 0.5, -1, 0.25, 2]
    else:
        q_values = [1, 0, 0, 1]
        key_values = [1, 0, 2, 0, 3, 0]
    q = torch.tensor(q_values, dtype=torch.float16).reshape(1, 1, 2, 2).repeat(2, 10, 1, 1)
    pooled = torch.tensor(key_values, dtype=torch.float16).reshape(1, 3, 2).repeat(2, 1, 1)
    with torch.no_grad():
        scores = indexer.block_scores(q, pooled)
        mask = indexer.token_mask(q, pooled, past_len=1, total_len=12)
        indices = indexer.select_indices_ref(q, pooled, past_len=1, batch_stride=13)
    assert scores.dtype == torch.float32 and mask.dtype == torch.bool and indices.dtype == torch.int32
    result = {
        "upstream_commit": PIN,
        "source_sha256": digest(source), "architecture_sha256": SOURCES["exllamav3/architecture/qwen4_exp.py"],
        "python_sha256": digest(Path(sys.executable)), "torch_binary_sha256": digest(Path(torch._C.__file__)),
        "torch_version": torch.__version__, "device": "cpu",
        "input_dtype": "float16", "score_dtype": "float32", "index_dtype": "int32",
        "ratio": 4, "budget": 4, "past_len": 1, "batch_stride": 13,
        "q": q.tolist(), "pooled": pooled.tolist(), "scores": scores.tolist(),
        "mask": mask.tolist(), "indices": indices.tolist(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
