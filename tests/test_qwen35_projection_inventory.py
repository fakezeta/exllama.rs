#!/usr/bin/env python3
"""Model-free checks for the safetensors-header projection inventory."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("qwen35_projection_inventory.py")


def projection(prefix, k, n, words, codebook):
    return {
        prefix + ".suh": {"dtype": "F16", "shape": [k], "data_offsets": [0, k * 2]},
        prefix + ".svh": {"dtype": "F16", "shape": [n], "data_offsets": [0, n * 2]},
        prefix + "." + codebook: {"dtype": "I32", "shape": [], "data_offsets": [0, 4]},
        prefix + ".trellis": {"dtype": "I16", "shape": [k // 16, n // 16, words],
                              "data_offsets": [0, (k // 16) * (n // 16) * words * 2]},
    }


class InventoryTest(unittest.TestCase):
    def run_inventory(self, bad=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensors = {}
            for layer in (0, 1):
                tensors.update(projection(f"model.language_model.layers.{layer}.mlp.gate_proj", 5120, 17408, 64, "mul1"))
            tensors.update(projection("model.language_model.layers.0.mlp.down_proj", 17408, 5120, 64, "mul1"))
            tensors.update(projection("model.language_model.layers.0.self_attn.k_proj", 5120, 1024, 80, "mul1"))
            tensors.update(projection("model.language_model.layers.0.linear_attn.in_proj_qkv", 2048, 6144, 64, "mcg"))
            if bad:
                tensors["model.language_model.layers.0.self_attn.k_proj.trellis"]["shape"][0] = 1
            header = json.dumps(tensors).encode()
            (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
            result = subprocess.run([sys.executable, str(SCRIPT), str(root), str(root / "out.json")], capture_output=True, text=True)
            if bad:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("unexpected trellis geometry", result.stderr)
                return
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads((root / "out.json").read_text())
            self.assertEqual(data["layers"], [0, 1])
            self.assertEqual(data["totals"]["all"]["count"], 5)
            self.assertEqual(data["totals"]["import_eligible"]["count"], 2)
            self.assertEqual(data["totals"]["import_ineligible"]["count"], 3)
            self.assertEqual(sum(row["count"] for row in data["groups"]), 5)

    def test_inventory(self):
        self.run_inventory()

    def test_rejects_bad_geometry(self):
        self.run_inventory(bad=True)


if __name__ == "__main__":
    unittest.main()
