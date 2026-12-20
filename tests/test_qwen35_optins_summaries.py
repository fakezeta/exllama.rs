#!/usr/bin/env python3
"""Model-free checks for long-context, vision, and grouped artifact analyzers."""
import ast
import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib


ROOT = Path(__file__).parent
SINGLE_MODES = ("baseline", "cpu-embed", "long-pair-s4", "long-pair-cpu-s4")
GROUP_MODES = ("baseline", "cpu-embed", "long-pair", "long-pair-cpu")


def dispatch_log(mode):
    log = ""
    if mode in ("cpu-embed", "long-pair-cpu-s4", "long-pair-cpu"):
        log += "experimental CPU embedding active\n"
    if mode in ("long-pair-s4", "long-pair-cpu-s4", "long-pair", "long-pair-cpu"):
        log += "experimental paired gate/up GEMV dispatched\nexperimental long-K FP32 GEMV 17408x5120 enabled (split=4)\n"
    return log


def write_fixture(root, kind, broken=False):
    modes = GROUP_MODES if kind == "grouped" else SINGLE_MODES
    for mode in modes:
        for run in range(2):
            name = root / f"27B-{mode}-{run}"
            grouped = kind == "grouped"
            prompt = 1886 if kind == "long" else 87
            completion = 64 if kind == "vision" else 128
            result = {"ids": [5] * completion, "logprobs": [], "reason": "length",
                      "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}
            data = {"mtp": False, "long_context": kind == "long", "image_input": kind == "vision",
                    "context_size": 4096 if kind == "long" else 1024, "grouped_requested": grouped,
                    "results": [result] * (2 if grouped else 1), "peak_mib": 1,
                    "retained_mib": 1, "tokens_per_second": 1.0,
                    "memory_samples": [{"host_system": {"available_phys": 8 * 1024**3},
                                        "host_process": {"working_set": 1}}]}
            log = dispatch_log(mode)
            if grouped:
                log += "[init] cross-request decode batching enabled\n"
                if not (broken and mode == "baseline" and run == 0):
                    log += "[batch] completed grouped decode lanes=2\n"
            else:
                if kind == "vision":
                    log += "[init] vision tower on CPU (folded f32)\n"
                    if broken and mode == "baseline" and run == 0:
                        data["image_input"] = False
                if kind == "long" and broken and mode == "baseline" and run == 0:
                    data["results"][0]["usage"]["prompt_tokens"] = 20
                log += "[done] 1 tokens in 1.0s  (1.00 tok/s)  (prefill 1.00s, decode 1.00s)\n" * 2
            name.with_suffix(".json").write_text(json.dumps(data))
            name.with_suffix(".log").write_text(log)


class SummaryTest(unittest.TestCase):
    def run_summary(self, kind, broken=False):
        names = {"long": "qwen35_long_context_summary.py", "vision": "qwen35_vision_optins_summary.py", "grouped": "qwen35_grouped_optins_summary.py"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_fixture(root, kind, broken)
            return subprocess.run([sys.executable, str(ROOT / names[kind]), str(root)], capture_output=True, text=True)

    def test_valid(self):
        for kind in ("long", "vision", "grouped"):
            with self.subTest(kind=kind):
                result = self.run_summary(kind)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("TOTAL baseline", result.stdout)

    def test_rejects_missing_evidence(self):
        for kind in ("long", "vision", "grouped"):
            with self.subTest(kind=kind):
                result = self.run_summary(kind, broken=True)
                self.assertNotEqual(result.returncode, 0)

    def test_synthetic_png_has_valid_chunks_and_pixels(self):
        script = ROOT / "qwen35_import_serving_ab.py"
        module = ast.parse(script.read_text())
        function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "synthetic_image_url")
        scope = {"base64": base64, "struct": struct, "zlib": zlib}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), scope)
        url = scope["synthetic_image_url"]()
        self.assertTrue(url.startswith("data:image/png;base64,"))
        png = base64.b64decode(url.split(",", 1)[1], validate=True)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        offset, chunks = 8, []
        while offset < len(png):
            size = struct.unpack(">I", png[offset:offset + 4])[0]
            kind = png[offset + 4:offset + 8]
            payload = png[offset + 8:offset + 8 + size]
            crc = struct.unpack(">I", png[offset + 8 + size:offset + 12 + size])[0]
            self.assertEqual(crc, zlib.crc32(kind + payload) & 0xFFFFFFFF)
            chunks.append((kind, payload))
            offset += 12 + size
        self.assertEqual([kind for kind, _ in chunks], [b"IHDR", b"IDAT", b"IEND"])
        self.assertEqual(struct.unpack(">II", chunks[0][1][:8]), (56, 56))
        self.assertEqual(len(zlib.decompress(chunks[1][1])), 56 * (1 + 56 * 3))


if __name__ == "__main__":
    unittest.main()
