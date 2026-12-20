#!/usr/bin/env python3
"""Model-free checks for MTP A/B artifact validation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("qwen35_mtp_combo_summary.py")


def write_fixture(root, verify="packed", broken=None, bypass=False):
    entry = {"ids": [5], "logprobs": [{"token_id": 5, "top_logprobs": [{"token_id": 5, "logprob": -0.5}]}]}
    for mode in ("cpu-embed", "long-pair-cpu-s4"):
        for run in range(2):
            name = root / f"27B-{mode}-{run}"
            sample = {"host_system": {"available_phys": 8 * 1024**3}, "host_process": {"working_set": 1}}
            name.with_suffix(".json").write_text(json.dumps({"mtp": True, "mtp_verification": verify, "mtp_wddm_bypass": bypass, "peak_mib": 1, "results": [entry] * 3, "memory_samples": [sample] if bypass else None}))
            pair = mode != "cpu-embed"
            log = "[init] MTP enabled on GPU\n[gpu] experimental CPU embedding active\n"
            if bypass:
                log += "[mtp-memory] WDDM protection disabled\n"
            elif verify == "packed":
                log += "[mtp-memory] packed verification admitted\n"
            if pair:
                log += "experimental paired gate/up GEMV dispatched\nexperimental long-K FP32 GEMV 17408x5120 enabled (split=4)\n"
            batches = 1 if verify == "packed" else 0
            proposed = 0 if broken == (mode, run) else 2
            log += (f"[mtp] accepted 1/{proposed} draft tokens, {batches} target batches, 0 cooldown steps\n[done] 1 tokens in 1.0s  (1.00 tok/s)\n") * 4
            name.with_suffix(".log").write_text(log)


class MtpSummaryTest(unittest.TestCase):
    def run_summary(self, verify, broken=None, bypass=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_fixture(root, verify, broken, bypass)
            command = [sys.executable, str(SCRIPT), str(root), "--verify", verify]
            if bypass:
                command.append("--wddm-bypass")
            return subprocess.run(command, capture_output=True, text=True)

    def test_packed(self):
        result = self.run_summary("packed")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("COMBINED_VS_CPU_MTP", result.stdout)

    def test_eager(self):
        result = self.run_summary("eager")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_wddm_bypass(self):
        result = self.run_summary("packed", bypass=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("host_min_available_mib=8192", result.stdout)

    def test_rejects_zero_proposals(self):
        result = self.run_summary("packed", ("cpu-embed", 0))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unexpected draft/verification work", result.stderr)


if __name__ == "__main__":
    unittest.main()
