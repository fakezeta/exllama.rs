#!/usr/bin/env python3
"""Summarize controlled eager/packed fixed-history dtype diagnostic results."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for state in ("fp16", "fp32"):
        for activation in ("fp16", "fp32"):
            path = args.root / f"{state}-{activation}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["recurrent_state"] != state or data["eager_activations"].lower() != activation.replace("fp", "f"):
                raise ValueError(f"{path}: unexpected dtype metadata")
            eager, packed = data["results"]
            if eager["mode"] != "eager" or packed["mode"] != "packed" or eager["block"] != packed["block"] or eager["drafts"] != packed["drafts"]:
                raise ValueError(f"{path}: paths do not use the same target block and drafts")
            if packed["initial_linear_state_max_abs"] != 0 or packed["initial_kv_max_abs"] != 0:
                raise ValueError(f"{path}: reconstructed starting states differ")
            layers = packed["linear_state_differences"]
            if len(layers) != 48:
                raise ValueError(f"{path}: expected 48 GDN layers")
            worst = max(layers, key=lambda x: x["max_abs"])
            print(f"state={state} activations={activation} eager_top={eager['top'][0]['id']} packed_top={packed['top'][0]['id']} "
                  f"eager_pair=({eager['candidate_3566']:.6f},{eager['candidate_20434']:.6f}) "
                  f"packed_pair=({packed['candidate_3566']:.6f},{packed['candidate_20434']:.6f}) "
                  f"logits_max={packed['logits_max_abs']:.6f} worst_state_layer={worst['linear_layer']} "
                  f"state_max={worst['max_abs']:.6f} state_rms={worst['rms']:.9f}")


if __name__ == "__main__":
    main()
