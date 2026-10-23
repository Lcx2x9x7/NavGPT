#!/usr/bin/env python
"""Create a fixed random instruction-level annotation subset for smoke tests."""
import argparse
import json
import random
from pathlib import Path


def main():
    repo_root = Path(__file__).resolve().parents[2]
    default_input = repo_root / "datasets/R2R/annotations/R2R_val_unseen_instr_0.json"
    default_output = repo_root / "datasets/R2R/annotations/R2R_val_unseen_instr_0_smoke30.json"

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    if args.count > len(data):
        raise ValueError(f"count={args.count} exceeds input size={len(data)}")

    rng = random.Random(args.seed)
    indices = sorted(rng.sample(range(len(data)), args.count))
    subset = [data[i] for i in indices]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(subset, indent=2, ensure_ascii=False) + "\n")

    instr_ids = [item.get("instr_id", f"idx:{i}") for i, item in zip(indices, subset)]
    print(f"Wrote {len(subset)} examples to {args.output}")
    print("Selected instr_ids:")
    print("\n".join(instr_ids))


if __name__ == "__main__":
    main()
