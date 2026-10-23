#!/usr/bin/env python
"""Compare two R2R NavGPT prediction files on the same split."""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


NAV_SRC = Path(__file__).resolve().parents[1]
REPO_ROOT = NAV_SRC.parent
sys.path.insert(0, str(NAV_SRC))

from data_utils import construct_instrs  # noqa: E402
from env import R2RNavBatch  # noqa: E402
from utils.data import ImageObservationsDB  # noqa: E402


METRIC_KEYS = [
    "sr",
    "spl",
    "nav_error",
    "oracle_error",
    "nDTW",
    "SDTW",
    "CLS",
    "action_steps",
]


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def build_env(root_dir: Path, split: str) -> R2RNavBatch:
    obs_dir = root_dir / "R2R" / "observations_list_summarized"
    obs_summary_dir = root_dir / "R2R" / "observations_summarized"
    obj_dir = root_dir / "R2R" / "objects_list"
    anno_dir = root_dir / "R2R" / "annotations"
    connectivity_dir = root_dir / "R2R" / "connectivity"
    navigable_dir = root_dir / "R2R" / "navigable"
    feat_db = ImageObservationsDB(str(obs_dir), str(obs_summary_dir), str(obj_dir))
    instrs = construct_instrs(str(anno_dir), "r2r", [split])
    return R2RNavBatch(
        feat_db,
        instrs,
        str(connectivity_dir),
        str(navigable_dir),
        batch_size=1,
        seed=0,
        name=split,
    )


def as_map(preds: Iterable[dict]) -> Dict[str, dict]:
    return {item["instr_id"]: item for item in preds}


def subset_in_order(pred_map: Dict[str, dict], ids: Iterable[str]) -> List[dict]:
    return [pred_map[i] for i in ids if i in pred_map]


def score_preds(env: R2RNavBatch, preds: List[dict]) -> Tuple[dict, Dict[str, dict]]:
    summary, _ = env.eval_metrics(preds)
    per_item = {}
    for item in preds:
        instr_id = item["instr_id"]
        scan, gt_path = env.gt_trajs[instr_id]
        per_item[instr_id] = env._eval_item(scan, item["trajectory"], gt_path)
    return summary, per_item


def detail_stats(detail: dict) -> dict:
    records = detail.get("conact_records") or []
    llm_observation = detail.get("llm_observation") or []
    parser_errors = len([
        r for r in records if r.get("record_type") == "parser_error"
    ])
    parser_errors += len([
        obs for obs in llm_observation
        if isinstance(obs, str) and "Invalid Format" in obs
    ])
    return {
        "memory_calls": len([
            r for r in records if r.get("record_type") == "context_action"
        ]),
        "rejected_memory": len([
            r for r in records if r.get("record_type") == "context_action_rejected"
        ]),
        "nav_calls": len([
            r for r in records if r.get("record_type") == "navigation_action"
        ]),
        "parser_errors": parser_errors,
        "llm_output": detail.get("llm_output", ""),
    }


def fmt(value: float) -> str:
    return f"{value:.2f}"


def print_summary(name: str, summary: dict) -> None:
    values = "  ".join(f"{key}={fmt(summary[key])}" for key in METRIC_KEYS)
    print(f"{name}: {values}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-preds", type=Path, required=True)
    parser.add_argument("--method-preds", type=Path, required=True)
    parser.add_argument("--method-detail", type=Path)
    parser.add_argument("--split", default="R2R_val_unseen_instr_0_smoke30")
    parser.add_argument("--root-dir", type=Path, default=REPO_ROOT / "datasets")
    args = parser.parse_args()

    base_preds = load_json(args.base_preds)
    method_preds = load_json(args.method_preds)
    base_map = as_map(base_preds)
    method_map = as_map(method_preds)
    common_ids = [item["instr_id"] for item in method_preds if item["instr_id"] in base_map]
    if not common_ids:
        raise SystemExit("No common instr_id found between the two prediction files.")

    env = build_env(args.root_dir, args.split)
    base_common = subset_in_order(base_map, common_ids)
    method_common = subset_in_order(method_map, common_ids)
    base_summary, base_scores = score_preds(env, base_common)
    method_summary, method_scores = score_preds(env, method_common)

    print(f"Compared {len(common_ids)} common predictions on {args.split}\n")
    print_summary("base", base_summary)
    print_summary("method", method_summary)
    print(
        "delta(method-base): "
        + "  ".join(
            f"{key}={fmt(method_summary[key] - base_summary[key])}"
            for key in METRIC_KEYS
        )
    )

    detail_map = {}
    if args.method_detail:
        detail_map = as_map(load_json(args.method_detail))

    print("\nPer-instruction:")
    header = (
        "instr_id  base_s  meth_s  base_ne  meth_ne  base_spl  meth_spl  "
        "mem  nav  rej  perr  method_output"
    )
    print(header)
    for instr_id in common_ids:
        b = base_scores[instr_id]
        m = method_scores[instr_id]
        stats = detail_stats(detail_map.get(instr_id, {}))
        print(
            f"{instr_id}  "
            f"{int(b['success'])}  {int(m['success'])}  "
            f"{fmt(b['nav_error'])}  {fmt(m['nav_error'])}  "
            f"{fmt(100 * b['spl'])}  {fmt(100 * m['spl'])}  "
            f"{stats['memory_calls']}  {stats['nav_calls']}  "
            f"{stats['rejected_memory']}  {stats['parser_errors']}  "
            f"{stats['llm_output']}"
        )


if __name__ == "__main__":
    main()
