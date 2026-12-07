#!/usr/bin/env python3
"""Reject a planned training candidate that duplicates an already-scored run.

Compares a candidate's effective group config against the config of every
experiment that has a Finished Codabench submission. Loader-only keys
(loading_mode, stage_*, preload, data_root path spelling) are ignored because
they are execution details; everything that changes the optimisation protocol
must match to count as a duplicate.

Exit codes: 0 = unique candidate, 3 = duplicate (prints matching submission IDs).

Usage:
  .venv/bin/python .claude/skills/shutrack-pipeline/scripts/check_candidate_config.py \
      --config <exp>/groups/appearance_row_column/config.json
  # or, with a not-yet-trained recipe: --experiment <exp> (same config path)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path("/home/shang/workspace/TrackTrack")
EXP_ROOT = ROOT / "outputs/agentguard/experiments"

# Keys that define the optimisation protocol. Loader/IO keys are excluded.
KEYS = (
    "dataset", "split", "sequences", "epochs", "total_steps", "warmup_steps",
    "shards", "sequence_sampling", "sequence_sampling_power", "batch_size",
    "lr", "weight_decay", "weight_decay_mode", "seed", "dropout",
    "init", "from_scratch",
    "motion_harm_weight", "motion_loss_weight", "column_weight", "rank_weight",
    "rank_alpha", "rank_tau", "architecture_variant", "appearance_proj_dim",
    "d_model", "hce_layers",
    "cross_modal_masking", "blocked_current_input",
    "shared_gate", "identity_modulation", "mask_history", "motion_target",
    "appearance_fallback_mode", "appearance_fallback_target_mode",
    "appearance_fallback_weight_mode", "weight_soup",
)

# Mirrors tools/train_supervision_groups.py::APPEARANCE_FALLBACK_MODES.
FALLBACK_MODES = {
    "legacy": ("legacy", "unit"),
    "confidence-weighted": ("confidence", "confidence"),
    "legacy-confidence-weighted": ("legacy", "confidence"),
    "confidence-unit": ("confidence", "unit"),
}


def fingerprint(config: dict) -> tuple:
    # Normalise historical defaults so old checkpoints/configs compare equal.
    normalised = dict(config)
    normalised.setdefault("motion_loss_weight", 1.0)
    normalised.setdefault("motion_harm_weight", 1.0)
    normalised.setdefault("dropout", 0.0)
    normalised.setdefault("weight_decay_mode", "all")
    normalised.setdefault("d_model", 128)
    normalised.setdefault("hce_layers", 2)
    normalised.setdefault("cross_modal_masking", False)
    normalised.setdefault("blocked_current_input", "none")
    normalised.setdefault("shared_gate", False)
    normalised.setdefault("identity_modulation", False)
    normalised.setdefault("mask_history", False)
    normalised.setdefault("motion_target", "continuous")
    normalised.setdefault("appearance_fallback_mode", "legacy")
    mode = normalised.get("appearance_fallback_mode", "legacy")
    target, weight = FALLBACK_MODES.get(mode, ("legacy", "unit"))
    normalised.setdefault("appearance_fallback_target_mode", target)
    normalised.setdefault("appearance_fallback_weight_mode", weight)
    return tuple((key, json.dumps(normalised.get(key), sort_keys=True)) for key in KEYS)


def scored_configs() -> list[dict]:
    seen: dict[str, dict] = {}
    for record in EXP_ROOT.rglob("*_submission.json"):
        try:
            payload = json.loads(record.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("status") != "Finished":
            continue
        experiment = record.parents[1]
        config_path = experiment / "groups/appearance_row_column/config.json"
        if not config_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        seen.setdefault(str(config_path), {
            "id": payload.get("id"),
            "dataset": payload.get("dataset") or config.get("dataset"),
            "experiment": experiment.name,
            "config": config,
            "config_path": str(config_path),
        })
    return list(seen.values())


def describe_diff(candidate: dict, existing: dict) -> list[str]:
    diffs = []
    for key in KEYS:
        if json.dumps(candidate.get(key), sort_keys=True) != json.dumps(existing.get(key), sort_keys=True):
            diffs.append(f"{key}: candidate={candidate.get(key)} scored={existing.get(key)}")
    return diffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="path to a candidate group config.json")
    parser.add_argument("--experiment", help="experiment dir (uses groups/appearance_row_column/config.json)")
    args = parser.parse_args()

    if args.config:
        config_path = Path(args.config)
    elif args.experiment:
        config_path = Path(args.experiment) / "groups/appearance_row_column/config.json"
    else:
        parser.error("pass --config or --experiment")
    if not config_path.is_file():
        raise SystemExit(f"missing config: {config_path}")
    candidate = json.loads(config_path.read_text())
    candidate_fp = fingerprint(candidate)
    dataset = candidate.get("dataset")

    duplicates = []
    for item in scored_configs():
        if item.get("dataset") != dataset:
            continue
        if fingerprint(item["config"]) == candidate_fp:
            duplicates.append(item)

    if duplicates:
        print(f"DUPLICATE: candidate matches {len(duplicates)} scored submission(s):")
        for item in duplicates:
            print(f"  #{item['id']}  {item['experiment']}  ({item['config_path']})")
        sys.exit(3)

    print(f"UNIQUE: no scored {dataset} configuration matches this candidate.")
    print("fingerprint:", json.dumps(dict(candidate_fp), ensure_ascii=False))


if __name__ == "__main__":
    main()
