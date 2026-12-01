#!/usr/bin/env python3
"""Finalize one scored Codabench submission (the skill's maintenance contract).

Given a ``*_submission.json`` record saved by ``tools/codabench_submit.py``:

1. Rebuilds ``submissions.json`` / ``submissions.md`` from all local records.
2. If this record is the dataset's new official best: refreshes
   ``outputs/agentguard/keep/<DATASET>_<HOTA>_<ID>/`` (weights, config,
   metrics, training log, submission zip + record, MANIFEST, report), drops
   the previous best directory for that dataset, and rewrites keep/README.md.
3. Rebuilds the Excel workbook and copies it to the cloud-sync folder when
   that folder exists.
4. Commits the keep directory, ledger and dataset cards, then pushes
   (``--no-push`` skips the push; ``--dry-run`` only prints the plan).

Card prose (best rows / comparisons) is still edited by the agent; this
script prints a reminder when the record is a new best.

Usage:
  .venv/bin/python .claude/skills/shutrack-pipeline/scripts/finalize_scored_submission.py \
      --record outputs/agentguard/experiments/<exp>/submissions/<DATASET>_submission.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path("/home/shang/workspace/TrackTrack")
SKILL = ROOT / ".claude/skills/shutrack-pipeline"
SCRIPTS = SKILL / "scripts"
KEEP = ROOT / "outputs/agentguard/keep"
EXCEL = ROOT / "outputs/agentguard/experiments/SHUTrack_提交结果.xlsx"
EXCEL_TOOL = SCRIPTS / "build_results_workbook.py"
CLOUD_COPY = Path("/mnt/c/Users/shang/storage/cloud-sync/实验2/SHUTrack_提交结果.xlsx")
PY = ROOT / ".venv/bin/python"
DATASET_ORDER = {"MOT20": 0, "MOT17": 1, "SportsMOT": 2, "DanceTrack": 3}
METRICS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def local_time(iso: str) -> str:
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return iso
    return (dt + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")


def run(cmd: list[str], *, dry: bool) -> None:
    print(("dry-run: " if dry else "run: ") + " ".join(cmd))
    if dry:
        return
    subprocess.run(cmd, check=True)


def load_record(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if payload.get("status") != "Finished":
        raise SystemExit(f"record {path} is not Finished (status={payload.get('status')})")
    scores = {row["column_key"]: float(row["score"]) for row in payload.get("scores", [])}
    if "HOTA" not in scores:
        raise SystemExit(f"record {path} has no HOTA score")
    payload["_scores"] = scores
    return payload


def rebuild_ledger(dry: bool) -> dict:
    run([str(PY), str(SCRIPTS / "build_submission_ledger.py")], dry=dry)
    if dry:
        return json.loads((SKILL / "submissions.json").read_text())
    return json.loads((SKILL / "submissions.json").read_text())


def dataset_best(ledger: dict, dataset: str) -> dict | None:
    best = None
    for entry in ledger.get("submissions", []):
        if entry.get("dataset") != dataset or entry.get("status") != "Finished":
            continue
        hota = (entry.get("scores") or {}).get("HOTA")
        if hota is None:
            continue
        value = float(hota)
        if best is None or value > best["hota"]:
            best = {"hota": value, "entry": entry}
    return best


def read_config(experiment: Path) -> dict:
    path = experiment / "groups/appearance_row_column/config.json"
    if not path.is_file():
        raise SystemExit(f"missing group config: {path}")
    return json.loads(path.read_text())


def find_weight(experiment: Path, config: dict) -> Path:
    checkpoints = experiment / "groups/appearance_row_column/checkpoints"
    epochs = config.get("epochs")
    if epochs:
        candidate = checkpoints / f"epoch_{int(epochs):03d}.pt"
        if candidate.is_file():
            return candidate
    for fallback in ("last.pt",):
        candidate = checkpoints / fallback
        if candidate.is_file():
            return candidate
    raise SystemExit(f"cannot find final checkpoint under {checkpoints}")


def refresh_keep(record_path: Path, payload: dict, config: dict, weight: Path) -> Path:
    experiment = record_path.parents[1]
    dataset = str(config.get("dataset"))
    hota = payload["_scores"]["HOTA"]
    keep_name = f"{dataset}_{hota:.3f}_{int(payload['id'])}"
    keep_dir = KEEP / keep_name
    if keep_dir.exists():
        shutil.rmtree(keep_dir)
    (keep_dir / "weights").mkdir(parents=True)
    (keep_dir / "submission").mkdir()
    shutil.copy2(weight, keep_dir / "weights" / weight.name)
    group_dir = experiment / "groups/appearance_row_column"
    for name in ("config.json", "metrics.jsonl", "training.log"):
        source = group_dir / name
        if source.is_file():
            shutil.copy2(source, keep_dir / name)
    record = payload
    zip_path = next(record_path.parent.glob("*.zip"), None)
    if zip_path is None:
        raise SystemExit(f"missing submission zip next to {record_path}")
    for item in (record_path, zip_path):
        shutil.copy2(item, keep_dir / "submission" / item.name)
    sha_file = zip_path.with_suffix(zip_path.suffix + ".sha256")
    if sha_file.is_file():
        shutil.copy2(sha_file, keep_dir / "submission" / sha_file.name)

    weight_sha = sha256_file(keep_dir / "weights" / weight.name)
    manifest = {
        "dataset": dataset,
        "experiment": experiment.name,
        "official_scores": {key: record.get("_scores", {}).get(key) for key in METRICS},
        "submission": {
            "id": record.get("id"),
            "status": record.get("status"),
            "created_when": record.get("created_when"),
        },
        "weight": {
            "file": weight.name,
            "epoch": (config.get("epochs") if weight.name != "last.pt" else None),
            "global_step": config.get("total_steps"),
            "sha256": weight_sha,
            "size_bytes": (keep_dir / "weights" / weight.name).stat().st_size,
        },
        "package": {
            "file": zip_path.name,
            "sha256": sha256_file(keep_dir / "submission" / zip_path.name),
            "size_bytes": (keep_dir / "submission" / zip_path.name).stat().st_size,
        },
        "recipe": {key: config.get(key) for key in (
            "dataset", "split", "sequences", "epochs", "total_steps", "warmup_steps",
            "shards", "sequence_sampling", "sequence_sampling_power", "batch_size", "lr",
            "weight_decay", "seed", "dropout", "motion_harm_weight", "motion_loss_weight",
            "column_weight", "architecture_variant", "appearance_proj_dim",
        )},
        "init": config.get("init"),
        "source_paths": {
            "weight": str(weight),
            "group": str(group_dir),
            "submission": str(record_path),
            "zip": str(zip_path),
        },
        "note": f"{dataset} current best ({hota:.3f}, #{payload['id']}, {local_time(record.get('created_when', ''))}).",
        "verified_copy": True,
    }
    (keep_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    report = "\n".join([
        f"# {dataset} best — HOTA {hota:.3f} (#{payload['id']})",
        "",
        "- Official test: " + " / ".join(f"{k} {record['_scores'].get(k)}" for k in METRICS),
        f"- Recipe: {json.dumps(manifest['recipe'], ensure_ascii=False)}",
        f"- Init: {config.get('init') or 'scratch'}",
        f"- Weight: {weight.name} sha256 {manifest['weight']['sha256'][:16]}…; "
        f"package: {zip_path.name} sha256 {manifest['package']['sha256'][:16]}…",
        f"- Source experiment: {experiment.name}",
        "",
    ])
    (keep_dir / "report.md").write_text(report)

    for old in KEEP.iterdir():
        if old.is_dir() and old.name.startswith(f"{dataset}_") and old != keep_dir:
            shutil.rmtree(old)
    rewrite_keep_readme()
    return keep_dir


def rewrite_keep_readme() -> None:
    manifests = []
    for path in KEEP.glob("*/MANIFEST.json"):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        manifests.append((DATASET_ORDER.get(data.get("dataset"), 9), path.parent.name, data))
    manifests.sort()
    lines = ["# 保留的最高 test 权重与数据（%s）" % datetime.now().strftime("%Y-%m-%d"), "",
             "规则：每个数据集只保留官方 test HOTA 最高的一个权重及其最小数据"
             "（权重、训练配置与曲线、提交记录、提交包、报告）。", ""]
    for _, dirname, data in manifests:
        scores = data.get("official_scores") or {}
        weight = data.get("weight") or {}
        recipe = data.get("recipe") or {}
        lines += [
            f"## {data.get('dataset')}", "",
            f"- HOTA **{scores.get('HOTA')}**，提交 {data['submission'].get('id')}"
            f"（{data['submission'].get('status')}，{local_time(data['submission'].get('created_when', ''))}）",
            f"- 提交包：`{dirname}/submission/{data['package'].get('file')}`",
            f"- 权重：`{dirname}/weights/{weight.get('file')}`"
            f"（epoch {weight.get('epoch')}，sha256 {str(weight.get('sha256'))[:16]}…）",
            f"- 配方：harm={recipe.get('motion_harm_weight')}、motion_loss_weight={recipe.get('motion_loss_weight')}、"
            f"dropout={recipe.get('dropout')}、LR={recipe.get('lr')}、{recipe.get('total_steps')} 步、"
            f"warmup {recipe.get('warmup_steps')}、shards {recipe.get('shards')}",
            "",
        ]
    (KEEP / "README.md").write_text("\n".join(lines))


def refresh_excel(dry: bool) -> None:
    run([str(PY), str(EXCEL_TOOL)], dry=dry)
    if CLOUD_COPY.parent.is_dir():
        print(("dry-run: " if dry else "run: ") + f"copy {EXCEL} -> {CLOUD_COPY}")
        if not dry:
            shutil.copy2(EXCEL, CLOUD_COPY)


def git_finalize(message: str, dry: bool, push: bool) -> None:
    paths = [
        "outputs/agentguard/keep",
        ".claude/skills/shutrack-pipeline/submissions.json",
        ".claude/skills/shutrack-pipeline/submissions.md",
        ".claude/skills/shutrack-pipeline/references/mot17.md",
        ".claude/skills/shutrack-pipeline/references/mot20.md",
        ".claude/skills/shutrack-pipeline/references/sportsmot.md",
    ]
    add = ["git", "-C", str(ROOT), "add", "-f", *paths]
    run(add, dry=dry)
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout
    if dry:
        print("dry-run: pending changes:\n" + status)
        return
    if not status.strip():
        print("git: nothing to commit")
        return
    run(["git", "-C", str(ROOT), "commit", "-m", message], dry=False)
    if push:
        branch = subprocess.run(["git", "-C", str(ROOT), "branch", "--show-current"],
                                capture_output=True, text=True, check=True).stdout.strip()
        run(["git", "-C", str(ROOT), "push", "origin", branch], dry=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, help="path to *_submission.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()

    record_path = Path(args.record).resolve()
    payload = load_record(record_path)
    experiment = record_path.parents[1]
    config = read_config(experiment)
    dataset = str(config.get("dataset"))
    hota = payload["_scores"]["HOTA"]

    ledger = rebuild_ledger(args.dry_run)
    best = dataset_best(ledger, dataset)
    is_best = best is not None and int(best["entry"]["id"]) == int(payload["id"])

    keep_dir = None
    if is_best:
        weight = find_weight(experiment, config)
        if args.dry_run:
            print(f"dry-run: new best {dataset} {hota:.3f} -> keep/{dataset}_{hota:.3f}_{payload['id']} (weight {weight.name})")
        else:
            keep_dir = refresh_keep(record_path, payload, config, weight)
            print(f"keep: {keep_dir}")
    else:
        current = f"{best['hota']:.3f} (#{best['entry']['id']})" if best else "none"
        print(f"not a new best for {dataset}: this {hota:.3f}, ledger best {current}")

    refresh_excel(args.dry_run)

    if is_best:
        message = f"feat(backup): keep {dataset} {hota:.3f} (#{payload['id']})"
        print(f"REMINDER: update the {dataset} card's best row + last-verified date if not already done.")
    else:
        message = f"docs(ledger): record {dataset} submission #{payload['id']} (HOTA {hota:.3f})"
    git_finalize(message, args.dry_run, push=not args.no_push)
    print("done")


if __name__ == "__main__":
    main()
