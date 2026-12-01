---
name: shutrack-pipeline
description: Run, resume, or audit the SHUTrack tracking pipeline for MOT17, MOT20 and SportsMOT — training (scratch / fine-tune / low-LR continue), raw val evaluation, test+post, SportsMOT's extra AFLink step, package validation, and Codabench submission via the codabench skill (duplicate protection, one submission per account per UTC day). Also hosts the MOT17/MOT20 autonomous tuning loop and experiment ledger (dry-run by default; the loop is paused until the user re-enables it).
---

# SHUTrack pipeline (MOT17 / MOT20 / SportsMOT)

This skill freezes the verified SHUTrack workflows. Paths are relative to the
repo root (`TrackTrack/`).

Start here, then open the dataset card:

| Dataset | Reference | One-line reminder |
|---|---|---|
| MOT20 | [references/mot20.md](references/mot20.md) | 4 test seqs; phase 16383; sqrt-size vs sample-proportional sharding |
| MOT17 | [references/mot17.md](references/mot17.md) | 7 FRCNN test seqs duplicated to DPM/SDP (21 files); phase 16382; init from MOT20 |
| SportsMOT | [references/sportsmot.md](references/sportsmot.md) | 150 test seqs; phase 21402; **extra AFLink step after the linear post** |

Submissions, quota, tokens and polling are **not** documented here: use the
project skill `.claude/skills/codabench`.

## Shared workflow

1. **Prepare** — confirm the dataset card's data root, sequence list and
   detection cache. Check no heavy job is already running (`run.py`,
   `train_supervision_groups.py`, `train_stop_after.py`, `continue_low_lr.py`).
2. **Train** — `tools/train_supervision_groups.py` (`--group appearance_row_column`,
   `query_film_bilinear`, proj 256). The trainer stages the selected feature
   rows for each sequence automatically. Use the dataset card for the training
   recipe and verify `loading_mode="stage"`, model settings, warmup, step count
   and sequence list in `config.json`. `--init` inherits the init checkpoint's dropout
   unless `--dropout` is passed explicitly.
3. **Evaluate (raw val)** — `3. Tracker/run.py` with `--eval-json` and
   `--agentguard-stats-output`; seed 10000, NSA KF, CPU. Reproduce the old
   baseline's detection cache / GMC / thresholds / sequences exactly. Default
   policy: evaluate only the final checkpoint unless the user asks for midpoints.
4. **Test + post** — `run.py --mode test ... --use_post --skip-eval`, then
   package + local validate. Expected file counts: MOT20 4, MOT17 21 (7 FRCNN
   triplicated), SportsMOT 150.
5. **SportsMOT only — extra AFLink**: `--use_post` on SportsMOT runs linear
   interpolation; run `3. Tracker/aflink_use.py --input <..._post> --output
   <..._post_aflink_post>` afterwards with `thrT=(0,20)`, `thrS=100`,
   `thrP=0.05` and `AFLink/AFLink_epoch20.pth`. Package the `_aflink_post` dir.
   Full details in the SportsMOT card.
6. **Submit** — read `.claude/skills/codabench/SKILL.md` first; never submit
   without an explicit user instruction.
7. **Record the score** — every official test submission, once scored, must be
   processed with `scripts/finalize_scored_submission.py` (see the maintenance
   contract below): it rebuilds the ledger, refreshes keep/Excel/Git on a new
   best. Never leave a scored submission unrecorded.

## MOT17/MOT20 ledger and autonomous tuner (MOT only)

- `mot_pipeline.py` — stage driver (dry-run by default): `status`, `verify`,
  `quota`, `propose`, `run`, `train`, `eval`, `test`, `package`, `submit`,
  `record`, `report`.
- `mot_tuner.py` — autonomous decision loop (dry-run by default; **paused**
  until the user explicitly re-enables it — do not start it on your own).
- `experiments.json` — ledger (protocols, configs, official scores, submission
  IDs, search state). Append-only; keep `experiments.json.bak`.
- `submissions.json` / `submissions.md` — the full Codabench submission ledger
  (every official test submission for MOT20/MOT17/SportsMOT/DanceTrack, with
  scores and submission IDs). Append after every scored submission.
- `scripts/build_submission_ledger.py` — regenerates the submission ledger from
  the local `*_submission.json` records (each scored submission's record lives
  in its experiment directory). `--api-dump` optionally syncs a full API listing.
- `recipes/` — MOT20/MOT17 base recipes and search spaces; `templates/report.md`.

Submission-ledger maintenance contract (apply to every scored submission):

1. Run the single entry point
   `.venv/bin/python .claude/skills/shutrack-pipeline/scripts/finalize_scored_submission.py --record <exp>/submissions/<DATASET>_submission.json`
   (`--dry-run` previews, `--no-push` skips the push). It:
   a. rebuilds `submissions.json` / `submissions.md` from the local records —
      never hand-edit scores into the ledger;
   b. when the record is the dataset's new official best, refreshes
      `outputs/agentguard/keep/<DATASET>_<HOTA>_<ID>/` (weights, config,
      metrics, training log, submission zip + record, MANIFEST, report),
      removes that dataset's previous best directory and rewrites
      `keep/README.md` — other datasets are untouched;
   c. rebuilds `outputs/agentguard/experiments/SHUTrack_提交结果.xlsx` and copies
      it to `/mnt/c/Users/shang/storage/cloud-sync/实验2/` when that folder exists;
   d. commits keep + ledger + the three dataset cards and pushes to origin
      (weights and zips go through Git LFS).
2. Still update the dataset card by hand when the script reports a new best:
   set the best row and the "last verified" date. Never leave two conflicting
   claims of "current best" across card, ledger, MANIFEST and keep/README.
3. keep is maintained automatically on a new official best. A new best is not
   finished until its keep directory, the pushed backup commit and the Excel
   refresh all exist.

```bash
.venv/bin/python .claude/skills/shutrack-pipeline/mot_pipeline.py status
.venv/bin/python .claude/skills/shutrack-pipeline/mot_pipeline.py verify
.venv/bin/python .claude/skills/shutrack-pipeline/mot_pipeline.py quota --dataset MOT17
.venv/bin/python .claude/skills/shutrack-pipeline/mot_pipeline.py propose \
  --dataset MOT20 --experiment mot20_continue_lr5e6 \
  --base lowlr_continue --set lr=5e-6 --set epochs=50 --reason "halve the continuation LR"
.venv/bin/python .claude/skills/shutrack-pipeline/mot_pipeline.py run \
  --dataset MOT20 --experiment mot20_continue_lr5e6 --stages train,test,package,submit --execute
```

Use `experiments.json` (`official_best`) for the current MOT official baselines. For SportsMOT, use `recipes/sportsmot_trainval_e100.json` and the dataset card. See `submissions.json` for official scores.

Training proposals carry `motion_harm_weight`, `dropout`, `sequence_sampling` and `warmup_steps` from their base experiment. Keep the recorded MOT17 initializer when varying fine-tuning settings.

Plan generation contract (apply when writing or executing any tuning plan):

1. Enumerate the scored configurations first: every Finished submission's
   experiment `config.json` (see `submissions.json` for the records).
2. Every candidate = a named base recipe (usually the dataset's current best)
   + the exact list of changed parameters. It must differ from **every**
   scored configuration in at least one optimisation key. A fallback round is
   a new modification on the baseline, never a rerun of the baseline itself.
3. Before training a candidate, check its effective config with
   `.venv/bin/python .claude/skills/shutrack-pipeline/scripts/check_candidate_config.py --experiment <exp>`
   (or `--config <config.json>`). Exit code 3 = duplicate: rewrite the
   candidate and do not train or submit it.
4. Record the check result in the experiment's `state.json`; a plan may only
   contain candidates that pass this check.
5. Loader-only differences (loading_mode / stage_* / data-root path spelling)
   do not make a candidate new — the optimisation protocol must differ.

Tuner policy highlights (full text in `mot_tuner.py`):

- One submission per dataset per quota day; the quota day is Codabench's UTC
  day (00:00–24:00 UTC = 08:00–08:00 CST) and is recomputed from
  `submitted_at` at every invocation.
- **Never spend a submission on a configuration that already has an official
  score** (identical data root, code semantics, hyperparameters). Every
  subsequent candidate — including a "fallback" after a failed probe — must
  change at least one hyperparameter relative to the baseline recipe and to
  every already-scored configuration. A fallback is a **new modification on
  the baseline**, never a rerun of the baseline itself. A quota slot is for
  new information; local train/test is enough to check reproducibility.
- Numeric axis improves → keep direction; degrades → probe opposite; neutral →
  next step; the best official HOTA is always the base of the next candidate.
- Pending submissions are polled, never resubmitted.

## Gotchas

- **Never name a driver `run.py`/`train_supervision_groups.py`** if it must
  coexist with the pipeline: `active_jobs()` matches scripts by basename and a
  background driver named `run.py` deadlocks the tracker/trainer against it.
- The quota is per **participant** (account) per phase per UTC day
  (max 1). Two tokens = two independent quotas; SportsMOT phase 21402 has the
  same limit.
- `--init` uses the init checkpoint's `model_config` (including dropout) unless
  `--dropout` is passed explicitly; verify the launch `verification:` line.
- Repo scripts (`run.py --use_post`) create `<...>_post`; AFLink writes
  `<...>_post_aflink_post`. When Rediscovering post dirs on a rerun, exclude
  names ending in `_aflink_post`.
- MOT17 test needs the FRCNN→DPM/SDP file duplication; MOT20/MOT17 evaluation
  uses `--mode all` and the `detection_cache/<dataset>/all` caches; SportsMOT
  uses `--mode val`/`test` with the `train`/`val`/`test` cache splits.
- Final-only evaluation is the default policy; do not add midpoint evals unless
  the user asks.
- This skill does not create cron/scheduled tasks and does not start the
  autonomous tuner on its own.
