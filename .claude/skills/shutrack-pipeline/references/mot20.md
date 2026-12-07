# MOT20 dataset card

> Last verified: 2026-12-07. Scores/bests are authoritative in
> `submissions.json`; this page is the recipe snapshot.

## Data and sequences

- Training replay: `outputs/shutrack/train_data/MOT20/train`
  (4 sequences: MOT20-01/02/03/05, 1,102,800 samples; protocol schema 3,
  full_write, rank + column).
- Splits: train = 01/02/03/05; val = 01/05; test = 04/06/07/08.
- Detection cache: `outputs/agentguard/detection_cache/MOT20/` — `--mode all`
  reads the `all/` split.
- Codabench: competition `10050`, phase `16383`, task `20804`.

## Training recipes (verified)

Common: `--group appearance_row_column`, `query_film_bilinear` / proj 256,
full parameters, seed 42, batch 1024, weight_decay 1e-4, rank 18 / alpha 0.95 /
tau 0.1 / column 50, harm 1.

| Recipe | Command highlights | Steps | Official |
|---|---|---:|---|
| formal e100 (sqrt-size) | harm=1, dropout 0, 4 shards × 100, warmup 271 | 27,100 | **66.637**, #1063086 |
| mlw=0.5 e100 (sqrt-size) | `--motion-loss-weight 0.5` (R2 of 2026-12-01; R1 mlw=2.0 scored 64.743, #1076797), harm=1, dropout 0, warmup 271 | 27,100 | **66.750**, #1076907 (prior best; superseded 2026-12-03) |
| mlw=0.5 e120 (sqrt-size) | fallback R2 of 2026-12-03 (R1 e80 scored 66.631, #1080289): same recipe, `--max-epochs 120` (32,520 steps), warmup 271 | 32,520 | **66.817**, #1080499 (prior best; superseded 2026-12-07) |
| mlw=0.5 e120 + cross-modal masking | 2026-12-07 cross-modal ablation: same recipe plus `--cross-modal-masking` (motion query masks the current appearance input, appearance query masks the current motion clues; shared metadata/history/competition/both gates unchanged). Trained from scratch; resumed from epoch 74/step 20,054 | 32,520 | **66.962**, #1087159 (prior best; superseded later the same day) |
| mlw=0.5 e112 + cross-modal masking | 2026-12-07 independent e112: same cross-modal recipe with `--max-epochs 112` (30,352 steps), warmup 271, from scratch | 30,352 | **67.017**, #1087415 (current best) |
| harm=2 e100 (sqrt-size) | same schedule, dropout 0 | 27,100 | 65.213, #1068664 |
| harm=1.5 e100 (sqrt-size) | same schedule, dropout 0 | 27,100 | 65.949, #1070250 |
| harm=1 e100 (sqrt-size) | same schedule, dropout 0.05 | 27,100 | 66.481, #1069017 |
| harm=0.75 e100 (sqrt-size) | same schedule, dropout 0, column 50 | 27,100 | 66.588, #1071481 |
| column=75 e100 (sqrt-size) | harm=1, dropout 0 | 27,100 | 66.598, #1071744 |
| sample-proportional e100 | default sampling, `--warmup-steps 270`, `--shards 4 --max-epochs 100` | 27,000 | 66.531, #1066968 |
| low-LR continuation | `tools/continue_low_lr.py` from e100, 50 stage-epochs / 4 shards (`--allow-partial-cycles`), lr 1e-5 | — | 66.587 |

The 4-shard sqrt-size recipe stages each sequence's selected rows once per
shard. Check `loading_mode="stage"` and `stage_chunk_samples=null` in the
effective config. Use `--resume` with the original training recipe to restore
a checkpoint and continue with this loader.

## Evaluation (raw val)

```bash
cd "3. Tracker"
.venv/bin/python -u run.py --dataset MOT20 --mode all \
  --sequences MOT20-01 MOT20-05 --seed 10000 --kf-type nsa \
  --agentguard-mode shutrack-v2 --shutrack-checkpoint <epoch_XXX.pt> \
  --agentguard-device cpu \
  --detection-cache-root <repo>/outputs/agentguard/detection_cache \
  --output_dir <exp>/eval/tracking --tracker-suffix <suffix> \
  --agentguard-stats-output <exp>/eval/gates.jsonl \
  --eval-json <exp>/eval/summary.json --print-per-sequence-metrics \
  --torch-num-threads 4 --torch-num-interop-threads 1
```

Reference val summaries from the old-gate midpoints:
`outputs/agentguard/experiments/mot20_d_midpoints_20261122/evals/e020/summary.json`
(HOTA 79.704 at e20, per-sequence 77.939 / 79.754).

## Test and packaging

- Test 4 sequences → post; expected 4 txt files.
- Package: `make_package.py --expected-count 4`; validate with
  `codabench_submit.py validate --dataset mot20 --seqinfo-root /home/shang/datasets/MOT20/test`.
- The c (NSA reliability) experiment line was abandoned on 2026-11-26; its
  checkpoints and state-replay caches were deleted. The tracker still supports
  `--agentguard-disable-kf-gate` (force the KF motion value to 1, keep the EMA
  gate learned) for future ablation work.

## Gotchas

- sqrt-size uses with-replacement sampling and a different warmup (271 vs 270).
- A 50 stage-epoch continuation with 4 shards needs partial cycles.
- `--resume` requires the identical config (loader keys are ignored).
