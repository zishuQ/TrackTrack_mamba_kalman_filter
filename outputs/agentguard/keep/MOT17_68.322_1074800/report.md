# MOT17 best — HOTA 68.322 (#1074800)

- Official test: HOTA 68.322 / AssA 70.609 / DetA 66.406 / IDF1 85.195 / MOTA 82.092 / IDSW 747 / Frag 1419
- Recipe: init MOT20 harm=2 e100 #1068664 (sha fe7896f6…), 7 official train sequences,
  sample-proportional, 1 shard, 50 epochs / 5,200 steps, warmup 104, LR 2.5e-5, dropout 0,
  harm=2, column 50, seed 42; architecture query_film_bilinear / proj 256.
- Previous best: 68.254 (#1073467, harm=2 / LR 2e-5); this run's +0.068 pp gain.
- Weight sha256 f61bdcf6a56b7309…; package sha256 42d99bfc768fb459…
- Verified copy from `mot17_lr2p5e5_harm2_20261130`.
