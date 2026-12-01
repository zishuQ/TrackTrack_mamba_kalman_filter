# MOT20 best — HOTA 66.750 (#1076907)

- Official test: HOTA 66.750 / AssA 69.464 / DetA 64.319 / IDF1 82.771 / MOTA 77.753 / IDSW 589 / Frag 754
- Recipe: from scratch, official train 4 sequences, sqrt-size, 4 shards, 100 shard-epochs / 27,100 steps,
  warmup 271, dropout 0, harm=1, motion_loss_weight=0.5, column 50, LR 1e-4, seed 42;
  architecture query_film_bilinear / proj 256.
- Previous best: 66.637 (#1063086, formal e100); this run's +0.113 pp gain; IDSW 589 / Frag 754 also better.
- Weight sha256 179c93f1770585e1…; package sha256 47d96a1b3f9b9b43…
- Verified copy from `mot20_mlw05_20261201`.
