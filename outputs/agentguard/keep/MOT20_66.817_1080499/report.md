# MOT20 best — HOTA 66.817 (#1080499)

- Official test: HOTA 66.817 / AssA 69.556 / DetA 64.359 / IDF1 82.867 / MOTA 77.834 / IDSW 602.0 / Frag 771.0
- Recipe: {"dataset": "MOT20", "split": "train", "sequences": 4, "epochs": 120, "total_steps": 32520, "warmup_steps": 271, "shards": 4, "sequence_sampling": "sqrt-size", "sequence_sampling_power": 0.5, "batch_size": 1024, "lr": 0.0001, "weight_decay": 0.0001, "seed": 42, "dropout": 0.0, "motion_harm_weight": 1.0, "motion_loss_weight": 0.5, "column_weight": 50.0, "architecture_variant": "query_film_bilinear", "appearance_proj_dim": 256}
- Init: scratch
- Weight: epoch_120.pt sha256 88c9e5f66a41a669…; package: MOT20.zip sha256 66e75359ed6b6e15…
- Source experiment: mot20_epoch120_20261203
