# MOT20 best — HOTA 66.962 (#1087159)

- Official test: HOTA 66.962 / AssA 69.629 / DetA 64.57 / IDF1 82.975 / MOTA 78.087 / IDSW 593.0 / Frag 712.0
- Recipe: {"dataset": "MOT20", "split": "train", "sequences": 4, "epochs": 120, "total_steps": 32520, "warmup_steps": 271, "shards": 4, "sequence_sampling": "sqrt-size", "sequence_sampling_power": 0.5, "batch_size": 1024, "lr": 0.0001, "weight_decay": 0.0001, "seed": 42, "dropout": 0.0, "motion_harm_weight": 1.0, "motion_loss_weight": 0.5, "column_weight": 50.0, "architecture_variant": "query_film_bilinear", "appearance_proj_dim": 256}
- Init: scratch
- Weight: epoch_120.pt sha256 a15862dfb627a136…; package: MOT20.zip sha256 92d97c4aeb8369ac…
- Source experiment: mot20_cross_modal_20261207
