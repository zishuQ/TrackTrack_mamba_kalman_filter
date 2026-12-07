# MOT20 best — HOTA 67.017 (#1087415)

- Official test: HOTA 67.017 / AssA 69.762 / DetA 64.554 / IDF1 83.093 / MOTA 78.038 / IDSW 603.0 / Frag 706.0
- Recipe: {"dataset": "MOT20", "split": "train", "sequences": 4, "epochs": 112, "total_steps": 30352, "warmup_steps": 271, "shards": 4, "sequence_sampling": "sqrt-size", "sequence_sampling_power": 0.5, "batch_size": 1024, "lr": 0.0001, "weight_decay": 0.0001, "seed": 42, "dropout": 0.0, "motion_harm_weight": 1.0, "motion_loss_weight": 0.5, "column_weight": 50.0, "architecture_variant": "query_film_bilinear", "appearance_proj_dim": 256}
- Init: scratch
- Weight: epoch_112.pt sha256 353a272c13fa6867…; package: MOT20.zip sha256 7978bf45553419b2…
- Source experiment: mot20_cm_e112_20261207
