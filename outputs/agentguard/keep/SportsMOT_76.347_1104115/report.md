# SportsMOT best — HOTA 76.347 (#1104115)

- Official test: HOTA 76.347 / AssA 66.038 / DetA 88.344 / IDF1 77.552 / MOTA 96.61 / IDSW 1837.0 / Frag 2546.0
- Recipe: {"dataset": "SportsMOT", "split": "trainval", "sequences": 90, "epochs": 100, "total_steps": 62400, "warmup_steps": 312, "shards": 1, "sequence_sampling": "sample-proportional", "sequence_sampling_power": 1.0, "batch_size": 1024, "lr": 0.0001, "weight_decay": 0.0001, "seed": 42, "dropout": 0.05, "motion_harm_weight": 4.0, "motion_loss_weight": null, "column_weight": 50.0, "architecture_variant": "query_film_bilinear", "appearance_proj_dim": 256}
- Init: scratch
- Weight: epoch_100.pt sha256 407e975e554dfcf1…; package: SportsMOT.zip sha256 bad38f1f29fe882c…
- Source experiment: sportsmot_aflink_t35_from1068003_20261212
