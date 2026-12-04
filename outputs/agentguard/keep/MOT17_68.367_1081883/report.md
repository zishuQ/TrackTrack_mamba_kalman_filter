# MOT17 best — HOTA 68.367 (#1081883)

- Official test: HOTA 68.367 / AssA 70.673 / DetA 66.433 / IDF1 85.354 / MOTA 82.126 / IDSW 753.0 / Frag 1392.0
- Recipe: {"dataset": "MOT17", "split": "train", "sequences": 7, "epochs": 50, "total_steps": 5200, "warmup_steps": 104, "shards": 1, "sequence_sampling": "sample-proportional", "sequence_sampling_power": 1.0, "batch_size": 1024, "lr": 2.5e-05, "weight_decay": 0.0001, "seed": 42, "dropout": 0.0, "motion_harm_weight": 2.0, "motion_loss_weight": 0.75, "column_weight": 50.0, "architecture_variant": "query_film_bilinear", "appearance_proj_dim": 256}
- Init: /home/shang/workspace/TrackTrack/outputs/agentguard/experiments/mot_round1_harm2_d0_20261125/mot20/groups/appearance_row_column/checkpoints/epoch_100.pt
- Weight: epoch_050.pt sha256 9cab5ba522aee37b…; package: MOT17.zip sha256 3dcfccff0a147993…
- Source experiment: mot17_mlw075_20261204
