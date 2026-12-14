# Codabench 提交台账（官方 test，2026-11-21 至 2026-12-14）

每次提交出分后在此追加；`submissions.json` 为机器可读版本。
范围：本项目 SHUTrack 期间（2026-11-21 至 2026-12-14）jojo0 / shangqingnie 两个账号在 MOT20 / MOT17 / SportsMOT / DanceTrack 的提交。
Failed/Cancelled 的尝试也保留在册（无分数）。

## 今日使用（UTC 2026-12-14）

- #1110475 SportsMOT - — ByteTrack host + zero-shot SHUTrack motion gate (TrackTrack train45 controller, no retraining, linear+AFLink post)（HOTA 64.083，Finished）

提交前先跑 `.claude/skills/codabench/scripts/codabench_cli.py today --phase <id>` 与 `quota` 核对当日使用与额度。

## SportsMOT（phase 21402，competition 13077）

台账内最佳：**76.347** — SportsMOT #1068003 trainval90 e100, AFLink T=35（#1104115，2026-12-12 20:06）

| 提交 ID | 时间（本地） | 账号 | 实验 | 状态 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1062928 | 2026-11-21 18:56 | - | SportsMOT formal e100 (night final) | Finished | 75.727 | 64.648 | 88.790 | 76.085 | 96.661 | 1986 |
| 1063982 | 2026-11-22 16:01 | - | SportsMOT cost trainval formal e80 | Finished | 75.677 | 64.546 | 88.811 | 76.080 | 96.678 | 1937 |
| 1064222 | 2026-11-22 22:49 | - | SportsMOT midpoint selection e80 | Finished | 75.774 | 64.720 | 88.802 | 76.130 | 96.667 | 1975 |
| 1064937 | 2026-11-23 17:34 | - | SportsMOT ablation e80 (train45, D) | Finished | 75.840 | 64.798 | 88.850 | 76.105 | 96.677 | 1975 |
| 1066994 | 2026-11-25 03:12 | jojo0 | SportsMOT harm=2 E_e100 (post+AFLink) | Finished | 75.979 | 65.095 | 88.766 | 76.755 | 96.659 | 1885 |
| 1067021 | 2026-11-25 04:10 | shangqingnie | SportsMOT harm=4 train45 e100 (post+AFLink) | Finished | 75.988 | 65.324 | 88.475 | 76.959 | 96.642 | 1870 |
| 1068003 | 2026-11-25 20:20 | jojo0 | SportsMOT harm=4 trainval90 e100 (post+AFLink) | Finished | 76.320 | 65.990 | 88.346 | 77.467 | 96.609 | 1848 |
| 1068301 | 2026-11-25 23:24 | shangqingnie | SportsMOT harm=4 trainval90 e150 (post+AFLink) | Finished | 76.164 | 65.686 | 88.393 | 77.207 | 96.583 | 1841 |
| 1069361 | 2026-11-26 16:25 | jojo0 | SportsMOT harm=4 trainval90 e100 dropout=0 (post+AFLink) | Finished | 76.242 | 65.866 | 88.332 | 77.314 | 96.532 | 1861 |
| 1069954 | 2026-11-27 00:55 | shangqingnie | SportsMOT harm=3 trainval90 e100 (post+AFLink) | Finished | 75.984 | 65.263 | 88.548 | 76.750 | 96.650 | 1838 |
| 1070911 | 2026-11-27 14:19 | jojo0 | SportsMOT harm=4 trainval90 e100 lr=7.5e-5 (post+AFLink) | Finished | 75.845 | 65.166 | 88.359 | 76.805 | 96.593 | 1865 |
| 1071265 | 2026-11-27 17:54 | shangqingnie | SportsMOT harm=4 trainval90 e100 dropout=0.075 (post+AFLink) | Finished | 75.987 | 65.362 | 88.420 | 76.924 | 96.579 | 1850 |
| 1072558 | 2026-11-28 18:40 | jojo0 | SportsMOT harm=5 trainval90 e100 lr=1e-4 (post+AFLink) | Finished | 75.748 | 65.148 | 88.158 | 76.858 | 96.510 | 1862 |
| 1072655 | 2026-11-28 20:33 | shangqingnie | SportsMOT harm=4 trainval90 e100 lr=1.25e-4 (post+AFLink) | Finished | 75.909 | 65.299 | 88.327 | 76.956 | 96.558 | 1878 |
| 1073371 | 2026-11-29 10:26 | jojo0 | SportsMOT harm=4 trainval90 e100 dropout=0.025 (post+AFLink) | Finished | 75.926 | 65.281 | 88.391 | 76.910 | 96.590 | 1886 |
| 1073565 | 2026-11-29 14:10 | shangqingnie | SportsMOT harm=4 trainval90 e100 rank=12 dropout=0.05 (post+AFLink) | Finished | 76.016 | 65.487 | 88.321 | 77.024 | 96.510 | 1844 |
| 1074801 | 2026-11-30 08:11 | jojo0 | SportsMOT harm=4 trainval90 e100 column=65 (post+AFLink) | Finished | 76.136 | 65.631 | 88.404 | 77.109 | 96.602 | 1837 |
| 1074918 | 2026-11-30 10:10 | shangqingnie | SportsMOT harm=4 trainval90 e100 column=50 rank_tau=0.08 (post+AFLink) | Finished | 75.805 | 65.126 | 88.315 | 76.777 | 96.518 | 1876 |
| 1076806 | 2026-12-01 08:33 | jojo0 | SportsMOT R1 motion_loss_weight=2.0 trainval90 e100 (post+AFLink) | Finished | 76.039 | 65.573 | 88.258 | 77.109 | 96.490 | 1891 |
| 1076994 | 2026-12-01 11:14 | shangqingnie | SportsMOT R2 motion_loss_weight=0.5 trainval90 e100 (post+AFLink) | Finished | 76.031 | 65.417 | 88.450 | 77.037 | 96.635 | 1855 |
| 1078460 | 2026-12-02 08:12 | - | recorded locally | Finished | 76.115 | 65.589 | 88.411 | 77.187 | 96.565 | 1843 |
| 1078541 | 2026-12-02 09:49 | - | recorded locally | Finished | 75.694 | 64.988 | 88.248 | 76.746 | 96.535 | 1893 |
| 1080291 | 2026-12-03 08:12 | jojo0 | SportsMOT R1 e80 trainval90 (post+AFLink) (20261203) | Finished | 76.016 | 65.421 | 88.409 | 76.987 | 96.621 | 1857 |
| 1080501 | 2026-12-03 11:30 | shangqingnie | SportsMOT R2 e120 fallback trainval90 (post+AFLink) (20261203) | Finished | 75.948 | 65.335 | 88.369 | 76.942 | 96.603 | 1854 |
| 1081855 | 2026-12-04 08:11 | - | recorded locally | Finished | 75.937 | 65.283 | 88.410 | 76.953 | 96.623 | 1867 |
| 1081985 | 2026-12-04 10:16 | - | recorded locally | Finished | 76.320 | 65.990 | 88.346 | 77.467 | 96.609 | 1848 |
| 1083154 | 2026-12-05 08:12 | - | recorded locally | Finished | 76.001 | 65.402 | 88.399 | 76.947 | 96.590 | 1881 |
| 1083217 | 2026-12-05 10:01 | - | recorded locally | Finished | 75.936 | 65.286 | 88.405 | 76.893 | 96.604 | 1862 |
| 1087279 | 2026-12-07 20:22 | - | recorded locally | Finished | 76.241 | 65.762 | 88.471 | 77.281 | 96.654 | 1823 |
| 1087675 | 2026-12-08 00:40 | - | recorded locally | Failed | - | - | - | - | - | - |
| 1093538 | 2026-12-09 03:33 | - | recorded locally | Finished | 75.951 | 65.265 | 88.467 | 77.063 | 96.633 | 1841 |
| 1093598 | 2026-12-09 05:10 | - | recorded locally | Finished | 75.807 | 65.071 | 88.397 | 76.771 | 96.583 | 1885 |
| 1104115 | 2026-12-12 20:06 | jojo0 | SportsMOT #1068003 trainval90 e100, AFLink T=35 | Finished | 76.347 | 66.038 | 88.344 | 77.552 | 96.610 | 1837 |
| 1104791 | 2026-12-13 10:14 | jojo0 | SportsMOT #1068003 trainval90 e100, AFLink T=25 | Finished | 76.327 | 66.003 | 88.344 | 77.524 | 96.610 | 1840 |
| 1104920 | 2026-12-13 13:20 | shangqingnie | SportsMOT global shuffle + balanced batches, trainval90 e100, AFLink T=35 | Finished | 75.864 | 65.188 | 88.371 | 76.809 | 96.600 | 1909 |
| 1110475 | 2026-12-14 14:59 | - | ByteTrack host + zero-shot SHUTrack motion gate (TrackTrack train45 controller, no retraining, linear+AFLink post) | Finished | 64.083 | 52.788 | 77.869 | 72.152 | 95.520 | 2975 |

## MOT20（phase 16383，competition 10050）

台账内最佳：**67.017** — recorded locally（#1087415，2026-12-07 22:01）

| 提交 ID | 时间（本地） | 账号 | 实验 | 状态 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1063086 | 2026-11-21 21:39 | - | MOT20 formal_e100 (sqrt-size) | Finished | 66.637 | 69.283 | 64.270 | 82.661 | 77.752 | 635 |
| 1064223 | 2026-11-22 22:53 | - | MOT20 midpoint_e20 | Finished | 66.512 | 68.848 | 64.430 | 82.220 | 77.879 | 616 |
| 1064320 | 2026-11-23 00:48 | - | MOT20 e80 round | Finished | 66.635 | 69.200 | 64.342 | 82.518 | 77.812 | 619 |
| 1064623 | 2026-11-23 11:59 | - | MOT20 low-LR continuation | Finished | 66.587 | 69.170 | 64.276 | 82.534 | 77.748 | 633 |
| 1066968 | 2026-11-25 02:21 | - | MOT20 sample-proportional e100 | Finished | 66.531 | 68.913 | 64.410 | 82.325 | 77.834 | 632 |
| 1068664 | 2026-11-26 05:27 | jojo0 | MOT20 round1 harm=2 dropout=0 (sqrt-size) | Finished | 65.213 | 67.418 | 63.258 | 81.133 | 76.566 | 775 |
| 1069017 | 2026-11-26 11:20 | jojo0 | MOT20 round2 harm=1 dropout=0.05 (sqrt-size) | Finished | 66.481 | 68.918 | 64.310 | 82.203 | 77.813 | 646 |
| 1070250 | 2026-11-27 05:50 | shangqingnie | MOT20 harm=1.5 sqrt-size e100 | Finished | 65.949 | 68.376 | 63.790 | 81.753 | 77.059 | 728 |
| 1071481 | 2026-11-27 22:01 | jojo0 | MOT20 harm=0.75 sqrt-size e100 (staged) | Finished | 66.588 | 69.051 | 64.394 | 82.353 | 77.841 | 633 |
| 1071744 | 2026-11-28 02:20 | shangqingnie | MOT20 column=75 sqrt-size e100 (staged) | Finished | 66.598 | 69.267 | 64.209 | 82.538 | 77.663 | 639 |
| 1072345 | 2026-11-28 15:16 | jojo0 | MOT20 lr=7.5e-5 harm=1 col=50 sqrt e100 (e5e142f) | Finished | 66.510 | 68.854 | 64.422 | 82.425 | 77.926 | 653 |
| 1072435 | 2026-11-28 16:59 | shangqingnie | MOT20 column=35 harm=1 sqrt e100 (e5e142f) | Finished | 66.499 | 68.938 | 64.319 | 82.369 | 77.826 | 632 |
| 1073434 | 2026-11-29 11:29 | jojo0 | MOT20 lr=1.25e-4 harm=1 sqrt-size e100 (e5e142f) | Finished | 66.287 | 68.749 | 64.099 | 82.170 | 77.475 | 671 |
| 1073599 | 2026-11-29 14:45 | shangqingnie | MOT20 harm=0.5 sqrt-size e100 | Finished | 66.236 | 68.435 | 64.294 | 81.788 | 77.732 | 649 |
| 1074799 | 2026-11-30 08:11 | jojo0 | MOT20 rank=12 lr=1e-4 sqrt-size e100 | Finished | 66.490 | 68.866 | 64.374 | 82.256 | 77.841 | 656 |
| 1074991 | 2026-11-30 11:29 | shangqingnie | MOT20 rank=24 lr=1e-4 sqrt-size e100 | Finished | 66.599 | 69.206 | 64.265 | 82.445 | 77.666 | 640 |
| 1076797 | 2026-12-01 08:12 | jojo0 | MOT20 R1 motion_loss_weight=2.0 sqrt-size e100 (20261201) | Finished | 64.743 | 66.356 | 63.383 | 79.836 | 76.412 | 803 |
| 1076907 | 2026-12-01 09:34 | shangqingnie | MOT20 R2 motion_loss_weight=0.5 sqrt-size e100 (20261201) | Finished | 66.750 | 69.464 | 64.319 | 82.771 | 77.753 | 589 |
| 1078458 | 2026-12-02 08:11 | - | recorded locally | Finished | 66.576 | 69.046 | 64.372 | 82.330 | 77.872 | 608 |
| 1078647 | 2026-12-02 11:02 | - | recorded locally | Finished | 66.622 | 69.220 | 64.295 | 82.562 | 77.699 | 652 |
| 1080289 | 2026-12-03 08:11 | jojo0 | MOT20 R1 e80 (20261203) | Finished | 66.631 | 69.189 | 64.350 | 82.407 | 77.811 | 617 |
| 1080499 | 2026-12-03 11:29 | shangqingnie | MOT20 R2 e120 fallback sqrt-size mlw0.5 (20261203) | Finished | 66.817 | 69.556 | 64.359 | 82.867 | 77.834 | 602 |
| 1081852 | 2026-12-04 08:10 | - | recorded locally | Finished | 66.691 | 69.376 | 64.285 | 82.688 | 77.772 | 600 |
| 1082101 | 2026-12-04 12:17 | - | recorded locally | Finished | 66.786 | 69.465 | 64.385 | 82.879 | 77.891 | 592 |
| 1083151 | 2026-12-05 08:11 | - | recorded locally | Finished | 66.232 | 68.415 | 64.304 | 81.967 | 77.696 | 661 |
| 1083936 | 2026-12-05 23:29 | - | recorded locally | Finished | 66.442 | 68.814 | 64.329 | 82.162 | 77.783 | 652 |
| 1087159 | 2026-12-07 18:32 | - | recorded locally | Finished | 66.962 | 69.629 | 64.570 | 82.975 | 78.087 | 593 |
| 1087415 | 2026-12-07 22:01 | - | recorded locally | Finished | 67.017 | 69.762 | 64.554 | 83.093 | 78.038 | 603 |
| 1088189 | 2026-12-08 11:16 | - | recorded locally | Finished | 66.288 | 68.538 | 64.298 | 81.914 | 77.869 | 634 |
| 1093477 | 2026-12-09 01:55 | - | recorded locally | Finished | 66.601 | 69.081 | 64.384 | 82.420 | 77.809 | 638 |

## MOT17（phase 16382，competition 10049）

台账内最佳：**68.367** — recorded locally（#1081883，2026-12-04 08:39）

| 提交 ID | 时间（本地） | 账号 | 实验 | 状态 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1063098 | 2026-11-21 21:54 | - | MOT17 formal_e50 (init MOT20 e100) | Finished | 67.827 | 69.442 | 66.551 | 83.931 | 81.888 | 837 |
| 1064234 | 2026-11-22 23:11 | - | MOT17 midpoint_e20 | Finished | 67.672 | 68.983 | 66.696 | 83.709 | 82.147 | 813 |
| 1064329 | 2026-11-23 01:05 | - | MOT17 e80 (from MOT20 e80, 50 epochs) | Finished | 67.763 | 69.298 | 66.566 | 84.026 | 81.980 | 819 |
| 1064624 | 2026-11-23 12:00 | - | MOT17 low-LR continuation | Finished | 67.689 | 69.206 | 66.500 | 83.851 | 81.805 | 846 |
| 1066979 | 2026-11-25 02:45 | - | MOT17 sample-proportional e50 (from round-1 MOT20) | Finished | 67.814 | 69.434 | 66.527 | 84.282 | 81.998 | 795 |
| 1068665 | 2026-11-26 05:28 | jojo0 | MOT17 round1 harm=2 dropout=0 (init round1 MOT20) | Finished | 68.023 | 70.250 | 66.172 | 84.945 | 81.794 | 810 |
| 1069047 | 2026-11-26 12:04 | jojo0 | MOT17 from r1-MOT20 harm=2 dropout=0.05 (50e) | Finished | 68.007 | 70.226 | 66.166 | 84.895 | 81.733 | 831 |
| 1069953 | 2026-11-27 00:54 | shangqingnie | MOT17 harm=1.5 dropout=0 (init r1-MOT20 harm2 d0) | Finished | 68.028 | 69.901 | 66.508 | 84.464 | 82.098 | 804 |
| 1070802 | 2026-11-27 12:23 | jojo0 | MOT17 harm=1.5 lr=2e-5 (init r1-MOT20 harm2 d0) | Finished | 68.229 | 70.349 | 66.467 | 84.727 | 82.066 | 825 |
| 1070817 | 2026-11-27 12:39 | shangqingnie | MOT17 harm=1.5 lr=1e-5 (init MOT20 harm1 e100 #1063086) | Finished | 68.167 | 70.094 | 66.589 | 84.680 | 82.111 | 855 |
| 1072358 | 2026-11-28 15:34 | jojo0 | MOT17 harm=1.5 lr=2e-5 (init MOT20 harm1 e100 #1063086) | Finished | 67.691 | 69.325 | 66.394 | 84.139 | 81.703 | 921 |
| 1072366 | 2026-11-28 15:45 | shangqingnie | MOT17 harm=1.5 lr=3e-5 (init MOT20 harm2 e100 #1068664) | Finished | 68.176 | 70.187 | 66.520 | 84.647 | 82.120 | 747 |
| 1073455 | 2026-11-29 11:53 | jojo0 | MOT17 harm=1.5 lr=2.5e-5 (init #1068664) | Finished | 68.167 | 70.222 | 66.466 | 84.708 | 82.033 | 762 |
| 1073467 | 2026-11-29 12:14 | shangqingnie | MOT17 harm=2 lr=2e-5 (init #1068664) | Finished | 68.254 | 70.496 | 66.383 | 85.109 | 82.092 | 768 |
| 1074800 | 2026-11-30 08:11 | jojo0 | MOT17 harm=2 lr=2.5e-5 (init #1068664) | Finished | 68.322 | 70.609 | 66.406 | 85.195 | 82.092 | 747 |
| 1074816 | 2026-11-30 08:25 | shangqingnie | MOT17 harm=2.5 lr=2e-5 (init #1068664) | Finished | 67.833 | 70.014 | 66.023 | 84.682 | 81.501 | 801 |
| 1076805 | 2026-12-01 08:33 | jojo0 | MOT17 R1 warmup=208 lr=2.5e-5 harm=2 (init #1068664) | Finished | 68.045 | 70.179 | 66.278 | 85.002 | 81.847 | 777 |
| 1076908 | 2026-12-01 09:38 | shangqingnie | MOT17 R2 warmup=104 lr=2.5e-5 harm=2 (init #1068664) | Finished | 68.322 | 70.609 | 66.406 | 85.195 | 82.092 | 747 |
| 1078459 | 2026-12-02 08:11 | - | recorded locally | Finished | 68.227 | 70.516 | 66.314 | 85.058 | 81.966 | 801 |
| 1078552 | 2026-12-02 10:03 | - | recorded locally | Finished | 68.174 | 70.355 | 66.361 | 84.973 | 82.066 | 738 |
| 1080290 | 2026-12-03 08:11 | jojo0 | MOT17 R1 e40 (init #1068664) (20261203) | Finished | 68.289 | 70.588 | 66.365 | 85.184 | 82.000 | 786 |
| 1080302 | 2026-12-03 08:32 | shangqingnie | MOT17 R2 e60 fallback (init #1068664) (20261203) | Finished | 68.278 | 70.537 | 66.387 | 85.084 | 82.001 | 771 |
| 1081853 | 2026-12-04 08:11 | - | recorded locally | Finished | 68.309 | 70.619 | 66.373 | 85.266 | 82.006 | 744 |
| 1081883 | 2026-12-04 08:39 | - | recorded locally | Finished | 68.367 | 70.673 | 66.433 | 85.354 | 82.126 | 753 |
| 1083152 | 2026-12-05 08:11 | - | recorded locally | Finished | 68.247 | 70.459 | 66.407 | 85.060 | 82.067 | 768 |
| 1083153 | 2026-12-05 08:11 | - | recorded locally | Finished | 68.288 | 70.542 | 66.409 | 85.093 | 82.060 | 783 |
| 1085164 | 2026-12-06 21:49 | - | recorded locally | Finished | 67.283 | 68.480 | 66.429 | 83.389 | 81.839 | 828 |
| 1085187 | 2026-12-06 22:04 | - | recorded locally | Finished | 67.100 | 68.162 | 66.378 | 83.459 | 81.905 | 846 |
| 1085985 | 2026-12-07 09:36 | - | recorded locally | Finished | 66.899 | 67.959 | 66.184 | 82.801 | 81.660 | 864 |
| 1087494 | 2026-12-07 22:59 | - | recorded locally | Finished | 67.044 | 68.586 | 65.848 | 83.341 | 80.970 | 843 |
| 1088138 | 2026-12-08 10:05 | - | recorded locally | Finished | 67.519 | 68.792 | 66.588 | 83.730 | 81.944 | 888 |
| 1093406 | 2026-12-09 00:52 | - | recorded locally | Finished | 68.180 | 70.416 | 66.309 | 85.069 | 81.921 | 795 |
| 1096392 | 2026-12-10 09:57 | - | recorded locally | Finished | 67.545 | 69.160 | 66.274 | 83.910 | 81.796 | 894 |

## DanceTrack（phase 24635，competition None）

台账内最佳：**65.700** — DanceTrack trainval formal e80（#1064153，2026-11-22 20:36）

| 提交 ID | 时间（本地） | 账号 | 实验 | 状态 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1064153 | 2026-11-22 20:36 | - | DanceTrack trainval formal e80 | Finished | 65.700 | 51.500 | 83.900 | 66.800 | 93.500 | - |

