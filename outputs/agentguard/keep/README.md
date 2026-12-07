# 保留的最高 test 权重与数据（2026-12-07）

规则：每个数据集只保留官方 test HOTA 最高的一个权重及其最小数据（权重、训练配置与曲线、提交记录、提交包、报告）。

## MOT20

- HOTA **66.962**，提交 1087159（Finished，2026-12-07 18:32）
- 提交包：`MOT20_66.962_1087159/submission/MOT20.zip`
- 权重：`MOT20_66.962_1087159/weights/epoch_120.pt`（epoch 120，sha256 a15862dfb627a136…）
- 配方：harm=1.0、motion_loss_weight=0.5、dropout=0.0、LR=0.0001、32520 步、warmup 271、shards 4

## MOT17

- HOTA **68.367**，提交 1081883（Finished，2026-12-04 08:39）
- 提交包：`MOT17_68.367_1081883/submission/MOT17.zip`
- 权重：`MOT17_68.367_1081883/weights/epoch_050.pt`（epoch 50，sha256 9cab5ba522aee37b…）
- 配方：harm=2.0、motion_loss_weight=0.75、dropout=0.0、LR=2.5e-05、5200 步、warmup 104、shards 1

## SportsMOT

- HOTA **76.32**，提交 1068003（Finished，2026-11-25 20:20）
- 提交包：`SportsMOT_76.320_1068003/submission/SportsMOT.zip`
- 权重：`SportsMOT_76.320_1068003/weights/epoch_100.pt`（epoch 100，sha256 407e975e554dfcf1…）
- 配方：harm=4.0、motion_loss_weight=None、dropout=0.05、LR=0.0001、62400 步、warmup 312、shards 1
