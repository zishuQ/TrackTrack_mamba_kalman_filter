# 保留的最高 test 权重与数据（2026-12-12）

规则：每个数据集只保留官方 test HOTA 最高的一个权重及其最小数据（权重、训练配置与曲线、提交记录、提交包、报告）。

## MOT20

- HOTA **67.017**，提交 1087415（Finished，2026-12-07 22:01）
- 提交包：`MOT20_67.017_1087415/submission/MOT20.zip`
- 权重：`MOT20_67.017_1087415/weights/epoch_112.pt`（epoch 112，sha256 353a272c13fa6867…）
- 配方：harm=1.0、motion_loss_weight=0.5、dropout=0.0、LR=0.0001、30352 步、warmup 271、shards 4

## MOT17

- HOTA **68.367**，提交 1081883（Finished，2026-12-04 08:39）
- 提交包：`MOT17_68.367_1081883/submission/MOT17.zip`
- 权重：`MOT17_68.367_1081883/weights/epoch_050.pt`（epoch 50，sha256 9cab5ba522aee37b…）
- 配方：harm=2.0、motion_loss_weight=0.75、dropout=0.0、LR=2.5e-05、5200 步、warmup 104、shards 1

## SportsMOT

- HOTA **76.347**，提交 1104115（Finished，2026-12-12 20:06）
- 提交包：`SportsMOT_76.347_1104115/submission/SportsMOT.zip`
- 权重：`SportsMOT_76.347_1104115/weights/epoch_100.pt`（epoch 100，sha256 407e975e554dfcf1…）
- 配方：harm=4.0、motion_loss_weight=None、dropout=0.05、LR=0.0001、62400 步、warmup 312、shards 1
