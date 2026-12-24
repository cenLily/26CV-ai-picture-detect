# Round 03（Batch 3）：截断感受野深度消融 + 3-AE + 无监督 Otsu 校准

## 目标与动机
新增第 3 个高保真 AE 解码器 `pixelshuffle`（31.96 dB，肉眼质检剔除严重偏色的 `latent8x` 25.83 dB），消融 `ResNet50` 截断层（L2 / L3 / Full L4）与 SRM 滤波，并在测试集引入**零标签 1D Otsu Logit 校准**。

## 关键结果（详见 [batch3_summary.md](results/batch3_summary.md)）
| 实验 | Params | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal |
| --- | :---: | :---: | :---: | :---: | :---: |
| `r50_l2_npr_ae3` | `1.53M` | `0.9775` | `0.9972` | **`0.9431`** | `0.9100` |
| `r50_l2_npr_srm_ae3` | `1.53M` | `0.9775` | **`0.9981`** | `0.9350` | **`0.9225`** |
| `r50_l3_npr_ae3` | `8.66M` | **`0.9812`** | `0.9969` | `0.9394` | `0.9200` |
| `r50_full_npr_ae3` | `23.56M` | `0.9769` | `0.9963` | `0.9300` | `0.9094` |

- **Kaggle Public LB 突破**：`b3_r50_l2_npr_ae3.csv` (`0.65800`)、`b3_r50_l3_npr_ae3.csv` (`0.68000`)、`b3_ens_l2_l4_tta.csv` (`0.68900`, 精确率 ~97.0%)、`b3_ens4_rank_prior500.csv` (`0.73800`)、**`b3_ens4_logit_otsu359.csv` (`0.75900`，首次反超旧 V3 `0.74100`！)**。

## 复现校准
```bash
python experiments/03_batch3_multiscale_otsu/scripts/calibrate_prior.py
```

## 目录索引
- `scripts/`：[summarize_batch3.py](scripts/summarize_batch3.py)、[calibrate_prior.py](scripts/calibrate_prior.py)
- `logs/`：`ae_pixelshuffle.log`、`ae_latent8x.log`（剔除）及 4 组 `fold0` 训练日志
- `results/`：[batch3_summary.md](results/batch3_summary.md)、[ae4_preview.jpg](results/ae4_preview.jpg)、`fold0/`
- `submissions/`：`b3_*.csv`（含 4 个单模型 probs 与 3 份校准提交）
