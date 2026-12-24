# Round 07（Batch 7）：纯 RGB & `native_mild` 扩折（55 模型）+ 跨源 `leave_c3/c2` 消融表

## 目标与动机
针对 Batch 6 的两项强信号：① 纯 RGB 单独贡献 `+0.00700` LB 增益；② `native_mild` Real 峰分离度远高于旧 `native_jpeg` 局部模型（`serx_m 19.8σ` vs `pt16_nj/l2_nj 3.5σ`），本轮扩充 2 个全新纯 RGB 5 折家族（`seresnext50_rgb`、`densenet121_rgb`）、升级 `r50_l3_mild` 至 5 折，并补全论文所需的 `leave_c3 / leave_c2` 跨源消融表。

## 关键结果（详见 [batch7_summary.md](results/batch7_summary.md)）
| 集成 / 家族 | Clean Bal / AUROC | Q60 Bal / AUROC | Res75+Q60 Bal / AUROC | Real 峰分离度 |
| --- | :---: | :---: | :---: | :---: |
| `seresnext50_rgb` (5F, 纯 RGB) | `0.9758 ± 0.0059` | `0.9395 ± 0.0093` | **`0.9306 ± 0.0068`** | **`14.4σ`** |
| `densenet121_rgb` (5F, 纯 RGB) | `0.9764 ± 0.0009` | `0.9336 ± 0.0075` | `0.9140 ± 0.0050` | **`11.4σ`** |
| `r50_l3_mild` (5F) | **`0.9840 ± 0.0029`** | `0.9288 ± 0.0062` | `0.9211 ± 0.0075` | `7.8σ` |
| **15-Model Pure-RGB (`mild`)** | `0.9781 / 0.9975` | **`0.9463 / 0.9879`** | **`0.9417 / 0.9852`** | **`15.37σ`** |
| **30-Model All-Mild 6-Family** | **`0.9845 / 0.9986`** | **`0.9464 / 0.9889`** | **`0.9426 / 0.9865`** | **`15.17σ`** |
| **45-Model High-Sep 9-Family** | `0.9838 / 0.9985` | `0.9459 /` **`0.9891`** | **`0.9435 / 0.9867`** | **`15.37σ`** |
| **55-Model Full 11-Family** | **`0.9848 / 0.9986`** | `0.9451 / 0.9887` | `0.9410 / 0.9862` | — |

- **跨源泛化**：`leave_c3` `seresnext50_mild_ae3` 达到 Clean `0.9763 / AUC 0.9976`、Q60 **`0.8685`**（较 B1 `r34_clean` `+36.5 pt`）、Res75+Q60 **`0.8189`**；`leave_c2` 达到 Q60 **`0.6817`**、Res75+Q60 **`0.6455`**。
- **待提交首选**：`b7_45model_clean9fam_otsu.csv`（341）、`b7_30model_mild6fam_otsu.csv`（330）、`b7_15model_pure_rgb_otsu.csv`（372）。（注意 `gmm75` 因 `s0≈0.18` 极窄峰偏宽至 542/566，仅作备选对照。）

## 复现校准
```bash
python experiments/07_batch7_pure_rgb_xgen_55models/scripts/calibrate_b7_final.py
```

## 目录索引
- `scripts/`：[summarize_batch7.py](scripts/summarize_batch7.py)、[calibrate_b7_final.py](scripts/calibrate_b7_final.py)
- `logs/`：15 份主训练日志 + 5 份 `xgen_` 跨源日志 + 3 份 `ltta2` 推理日志
- `results/`：[batch7_summary.md](results/batch7_summary.md)、[batch7_summary.json](results/batch7_summary.json)、`fold0..4/`、`xgen/leave_{c2,c3}/`
- `submissions/`：`b7_*.csv`
