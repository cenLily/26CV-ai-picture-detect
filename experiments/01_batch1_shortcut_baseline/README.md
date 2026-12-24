# Round 01（Batch 1）：捷径诊断与重增强基线

## 目标与动机
验证标准训练（`clean`）在 JPEG / 缩放扰动与未见聚类（`leave_c3` / `leave_c2`）下的崩溃现象，并测试重增强 `antishortcut`、NPR 前端与从零 `convnext_tiny` 基线。

## 关键结果（详见 [batch1_summary.md](results/batch1_summary.md)）
| Split | 实验 | Clean Bal | Q60 Bal | Res75+Q60 Bal | Kaggle LB | 结论 |
| :---: | --- | :---: | :---: | :---: | :---: | --- |
| `fold0` | `r34_clean` | `0.9819` | `0.6450` | `0.6131` | — | 捷径暴露 |
| `fold0` | `r34_antishortcut` | `0.9238` | `0.8944` | `0.8250` | — | 重增强过伤原生纹理 |
| `fold0` | `r34_npr_antishortcut` | `0.9169` | `0.8925` | `0.8725` | `0.65000` | 晋级探索 `native_jpeg` |
| `fold0` | `convnext_antishortcut` | `0.5731` | `0.5706` | `0.5687` | — | 负对照（patchify 4×4 stem 欠拟合） |
| `leave_c3` | `r34_clean` | `0.9409` | `0.5040` | `0.5008` | — | 跨源随机猜测 |
| `leave_c2` | `r34_clean` | `0.8053` | `0.5004` | `0.4913` | — | 跨源随机猜测 |

- `b1_ens_rgb_npr_tta.csv`（277 fakes）：Kaggle Public LB `0.58300`。

## 目录索引
- `scripts/`：[summarize_batch1.py](scripts/summarize_batch1.py)
- `logs/`：12 组完整训练日志（`fold0` / `leave_c3` / `leave_c2`）
- `results/`：[batch1_summary.md](results/batch1_summary.md) 及各运行 `config.json` / `history.csv` / `eval_summary.json`
- `submissions/`：`b1_r34_npr.csv`、`b1_ens_rgb_npr_tta.csv`
