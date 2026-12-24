# Round 02（Batch 2）：`native_jpeg` 无损几何 + 自训 Real-Only 自编码器

## 目标与动机
去除破坏原生像素几何的重缩放/高斯模糊/频谱丢弃增强，改用无损 `512×512` 的 **`native_jpeg`**（翻转/旋转 + JPEG Q45–95 `p=0.50`），并仅用 `fold0` 真实图从零训练 2 个 4× 瓶颈自编码器（`deconv` 31.84 dB、`bilinear` 30.85 dB）构造神经解码器困难负样本。

## 关键结果（详见 [batch2_native_summary.md](results/batch2_native_summary.md)）
| 实验 | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal | Kaggle LB |
| --- | :---: | :---: | :---: | :---: | :---: |
| `r34_natjpeg` | `0.9756` | `0.9961` | `0.9419` | `0.8081` | — |
| `r34_npr_natjpeg` | `0.9794` | `0.9970` | `0.9431` | `0.8994` | — |
| `r34_npr_natjpeg_ae` (2-AE) | **`0.9812`** | `0.9971` | **`0.9500`** | **`0.9387`** | `0.66300` |
| `r50_npr_natjpeg_ae` (2-AE) | `0.9788` | **`0.9972`** | `0.9387` | `0.9313` | **`0.70300`** *(精确率 ~92.8%)* |

- `b2_ens3_npr_tta.csv`（混入无 AE 模型）：`0.65800`。

## 目录索引
- `scripts/`：[summarize_batch2.py](scripts/summarize_batch2.py)（训练使用共享 [train.py](../../src/train.py) 与 [train_ae.py](../../src/train_ae.py)）
- `logs/ae_and_antishortcut/`：AE 训练日志（`ae_deconv`, `ae_bilinear`）与早期 EMA/AE 探索日志
- `logs/native_jpeg/`：`native_jpeg` 4 组正式实验日志
- `results/`：[batch2_native_summary.md](results/batch2_native_summary.md)、[ae_recon_preview.jpg](results/ae_recon_preview.jpg)、`fold0/`
- `submissions/`：`b2_r34_npr_natjpeg_ae_tta.csv`、`b2_r50_npr_natjpeg_ae_tta.csv`、`b2_ens3_npr_tta.csv` (+ `.probs.csv`)
