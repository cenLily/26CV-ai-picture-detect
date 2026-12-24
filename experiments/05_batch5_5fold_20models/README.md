# Round 05（Batch 5）：全 5 折零泄漏 20 模型集成

## 目标与动机
将 4 个胜出空间家族（`patch16_r18_npr_srm`、`resnet50_l2_npr_srm`、`resnet50_l3_npr_srm`、`densenet121_npr_srm`）扩展到全 5 折交叉验证（Fold 0 复用 Batch 3/4，独立训练 Folds 1–4 共 16 个新模型），并在 `dataset.py` 中严格过滤每折验证集 Real 图对应的 AE 重建图（每池严格 3,200 张，零验证泄漏）。

## 关键结果（详见 [batch5_summary.md](results/batch5_summary.md)）
| 家族 / 集成 | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal |
| --- | :---: | :---: | :---: | :---: |
| Patch16-R18 (5F) | `0.9808 ± 0.0025` | `0.9974 ± 0.0009` | `0.9316 ± 0.0084` | `0.9185 ± 0.0086` |
| ResNet50-L2 (5F) | `0.9775 ± 0.0019` | `0.9978 ± 0.0004` | `0.9303 ± 0.0071` | `0.9113 ± 0.0096` |
| ResNet50-L3 (5F) | `0.9824 ± 0.0036` | `0.9978 ± 0.0011` | `0.9349 ± 0.0071` | `0.9073 ± 0.0121` |
| DenseNet121 (5F) | `0.9816 ± 0.0044` | `0.9977 ± 0.0010` | `0.9381 ± 0.0059` | `0.9085 ± 0.0064` |
| **20-Model OOF (N=8000)** | **`0.9824`** | **`0.9982`** | **`0.9381`** *(AUC `0.9847`)* | **`0.9245`** *(AUC `0.9802`)* |

- **Kaggle Public LB**：`b5_20model_gmm.csv` (`0.77400`, 386 fakes)、`b5_20model_gmm_eqprior.csv` (`0.77400`, 396 fakes)、`b5_20model_otsu.csv` (`0.76900`, 325 fakes)。
- **诊断结论（推动 Batch 6）**：① `infer_test.py` 在概率空间而非 logit 空间均值且使用了倒置 `tta4`；② 缺少全局感受野 `resnet50_npr`（L4）；③ `test.zip` 弱块效应（`blk≈1.002`）且残差能量低 ~30%，需引入 `native_mild` 与纯 RGB 异构模型。

## 目录索引
- `scripts/`：[summarize_batch5.py](scripts/summarize_batch5.py)（GMM 校准复用 Round 04 的 [calibrate_gmm.py](../04_batch4_orthogonal_families/scripts/calibrate_gmm.py) `--mode b5_20model`）
- `logs/`：16 份训练日志 + 4 份 `--tta4` 推理日志
- `results/`：[batch5_summary.md](results/batch5_summary.md)、[batch5_summary.json](results/batch5_summary.json)、`fold1..4/`
- `submissions/`：`b5_*.csv`
