# Round 06（Batch 6）：Logit 空间 `ltta2` + `native_mild` + 40 模型异构大集成

## 目标与动机
1. 修复 `infer_test.py` 为 **Logit 空间均值** + 正立水平翻转 **`ltta2`**，并补全 5 折全局感受野 **`resnet50_npr`**（Wave 6A）。
2. 引入温和抗重采样增强 **`native_mild`** 与 3 个异构架构（Wave 6B）：纯 RGB `resnet50_rgb`、`seresnext50_npr_srm`、以及改 stride-1 stem 的 **`convnext_tiny_s1_npr_srm`**（`0.5731 → 0.9581` 消融对照）。
3. 将经过深水区取证验证的 3 个 `native_mild` 胜出家族扩到全 5 折（Wave 6C），组成 **8 家族 40 模型 Grand Heterogeneous Ensemble**。

## 关键结果（详见 [batch6_final_summary.md](results/batch6_final_summary.md) 与 [batch6_summary.md](results/batch6_summary.md)）
| 集成 / 提交 | Clean Bal / AUROC | Q60 Bal / AUROC | Res75+Q60 Bal / AUROC | Kaggle LB |
| --- | :---: | :---: | :---: | :---: |
| `b6_40model_grand_otsu.csv` (340) | `0.9850 / 0.9985` | **`0.9436 / 0.9875`** | **`0.9364 / 0.9843`** | **`0.79600`** *(历史最高！)* |
| `b6_15model_mild_only_otsu.csv` (333) | `0.9846 / 0.9982` | `0.9427 / 0.9866` | `0.9340 / 0.9828` | **`0.79300`** |
| `b6_35model_npr_mild_otsu.csv` (325) | **`0.9856 / 0.9986`** | `0.9426 / 0.9874` | `0.9329 / 0.9838` | `0.78900` |
| `b6_35model_npr_mild_gmm.csv` (422) | — | — | — | `0.78600` |
| `b6_40model_grand_gmm.csv` (456) | — | — | — | `0.76600` |

- **单模型新高**：`seresnext50_npr_srm_mild_ae3` Fold 4 **`bal=0.9875 / AUROC=0.9993`**。
- **关键突破**：仅加入纯 RGB 家族（`r50_rgb_mild_ae3`）即提升 **`+0.00700`**（`0.789 → 0.796`）。

## 复现校准
```bash
python experiments/06_batch6_logit_mild_40models/scripts/calibrate_b6.py
python experiments/06_batch6_logit_mild_40models/scripts/calibrate_b6_final.py
```

## 目录索引
- `scripts/`：[summarize_batch6.py](scripts/summarize_batch6.py)、[summarize_batch6_final.py](scripts/summarize_batch6_final.py)、[calibrate_b6.py](scripts/calibrate_b6.py)、[calibrate_b6_final.py](scripts/calibrate_b6_final.py)
- `logs/`：Wave 6A / 6B / 6C 全部训练与 `ltta2` 推理日志
- `results/`：[batch6_summary.md](results/batch6_summary.md)、[batch6_final_summary.md](results/batch6_final_summary.md)、`fold0..4/`
- `submissions/`：`b6_*.csv`（含 8 家族 5 折 `ltta2` probs 与各集成提交）
