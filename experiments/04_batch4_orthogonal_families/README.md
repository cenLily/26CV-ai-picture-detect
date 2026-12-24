# Round 04（Batch 4）：4 大正交模型家族与 3 空间家族集成

## 目标与动机
在 `fold0` 统一 `native_jpeg + 3-AE` 协议下探索 4 类不同归纳偏置的架构：`DenseNet121`、`Freq-YCbCr`（纯频域+色度）、`Patch16-R18`（128×128 局部 MIL）与 `ResNet50-L3-SRM`，并验证异方差 GMM 校准。

## 关键结果（详见 [batch4_summary.md](results/batch4_summary.md)）
| 实验 | Params | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal | Kaggle LB |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `densenet121_npr_srm_ae3` | `7.01M` | **`0.9831`** | **`0.9985`** | **`0.9425`** | `0.9025` | — |
| `freq_ycbcr_ae3` *(负对照)* | `1.99M` | `0.9575` | `0.9938` | `0.8850` | `0.8037` | `0.59900` |
| `patch16_r18_npr_srm_ae3` | `11.26M` | `0.9819` | `0.9981` | `0.9406` | **`0.9269`** | — |
| `r50_l3_npr_srm_ae3` | `8.66M` | `0.9812` | `0.9980` | `0.9419` | `0.9169` | — |

- **正交集成验证**：移除跨源失效的 `freq_ycbcr` 后，`b4_grand4fam_otsu.csv` (`0.76200`) → **`b4_spatial3fam_otsu.csv` (`0.77900`，313 fakes，精确率 ~94.6%)**；`b4_grand4fam_prior500.csv` (`0.71800`)；`b4_spatial3fam_gmm_eqprior.csv` (`0.77000`，438 fakes 偏深)。

## 复现校准
```bash
python experiments/04_batch4_orthogonal_families/scripts/calibrate_grand.py
python experiments/04_batch4_orthogonal_families/scripts/calibrate_gmm.py --mode b4_spatial3fam
```

## 目录索引
- `scripts/`：[summarize_batch4.py](scripts/summarize_batch4.py)、[calibrate_grand.py](scripts/calibrate_grand.py)、[calibrate_gmm.py](scripts/calibrate_gmm.py)
- `logs/`：4 组 `fold0` 训练日志
- `results/`：[batch4_summary.md](results/batch4_summary.md)、`fold0/`
- `submissions/`：`b4_*.csv`（含各家族 probs、Otsu、Prior-500 与 GMM 提交）
