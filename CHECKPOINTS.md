# 检查点与复现

> **公开权重仓库（Hugging Face）**：<https://huggingface.co/cen6655/26CV-ai-gen-images-detect>（commit `79c0086dd0f562a34186252091b1979043a18fd2`，公开可访问，含 `SHA256SUMS.txt`、`bundles.json` 与模型卡 `README.md`，共 23 个文件，含全部 10 个便携归档包）

| HF 仓库路径 | 说明 | 参数量 | Kaggle Public LB |
|---|---|---:|---:|
| [`student/kd7_full.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/student/kd7_full.tar) | **主结果独立推理包**（权重 + 代码 + CSV） | **7.01M** | **0.80600** |
| [`student/kd7_full_student.pt`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/student/kd7_full_student.pt) | **主结果单模型权重**（DenseNet121 NPR+SRM） | **7.01M** | **0.80600** |
| [`ablations/kd7_25t_full.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/ablations/kd7_25t_full.tar) | 25 模型剪枝教师全量蒸馏包（与 `kd7_full.csv` 逐字节一致） | 7.01M | **0.80600** |
| [`ablations/kd7_25t_fold0.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/ablations/kd7_25t_fold0.tar) | 25 模型剪枝教师 `fold0` 蒸馏包 | 7.01M | **0.79900** |
| [`ablations/kd7_fold0.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/ablations/kd7_fold0.tar) | 同折 `fold0` 蒸馏消融包 | 7.01M | 0.79700 |
| [`ablations/kd7_full_control.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/ablations/kd7_full_control.tar) | 全量 8,000 张无蒸馏对照包 | 7.01M | 0.79600 |
| [`ablations/kd7_control.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/ablations/kd7_control.tar) | 同折 `fold0` 无蒸馏对照包 | 7.01M | 0.79500 |
| [`ablations/full_scratch_e44.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/ablations/full_scratch_e44.tar) | 全量 8,000 张从零随机初始化基线（epoch 44） | 7.01M | 0.78800 |
| [`pruning/slim58_f0.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/pruning/slim58_f0.tar) | 4 模型精简集成包 | 57.65M | 0.79000 |
| [`pruning/slim15_f0.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/pruning/slim15_f0.tar) | 3 模型精简集成包 | 15.54M | 0.78800 |
| [`teacher/b6_40model.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/teacher/b6_40model.tar) | 完整 B6 40 模型教师 + 3 AE 归档 | 540.69M | 0.79600 |

```bash
# 快速下载主结果 KD7 Full（0.80600）
hf download cen6655/26CV-ai-gen-images-detect student/kd7_full.tar --local-dir .
```

## KD7 Full 单模型（主结果 0.80600）

独立推理包已公开托管于 Hugging Face（[`student/kd7_full.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/student/kd7_full.tar)），同时在项目服务器保留原档 `/datadrive1/v-xyan/CV-final/release/kd7_full.tar`。它包含一个 7,005,281 参数的 DenseNet121 NPR+SRM、推理代码、说明、校验清单和参考 CSV。推理不加载教师和 AE。仓库按原约定不提交二进制权重。

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `kd7_full.tar` | 28,661,760 | `401a82b8bc035fa8f4d7901e23f722ad686a62916b60d93c76b805fbffb613ce` |
| [kd7_full.csv](experiments/distill7/kd7_full.csv) | 17,016 | `bff335831869b0519d11c366e2701580e9e141702300d0fae10f9a5240fd12a9` |

[独立推理步骤](experiments/distill7/USAGE.md) · [完整训练依赖与复现](experiments/distill7/REPRODUCE.md) · [公开榜和配对消融](experiments/distill7/README.md)

同目录还有 [kd7_fold0.tar](experiments/distill7/results/fold0/export.log)（0.79700）、[kd7_control.tar](experiments/distill7/results/control/export.log)（0.79500）和 [kd7_full_control.tar](experiments/distill7/results/full_control/export.log)（0.79600）。链接指向对应打包日志和校验值。

后续补充实验：[25 模型教师蒸馏日志与说明](experiments/distill7_25t/README.md)（`kd7_25t_fold0` `0.79900`、`kd7_25t_full` `0.80600`）与 [全量从零训练基线](experiments/full_scratch/README.md)（`full_scratch_e44` `0.78800`）。

## B6 教师集成与早期实验

## 零、B6 教师 40 模型归档包（`b6_40model_grand_otsu.csv`, Public LB **`0.79600`**）

| 属性 | 值 |
|---|---|
| 公开下载链接（HF） | [`teacher/b6_40model.tar`](https://huggingface.co/cen6655/26CV-ai-gen-images-detect/blob/main/teacher/b6_40model.tar)（含 `teacher/MANIFEST.txt` 与 `teacher/b6_40model.SHA256SUMS.txt`） |
| 远端归档路径 | `/datadrive1/v-xyan/CV-final/release/final_40model_0796_checkpoints.tar` |
| 文件清单 | 40 个胜出分类器（8 家族 × 5 折）+ 3 个 Real-Only AE + `MANIFEST.txt` + `SHA256SUMS.txt`（共 **45** 项） |
| 归档大小 | **`2,178,785,280` 字节**（约 **2.03 GiB** / 2.1G） |
| SHA-256 | `6ef8a465e1c947f9889d6e5578f502f3b191e7dc086c3eeb8f95d6710c733f6c` |

### 解压与一键复现（`0.79600`）

```bash
# 1. 下载归档到仓库根目录后校验并解压
sha256sum final_40model_0796_checkpoints.tar
tar -xf final_40model_0796_checkpoints.tar
sha256sum -c release/SHA256SUMS.txt

# 2. 运行独立复现脚本（8 个 5 折家族 ltta2 推理 + 1D Otsu 校准）
source env.sh
bash src/reproduce_final_0796.sh
# 产出：outputs/submissions/batch6/b6_40model_grand_otsu.csv (340/1000 Fake, Public LB 0.79600)
```

---

## 一、从零自训 Real-Only 自编码器检查点（`outputs/batch2/ae_ckpts/`）

仅使用 `fold0` 训练集中的 **3,200 张 Real 图像**从零训练，用于构造语义完全一致的神经解码器困难负样本。

| 文件路径（远端 `/datadrive1/v-xyan/CV-final/` 下） | 结构 | 验证集 PSNR | 状态 |
|---|---|---:|---|
| `outputs/batch2/ae_ckpts/ae_deconv_best.pt` | 4× 瓶颈 + 转置卷积上采样 | **31.84 dB** | 采用（画质/色彩忠实） |
| `outputs/batch2/ae_ckpts/ae_bilinear_best.pt` | 4× 瓶颈 + 双线性插值 + 轻噪声 | **30.85 dB** | 采用（画质/色彩忠实） |
| `outputs/batch2/ae_ckpts/ae_pixelshuffle_best.pt` | 4× 瓶颈 + PixelShuffle 亚像素上采样 | **31.96 dB** | 采用（最锐利） |
| `outputs/batch3/` *(剔除)* `ae_latent8x_best.pt` | 8× 瓶颈 + 最近邻上采样 | 25.83 dB | **已剔除**（绿色树叶黄褐色偏色） |

## 二、分类器检查点清单（均 100% 随机初始化训练）

### Batch 1（`fold0` / `leave_c3` / `leave_c2` 捷径诊断与基线）
- `outputs/batch1/{fold0,leave_c3,leave_c2}/r34_clean/best.pt`（21.33M）
- `outputs/batch1/{fold0,leave_c3,leave_c2}/r34_antishortcut/best.pt`（21.33M）
- `outputs/batch1/{fold0,leave_c3,leave_c2}/r34_npr_antishortcut/best.pt`（21.33M）
- `outputs/batch1/{leave_c3,leave_c2}/r34_npr_realcentric/best.pt`（21.33M）
- `outputs/batch1/fold0/convnext_antishortcut/best.pt`（27.82M，负对照 `57.31%`）

### Batch 2 `native_jpeg`（无损 `512×512` + JPEG Q45–95 + EMA 0.995）
- `outputs/batch2_native/fold0/r34_natjpeg/best.pt`（21.33M）
- `outputs/batch2_native/fold0/r34_npr_natjpeg/best.pt`（21.33M）
- `outputs/batch2_native/fold0/r34_npr_natjpeg_ae/best.pt`（21.33M，2-AE）
- `outputs/batch2_native/fold0/r50_npr_natjpeg_ae/best.pt`（23.56M，2-AE，Kaggle **0.70300**）

### Batch 3（截断感受野深度消融 + 3-AE，4 模型 Otsu 集成 Kaggle **0.75900**）
- `outputs/batch3/fold0/r50_l2_npr_ae3/best.pt`（**1.53M**）
- `outputs/batch3/fold0/r50_l2_npr_srm_ae3/best.pt`（**1.53M**，`fold0` AUC **0.9981**）★*含入 B6 归档*
- `outputs/batch3/fold0/r50_l3_npr_ae3/best.pt`（**8.66M**）
- `outputs/batch3/fold0/r50_full_npr_ae3/best.pt`（23.56M）★*含入 B6 归档*

### Batch 4（4 大正交模型家族 + 3-AE，3 空间家族 Otsu 集成 Kaggle **0.77900**）
- `outputs/batch4/fold0/densenet121_npr_srm_ae3/best.pt`（7.01M）★*含入 B6 归档*
- `outputs/batch4/fold0/freq_ycbcr_ae3/best.pt`（1.99M，负对照消融，Kaggle **0.59900**）
- `outputs/batch4/fold0/patch16_r18_npr_srm_ae3/best.pt`（11.26M）★*含入 B6 归档*
- `outputs/batch4/fold0/r50_l3_npr_srm_ae3/best.pt`（8.66M）★*含入 B6 归档*

### Batch 5（全 5 折交叉验证 · 4 大空间家族，零泄漏 3-AE 池，Kaggle `0.77400`）★*含入 B6 归档*
Fold 0 复用 Batch 3/4 同配置权重，Folds 1–4 均独立训练（`seed = 42 + fold`），每折严格过滤本折验证集 Real 图对应的 AE 重建图：
- `outputs/batch5/fold{1..4}/patch16_r18_npr_srm/best.pt`（11.26M，5-Fold Clean `0.9808 ± 0.0025`）
- `outputs/batch5/fold{1..4}/resnet50_l2_npr_srm/best.pt`（1.53M，5-Fold Clean `0.9775 ± 0.0019`）
- `outputs/batch5/fold{1..4}/resnet50_l3_npr_srm/best.pt`（8.66M，5-Fold Clean `0.9824 ± 0.0036`）
- `outputs/batch5/fold{1..4}/densenet121_npr_srm/best.pt`（7.01M，5-Fold Clean `0.9816 ± 0.0044`）

### Batch 6（B6 教师 **40 模型 8 家族异构大集成** · Kaggle **`0.79600`**）★*含入 B6 归档*
- **Wave 6A — 全局感受野 `resnet50_npr`（`native_jpeg`，Fold 0 复用 Batch 3）**：
  - `outputs/batch6/fold{1..4}/resnet50_npr/best.pt`（23.56M，5-Fold Clean `0.9749 ± 0.0048`）
- **Wave 6B — Stride-1 ConvNeXt 消融对照（仅 `fold0`，未纳入 B6 集成）**：
  - `outputs/batch6/fold0/convnext_s1_npr_srm_mild_ae3/best.pt`（27.95M，Clean `0.9581` / AUC `0.9915`，较 Batch 1 `0.5731` 提升 **+38.50 pt**）
- **Wave 6C — 3 大 `native_mild` 胜出家族（全 5 折，F0–F4 独立训练）**：
  - `outputs/batch6/fold{0..4}/r50_rgb_mild_ae3/best.pt`（23.56M，纯 RGB，5-Fold Clean `0.9710 ± 0.0027`）
  - `outputs/batch6/fold{0..4}/seresnext50_npr_srm_mild_ae3/best.pt`（25.56M，5-Fold Clean **`0.9841 ± 0.0023`**，F4 **`0.9875 / AUC 0.9993`**）
  - `outputs/batch6/fold{0..4}/densenet121_npr_srm_mild_ae3/best.pt`（7.01M，5-Fold Clean **`0.9835 ± 0.0043`**）

### Batch 7（消融扩折至 11 家族 55 模型 + `leave_c3/c2` 跨源对照，Kaggle `0.78400 / 0.78300 / 0.76800`）
- **3 个额外全 5 折家族**（用于验证 Pure-RGB 占比 U 型曲线与 Otsu vs GMM 校准机理）：
  - `outputs/batch7/fold{0..4}/seresnext50_rgb_mild_ae3/best.pt`（25.56M，纯 RGB，Clean `0.9758 ± 0.0059`，`14.4σ`）
  - `outputs/batch7/fold{0..4}/densenet121_rgb_mild_ae3/best.pt`（7.00M，纯 RGB，Clean `0.9764 ± 0.0009`，`11.4σ`）
  - `outputs/batch7/fold{0..4}/r50_l3_mild_ae3/best.pt`（8.66M，Clean **`0.9840 ± 0.0029`**）
- **跨源 `leave_c3 / leave_c2` 论文对照（`outputs/batch7_xgen/`）**：
  - `outputs/batch7_xgen/leave_c3/{dn121_natjpeg_ae3,dn121_mild_ae3,seresnext50_mild_ae3}/best.pt`
  - `outputs/batch7_xgen/leave_c2/{seresnext50_mild_ae3,r50_rgb_mild_ae3}/best.pt`
