# 检查点文件（Checkpoints）清单与外部链接说明

按课程提交要求 **(1) 最终代码和检查点文件（checkpoint），允许 link 到外部文件**：  
为保持 GitHub 仓库轻量清晰，所有 `.pt` 权重文件未直接提交到 Git，均完整保存在远端 A100 服务器 `/datadrive1/v-xyan/CV-final/outputs/` 下。最终提交 eLearning 前，可将选中集成模型的 `.pt` 文件打包上传至 **GitHub Release / Hugging Face / 网盘**，在此处填入下载链接即可。

> **外部下载链接（待最终选模后补充）**：`<TBD: GitHub Release / Hugging Face / Cloud Drive URL>`

## 一、从零自训 Real-Only 自编码器检查点（`outputs/batch2/ae_ckpts/`）

仅使用 `fold0` 训练集中的 **3,200 张 Real 图像**从零训练，用于构造语义完全一致的神经解码器困难负样本。

| 文件路径（远端 `/datadrive1/v-xyan/CV-final/` 下） | 结构 | 验证集 PSNR | 状态 |
|---|---|---:|---|
| `outputs/batch2/ae_ckpts/ae_deconv_best.pt` | 4× 瓶颈 + 转置卷积上采样 | **31.84 dB** | 采用（画质/色彩忠实） |
| `outputs/batch2/ae_ckpts/ae_bilinear_best.pt` | 4× 瓶颈 + 双线性插值 + 轻噪声 | **30.85 dB** | 采用（画质/色彩忠实） |
| `outputs/batch2/ae_ckpts/ae_pixelshuffle_best.pt` | 4× 瓶颈 + PixelShuffle 亚像素上采样 | **31.96 dB** | 采用（最锐利） |
| `outputs/batch3/` *(剔除)* `ae_latent8x_best.pt` | 8× 瓶颈 + 最近邻上采样 | 25.83 dB | **已剔除**（绿色树叶出现黄褐色偏色） |

## 二、分类器检查点清单（均 100% 随机初始化训练）

### Batch 1（`fold0` / `leave_c3` / `leave_c2` 捷径诊断与基线）
- `outputs/batch1/{fold0,leave_c3,leave_c2}/r34_clean/best.pt`（21.33M）
- `outputs/batch1/{fold0,leave_c3,leave_c2}/r34_antishortcut/best.pt`（21.33M）
- `outputs/batch1/{fold0,leave_c3,leave_c2}/r34_npr_antishortcut/best.pt`（21.33M）
- `outputs/batch1/{leave_c3,leave_c2}/r34_npr_realcentric/best.pt`（21.33M）
- `outputs/batch1/fold0/convnext_antishortcut/best.pt`（27.82M，负对照）

### Batch 2 `native_jpeg`（无损 `512×512` + JPEG Q45–95 + EMA 0.995）
- `outputs/batch2_native/fold0/r34_natjpeg/best.pt`（21.33M）
- `outputs/batch2_native/fold0/r34_npr_natjpeg/best.pt`（21.33M）
- `outputs/batch2_native/fold0/r34_npr_natjpeg_ae/best.pt`（21.33M，2-AE）
- `outputs/batch2_native/fold0/r50_npr_natjpeg_ae/best.pt`（23.56M，2-AE，Kaggle **0.70300**）

### Batch 3（截断感受野深度消融 + 3-AE，4 模型 Otsu 集成 Kaggle **0.75900**）
- `outputs/batch3/fold0/r50_l2_npr_ae3/best.pt`（**1.53M**）
- `outputs/batch3/fold0/r50_l2_npr_srm_ae3/best.pt`（**1.53M**，`fold0` AUC **0.9981**）
- `outputs/batch3/fold0/r50_l3_npr_ae3/best.pt`（**8.66M**）
- `outputs/batch3/fold0/r50_full_npr_ae3/best.pt`（23.56M）

### Batch 4（4 大正交模型家族 + 3-AE，3 空间家族 Otsu 集成 Kaggle **0.77900**）
- `outputs/batch4/fold0/densenet121_npr_srm_ae3/best.pt`（7.01M）
- `outputs/batch4/fold0/freq_ycbcr_ae3/best.pt`（1.99M，负对照消融，Kaggle **0.59900**）
- `outputs/batch4/fold0/patch16_r18_npr_srm_ae3/best.pt`（11.26M）
- `outputs/batch4/fold0/r50_l3_npr_srm_ae3/best.pt`（8.66M）

### Batch 5（全 5 折交叉验证 · 4 大空间家族共 20 模型，零泄漏 3-AE 池）
Fold 0 复用 Batch 3/4 同配置最优权重，Folds 1–4 均独立训练（`seed = 42 + fold`），且每折 `ImageForensicDataset` 严格过滤掉本折验证集 Real 图对应的 AE 重建图（每池严格 3,200 张）：
- `outputs/batch5/fold{1..4}/patch16_r18_npr_srm/best.pt`（11.26M，5-Fold Clean `0.9808 ± 0.0025`）
- `outputs/batch5/fold{1..4}/resnet50_l2_npr_srm/best.pt`（1.53M，5-Fold Clean `0.9775 ± 0.0019`）
- `outputs/batch5/fold{1..4}/resnet50_l3_npr_srm/best.pt`（8.66M，5-Fold Clean `0.9824 ± 0.0036`，F3 AUROC **0.9987**）
- `outputs/batch5/fold{1..4}/densenet121_npr_srm/best.pt`（7.01M，5-Fold Clean `0.9816 ± 0.0044`，Q60 **0.9381**）

## 三、推理复现示例

```bash
# 以 Batch 5 的 20 模型 4× Dihedral TTA 为例（每个家族独立输出 probs，再做异方差 GMM / Otsu 校准）
python src/infer_test.py --tta4 --save_probs \
  --ckpts outputs/batch4/fold0/patch16_r18_npr_srm_ae3/best.pt \
          outputs/batch5/fold{1,2,3,4}/patch16_r18_npr_srm/best.pt \
  --out_csv outputs/submissions/b5_5fold_patch16.csv

python src/calibrate_gmm.py --mode b5_20model
```
