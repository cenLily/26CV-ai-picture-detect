# AI 生成图像识别 · 技术报告（终版，易读版）

> **一句话总结**：在**禁止任何预训练模型与外部数据**的前提下，我们从“像素级取证诊断数据集捷径”出发，迭代完成了 **7 批共 55 个全 5 折从零训练模型（11 个变体）+ 跨源留出实验 + 严格消融**。B6 教师集成 **`b6_40model_grand_otsu.csv`**（5 个家族、8 个变体、40 个分类器）在 **8,000 张全 5 折 OOF 上达 98.50% Balanced Acc（AUROC 0.9985）**，并在 **Kaggle 公开榜取得 `0.79600`**，较旧版 V3（`0.74100`）提升 **+5.50 个百分点**、较 V4/V5（`0.59600/0.59800`）提升 **+20.0 个百分点**。

---

## 一、B6 教师集成的训练和推理流程

![B6 教师集成流程图](../paper/figures/overall_framework_final.png)

### 教师网络与训练用自编码器

![取证前端、多尺度 ResNet、DenseNet、Patch16、SE-ResNeXt 和三个独立自编码器](../paper/figures/network_architectures_final.png)

1. **训练增强**。两种策略均输出 `512×512` 图像。`native_jpeg` 保持原始几何尺寸，JPEG 质量范围为 45–95。`native_mild` 加入轻度缩放往返，JPEG 质量范围为 50–95。
2. **输入通道**。30 个分类器使用 RGB、NPR 和 SRM 共 15 通道。ResNet-50 L4 的 5 个分类器仅用 RGB 和 NPR 共 6 通道，纯 RGB 分支的 5 个分类器只用 3 通道。
3. **五家族融合**。DenseNet、Patch16、多尺度 ResNet、SE-ResNeXt 和纯 RGB 各占 20%。家族内的变体等权，每个变体训练 5 折，共 8 个变体、40 个分类器。
4. **教师推理**。先平均原图与水平翻转图的 logit，再按变体和家族融合。沿用项目的 Otsu 变体，B6 阈值为 −1.9285，1,000 张测试图中 340 张判为生成图。最终部署只运行 [KD7 单模型](../experiments/distill7/README.md)。

---

## 二、先找病根：为什么本地 98%，上榜却暴跌到 60%？

对 8,000 张训练集做像素级取证后（[forensic_spectra.png](../outputs/eda/forensic_spectra.png)、[noise_umap_clusters.png](../outputs/eda/noise_umap_clusters.png)），我们直接抓出三个捷径：

![数据取证频谱与块效应对比](../outputs/eda/forensic_spectra.png)

1. **假图偷偷带着 `8×8` JPEG 压缩印记**：虽然全部存成 `.png`，假图的 `8×8` 块效应中位数为 **1.053 vs 1.010**；**只靠 2 个数字做线性分类就能拿 77.21%（AUROC 0.782）**。
2. **真图自带中频驼峰**：真图在 `r ≈ 0.22–0.25 cycles/px` 处显著隆起，假图则单调衰减且 Nyquist 峰高出 `+0.50`。
3. **假图混有统计迥异的来源簇**：**C2（84.4% 假）**模糊、强块效应 `1.092`；**C3（81.3% 假）**锐利、高频能量强、弱块效应 `1.026`。

![噪声指纹 UMAP 聚类图](../outputs/eda/noise_umap_clusters.png)

不加防护的 `r34_clean` 原图考 **98.19%**，但一遇到 `JPEG Q60` 就跌到 **64.50%**；在未见过的 `leave_c3` / `leave_c2` 上更是跌成 **50.40% / 50.04%（纯抛硬币）**。

---

## 三、核心技术演进（Batch 1 → Batch 7 完整闭环）

![取证前端、训练样本构造与 L2 混合池化](../paper/figures/module_details_final.png)

[新版流程图 PDF](../paper/figures/overall_framework_final.pdf) · [新版网络图 PDF](../paper/figures/network_architectures_final.pdf) · [新版模块图 PDF](../paper/figures/module_details_final.pdf)

旧版详细图供查阅：[流程图](../outputs/figures/overall_framework.png) · [网络图](../outputs/figures/network_architectures.png) · [模块图](../outputs/figures/module_details.png)

1. **增强甜点区：`antishortcut` → `native_jpeg` → `native_mild`**
   - 破坏性重增强 `antishortcut` 抹掉了真图微痕，Kaggle 仅 `0.65000` / `0.58300`；
   - 无损 `native_jpeg`（仅翻转/旋转 + JPEG Q45–95）压回高精确率（**92.8%**），单折 `r50_npr_natjpeg_ae` 跃升至 **`0.70300`**；
   - 对 `test.zip` 的无监督体检发现测试集块效应极低（`blk≈1.002`）、`NPR` 残差弱 30%（`0.014` vs `0.020`），据此设计温和 **`native_mild`**（`p=0.40` 轻缩放往返 `0.75–0.95→512` + `JPEG Q50–95`）。**仅 15 个 `native_mild` 模型就冲到 `0.79300`！**
2. **三个独立训练的真图自编码器（AE）**
   - 仅用 `fold0` 训练部分的 3,200 张真图从零训练 `Deconv (31.84 dB)`、`Bilinear (30.85 dB)`、`PixelShuffle (31.96 dB)`；肉眼质检发现 `latent8x (25.83 dB)` 把绿色染偏成黄褐色，果断剔除（[ae4_preview.jpg](../outputs/batch3/ae4_preview.jpg)）。
   - 零缩放增强下，`Res75+Q60` 从 **89.94% → 93.87%**（+3.93 pt）。各折复用同一组 AE 权重。分类器只采样源图 ID 属于本折训练集的重建图。
3. **`stride=1` 取证前端 + `ConvNeXt` 起死回生**
   - 传统 `4×4` patchify stem 直接毁掉像素相位，从零训练的 `ConvNeXt-Tiny` 在 Batch 1 只有 **`57.31%`**；换成 `stride=1` 3×3 取证前端后，`fold0` 飙升至 **`95.81% / AUROC 0.9915`（+38.50 pt！）**。
4. **感受野截断与正交家族消融（含负对照）**
   - `ResNet50-L2` 仅 **1.53M 参数** 就拿到 **`0.9981 AUROC`**、C3 簇 100% 召回。
   - `Freq-YCbCr`（纯 2D-FFT，1.99M）虽与空间 CNN 相关性低（`r≈0.50`），但跨源泛化仅 **`0.59900`**；剔除它后，3 空间家族 Otsu 集成从 **`0.76200` 升至 `0.77900`**。
5. **Batch 5 → 6：Logit 空间 `ltta2` 修复与 40 模型大集成（`0.79600`）**
   - Batch 5 全 5 折 20 模型使用概率空间 `tta4`（且漏掉全局感受野 `L4`），LB 停在 `0.76900–0.77400`。
   - Batch 6 改为 **Logit 空间 `ltta2`** 并加入全局 `L4` + `native_mild` + 纯 RGB `ResNet50-RGB`，一举突破至 **`0.79600`**（无纯 RGB 的 35 模型为 `0.78900`，证明纯 RGB 单独贡献 **`+0.70 pt`**！）。
6. **Batch 7：Pure-RGB 比例 U 型曲线 & Otsu vs GMM 校准机理**
   - 扩至 **11 个变体共 55 个全 5 折模型**后，45 模型高分离度 OOF 在 `Q60` AUROC 达 **`0.9891`**、`Res75+Q60` 达 **`0.9435`**；`leave_c3` Q60 从 **`0.5040` 暴涨到 `0.8685`（+36.5 pt）**。
   - 线上对照揭示一条极其清晰的 **Pure-RGB 占比 U 型曲线**：`0%` (`0.789`) → **`20%` (`0.796` 峰值)** → `50%` (`0.784 / 0.783`) → `100%` (`0.768`，纯 RGB 仍超 V3 `+2.7 pt`)。
   - 同时揭露了为什么等方差 **1D Otsu** 全面胜过异方差 **1D GMM**：随着强模型把 Real 峰压得极窄（`σ0 = 0.17–0.40`，最高 `19.8σ` 分离），GMM 会把大量 Real 右肩误切为 Fake（`456–566` 张 → `0.766 / 0.748 / 0.730`），而 Otsu 始终稳稳落在精确率-召回率谷底（`325–341` 张 → `0.783–0.796`）。

---

## 四、关键实验图表一览

![训练曲线（含 ConvNeXt Stride-1 +38.5pt 修复）](../outputs/figures/training_curves.png)

![Kaggle 进展与 Pure-RGB 比例 U 型曲线](../outputs/figures/ablation_progression.png)

![11 个变体相关性热力图与 Otsu vs GMM 校准](../outputs/figures/grand_ensemble_calibration.png)

### 空间异常热力图与错例分析（`fold0` 验证集，零测试图像）

![空间异常定位与错例分析](../outputs/figures/qualitative_heatmaps.jpg)

`ResNet50-L2`（64×64）与 `ResNet50-L3 mild`（32×32）的局部响应图清晰展示了模型的判别机理：
- 典型真图（`train_5022.png`, C5）全图响应均为深蓝（`p=0.004`）；
- 模糊/块效应假图（`train_4245.png`, C2）与高频锐利假图（`train_5476.png`, C3）均出现全域红色高置信度响应（`p=0.980–0.997`）；
- 误报案例（`train_4727.png`, 真图但落入高压缩 C2 簇）说明重度历史压缩仍是最主要的 FP 来源；漏报案例（`train_7836.png`, C1）则展示了高自然度局部纹理下模型的保守边界。

---

## 五、相关文档与最终交付物

- **CVPR 2027 双栏正式实验报告**：[paper/03-experiment-report.pdf](../paper/03-experiment-report.pdf)
- **eLearning 提交与 Kaggle 勾选指南**：[SUBMISSION_GUIDE.md](../SUBMISSION_GUIDE.md)
- **权重清单与独立复现脚本**：[CHECKPOINTS.md](../CHECKPOINTS.md)、[src/reproduce_final_0796.sh](../src/reproduce_final_0796.sh)
- **完整数据表与逐折日志**：`outputs/batch{1..7}/`、`logs/batch{1..7}/`
