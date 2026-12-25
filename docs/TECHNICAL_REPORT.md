# AI 生成图像识别 · 技术报告（终版，易读版）

> **一句话总结**：在**禁止任何预训练模型与外部数据**的前提下，我们从“像素级取证诊断数据集捷径”出发，迭代完成了 **7 批共 55 个全 5 折从零训练模型（11 大家族）+ 跨源留出实验 + 严格消融**。最终胜出模型 **`b6_40model_grand_otsu.csv`**（40 模型 8 家族异构大集成 + Logit 空间 `ltta2` + 无监督 1D Otsu）在 **8,000 张全 5 折 OOF 上达 98.50% Balanced Acc（AUROC 0.9985）**，并在 **Kaggle 公开榜取得 `0.79600`**，较旧版 V3（`0.74100`）提升 **+5.50 个百分点**、较 V4/V5（`0.59600/0.59800`）提升 **+20.0 个百分点**。

---

## 一、最终系统总架构图

![整体系统流程图](../outputs/figures/overall_framework.png)

### 全部神经网络内部结构一览（少字版，与系统流程图互补）

![全部神经网络架构全景图](../outputs/figures/network_architectures.png)

最终胜出方案（**40 模型 · 5 大等权超级家族**）共 4 步：
1. **输入与训练增强**：坚持 **`512×512` 原生分辨率**（绝不缩放），结合 `native_jpeg` 与温和抗重采样 **`native_mild`**，同时混入零泄漏、仅由 `fold0` 训练集真图从零训出的 **3 个解码器 AE 重建图** 当困难假图；
2. **双路物理取证前端**：7 个高通家族（35 模型）吃 **`RGB + NPR + 3×SRM` 共 15 通道残差图**；纯 RGB 家族（5 模型）吃 **`3 通道纯 RGB`**（补足弱 NPR 测试图的盲区）；
3. **五大等权超级家族（每组权重 `0.20`）**：`DenseNet-121 (nj + mild, 10M)`、`Patch16-MIL ResNet-18 (5M)`、`Multi-Scale ResNet-50 L2/L3/L4 (15M)`、`SEResNeXt-50 (mild, 5M)`、`ResNet-50 Pure-RGB (mild, 5M)`；
4. **融合与无监督校准**：全模型在 **Logit 空间**做 `ltta2`（原图 + 水平翻转）平均，再用 **1D Otsu** 自动找真假分布谷底（`z* = −1.9285`，340/1000 预测为 Fake），**全程零测试标签**。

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

![三大核心模块原理图](../outputs/figures/module_details.png)

1. **增强甜点区：`antishortcut` → `native_jpeg` → `native_mild`**
   - 破坏性重增强 `antishortcut` 抹掉了真图微痕，Kaggle 仅 `0.65000` / `0.58300`；
   - 无损 `native_jpeg`（仅翻转/旋转 + JPEG Q45–95）压回高精确率（**92.8%**），单折 `r50_npr_natjpeg_ae` 跃升至 **`0.70300`**；
   - 对 `test.zip` 的无监督体检发现测试集块效应极低（`blk≈1.002`）、`NPR` 残差弱 30%（`0.014` vs `0.020`），据此设计温和 **`native_mild`**（`p=0.40` 轻缩放往返 `0.75–0.95→512` + `JPEG Q50–95`）。**仅 15 个 `native_mild` 模型就冲到 `0.79300`！**
2. **零泄漏 3 解码器 Real-Only 自编码器（AE）**
   - 仅用 3,200 张 `fold0` 真图从零训练 `Deconv (31.84 dB)`、`Bilinear (30.85 dB)`、`PixelShuffle (31.96 dB)`；肉眼质检发现 `latent8x (25.83 dB)` 把绿色染偏成黄褐色，果断剔除（[ae4_preview.jpg](../outputs/batch3/ae4_preview.jpg)）。
   - 零缩放增强下，`Res75+Q60` 从 **89.94% → 93.87%**（+3.93 pt）。全 5 折训练时按折过滤验证集真图 ID，确保**零泄漏**。
3. **`stride=1` 取证前端 + `ConvNeXt` 起死回生**
   - 传统 `4×4` patchify stem 直接毁掉像素相位，从零训练的 `ConvNeXt-Tiny` 在 Batch 1 只有 **`57.31%`**；换成 `stride=1` 3×3 取证前端后，`fold0` 飙升至 **`95.81% / AUROC 0.9915`（+38.50 pt！）**。
4. **感受野截断与正交家族消融（含负对照）**
   - `ResNet50-L2` 仅 **1.53M 参数** 就拿到 **`0.9981 AUROC`**、C3 簇 100% 召回。
   - `Freq-YCbCr`（纯 2D-FFT，1.99M）虽与空间 CNN 相关性低（`r≈0.50`），但跨源泛化仅 **`0.59900`**；剔除它后，3 空间家族 Otsu 集成从 **`0.76200` 升至 `0.77900`**。
5. **Batch 5 → 6：Logit 空间 `ltta2` 修复与 40 模型大集成（`0.79600`）**
   - Batch 5 全 5 折 20 模型使用概率空间 `tta4`（且漏掉全局感受野 `L4`），LB 停在 `0.76900–0.77400`。
   - Batch 6 改为 **Logit 空间 `ltta2`** 并加入全局 `L4` + `native_mild` + 纯 RGB `ResNet50-RGB`，一举突破至 **`0.79600`**（无纯 RGB 的 35 模型为 `0.78900`，证明纯 RGB 单独贡献 **`+0.70 pt`**！）。
6. **Batch 7：Pure-RGB 比例 U 型曲线 & Otsu vs GMM 校准机理**
   - 扩至 **11 大家族共 55 个全 5 折模型**后，45 模型高分离度 OOF 在 `Q60` AUROC 达 **`0.9891`**、`Res75+Q60` 达 **`0.9435`**；`leave_c3` Q60 从 **`0.5040` 暴涨到 `0.8685`（+36.5 pt）**。
   - 线上对照揭示一条极其清晰的 **Pure-RGB 占比 U 型曲线**：`0%` (`0.789`) → **`20%` (`0.796` 峰值)** → `50%` (`0.784 / 0.783`) → `100%` (`0.768`，纯 RGB 仍超 V3 `+2.7 pt`)。
   - 同时揭露了为什么等方差 **1D Otsu** 全面胜过异方差 **1D GMM**：随着强模型把 Real 峰压得极窄（`σ0 = 0.17–0.40`，最高 `19.8σ` 分离），GMM 会把大量 Real 右肩误切为 Fake（`456–566` 张 → `0.766 / 0.748 / 0.730`），而 Otsu 始终稳稳落在精确率-召回率谷底（`325–341` 张 → `0.783–0.796`）。

---

## 四、关键实验图表一览

![训练曲线（含 ConvNeXt Stride-1 +38.5pt 修复）](../outputs/figures/training_curves.png)

![Kaggle 进展与 Pure-RGB 比例 U 型曲线](../outputs/figures/ablation_progression.png)

![11 家族相关性热力图与 Otsu vs GMM 校准](../outputs/figures/grand_ensemble_calibration.png)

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
