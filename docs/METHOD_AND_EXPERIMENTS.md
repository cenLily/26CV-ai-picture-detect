# 方法原理与实验方案说明（From-Scratch AI 生成图像识别）

> **硬约束**：全部网络权重均从随机初始化训练（`weights=None` / `pretrained=False`），不使用任何外部数据集或预训练权重；`test.zip` 仅在模型权重与无监督校准规则冻结后执行纯前向推理。

---

## 一、问题诊断与数据取证（EDA）

我们对全部 **8,000 张 `512×512 RGB PNG` 训练图像**（4,000 Real / 4,000 Fake）做了像素级物理取证（详见 [eda.py](../experiments/00_eda_forensics/scripts/eda.py) 与 `experiments/00_eda_forensics/results/`），发现三个决定后续全部设计的关键事实：

1. **隐蔽的 8×8 JPEG 压缩历史捷径**
   - 定义 8×8 网格边界与内部相邻像素绝对差分比：
     $$B_h = \frac{\mathbb{E}_{i \equiv 7 \pmod 8} |I_{i+1,j} - I_{i,j}|}{\mathbb{E}_{i \not\equiv 7 \pmod 8} |I_{i+1,j} - I_{i,j}|}, \quad B_v = \frac{\mathbb{E}_{j \equiv 7 \pmod 8} |I_{i,j+1} - I_{i,j}|}{\mathbb{E}_{j \not\equiv 7 \pmod 8} |I_{i,j+1} - I_{i,j}|}$$
   - 虽然容器格式统一为 PNG，Real 图的中位数为 `1.002 / 1.002`（无压缩块效应），Fake 图右偏拉出长尾（`block_max` 中位数 `1.053`，p90 达 `1.164`）。**仅凭这 2 个数字做线性逻辑回归，5-Fold 准确率高达 77.21%（AUROC = 0.782）。**
2. **Real 类的中频带宽驼峰与 Fake 类的周期性 Nyquist 峰**
   - 在中心 `256×256` 区域提取中值滤波高频残差 $r = x - \text{median}_3(x)$ 并做 Hann 加窗 2D 实傅里叶变换。
   - Real 图（典型 ImageNet-1k 实拍照片）在 $r \approx 0.22\text{–}0.25\ \text{cycles/px}$ 出现显著驼峰（中位对数功率 ~1.9），而 Fake 图呈单调衰减且 `(0.5, 0) / (0, 0.5)` Nyquist 能量高出 **+0.50**。
3. **Fake 类并非单一来源，而是包含统计特征迥异的子域**
   - 基于无内容噪声指纹（归一化径向频谱、方向能量、周期尖峰、8×8 块效应、RGB 跨通道残差相关与峰度）做 `UMAP + KMeans(6)`：
     - **C2 簇（1,274 张，84.4% Fake）**：体积小（中位 377 KB）、画面发糊平滑、**强 JPEG 块效应（1.092）**；
     - **C3 簇（761 张，81.3% Fake）**：体积大（中位 638 KB）、**弱块效应（1.026）**、高频段 $r>0.35$ 能量异常高亮；
     - **C5 簇（1,621 张，90.7% Real）**：典型清晰自然照片。

---

## 二、验证协议设计

在 [src/splits.py](../src/splits.py) 中仅采用两种干净直觉的划分，摒弃冗杂嵌套审计：
1. **标准 5-Fold 分层交叉验证**（`fold0`：6,400 train / 1,600 val，用于所有架构与方法消融）；
2. **跨噪声子域留出验证**（`leave_c2` 与 `leave_c3`）：整簇留出重压缩模糊簇 C2 或高频锐利簇 C3 作为未见域测试集，专门检验跨生成器泛化能力。

同时在每轮最佳检查点上统一测试三种推理条件：
- `clean`：原始 `512×512` PNG；
- `jpeg60`：整图 JPEG Q60 重编码；
- `resize75_q60`：双三次下采样至 `384×384` → 放大回 `512×512` → JPEG Q60。

---

## 三、核心方法设计与数学原理

### 3.1 无早期下采样的取证前端与显式高频算子（[src/models.py](../src/models.py)）

标准 ImageNet 主干在第一层即采用 `kernel=7, stride=2` + `maxpool(stride=2)`，直接混叠破坏像素级相邻相关性。我们将全部空间网络前端统一替换为**首层 `stride=1` 的 3 层残差友好 Stem**：
- `Conv3x3(in_ch → 32, s=1) → BN → SiLU`
- `Conv3x3(32 → 64, s=2) → BN → SiLU`
- `Conv3x3(64 → 64, s=2) → BN → SiLU`

并在输入端显式拼接两类互补的物理残差通道：
1. **NPR（Neighboring Pixel Relationships，Tan et al., CVPR 2024）**：
   $$\text{NPR}(x) = \text{clip}\Big(4 \cdot \big(x - \text{Up}_{\text{nearest}}(\text{Down}_{\text{nearest}}(x, 0.5))\big),\ -4,\ 4\Big)$$
   几乎零计算开销，直接刻画 $2\times 2$ 像素块内的局部插值/上采样伪影。
2. **3 组经典对称 $5\times 5$ SRM 高通滤波核**（逐 RGB 通道深度卷积，共 9 通道，放大 8 倍并截断至 `[-4, 4]`）：
   - 2 阶 Laplacian（归一化系数 $1/4$）；
   - 3 阶 Square 高通核（归一化系数 $1/12$）；
   - 对角交叉差分核（归一化系数 $1/2$）。

### 3.2 `native_jpeg` 训练策略（保留原生像素几何）

对比实验（Batch 1 → Batch 2）发现：**过度破坏性增强**（强缩放 0.6–0.95 + 高斯模糊 + 频带遮蔽）虽然把本地压测曲线拉平，却同时毁掉了真实照片里的微弱原生证据，导致 Kaggle 误报激增（精确率跌至 ~71%）。  
因此正式方案采用 **`native_jpeg`**（[src/dataset.py](../src/dataset.py)）：
- 100% 保持 `512×512` 原生像素几何（**零缩放、零模糊、零色彩抖动**）；
- 仅施加无损几何变换（水平翻转 `p=0.50`、90° 旋转 `p=0.25`）与随机整图 JPEG 重编码（`Q ∈ [45, 95]`, `p=0.50`），破除 8×8 网格捷径而不破坏局部相位。

### 3.3 从零自训多解码器 Real-Only 重构增强（[src/train_ae.py](../src/train_ae.py)）

灵感来自 DRCT/DIRE：**真实照片从未经过神经网络解码器，而所有生成图像本质上都经过了神经网络解码器**。在严格禁止外部预训练权重的约束下，我们**仅使用 `fold0` 训练集中的 3,200 张 Real 图**，从零训练多组不同上采样结构的轻量 4× 瓶颈自编码器（潜空间 `16×128×128`），采用锐度保持损失：
$$\mathcal{L}_{\text{AE}} = \| \hat{x} - x \|_1 + 0.5\big(\| \nabla_x \hat{x} - \nabla_x x \|_1 + \| \nabla_y \hat{x} - \nabla_y x \|_1\big)$$

- `ae_deconv`（转置卷积 `ConvTranspose2d` 上采样）：验证 PSNR **31.84 dB** ✅
- `ae_bilinear`（双线性插值 + 轻潜空间噪声 `σ=0.02`）：验证 PSNR **30.85 dB** ✅
- `ae_pixelshuffle`（`PixelShuffle(2)` 亚像素上采样）：验证 PSNR **31.96 dB** ✅
- `ae_latent8x`（8× 瓶颈 `16×64×64`）：验证 PSNR 25.83 dB，但**肉眼质检发现绿色树叶出现严重黄褐色偏色**（详见 `experiments/03_batch3_multiscale_otsu/results/ae4_preview.jpg`），已果断剔除以防引入颜色捷径。

训练分类器时，以概率 `ae_prob ∈ {0.25, 0.35, 0.40}` 将假图样本替换为某张真实图的随机 AE 重构版本（再经完全相同的 `native_jpeg` 增强）。由于 `(Real, AE(Real))` **语义、构图、色彩 100% 一致**，网络被迫丢弃物体语义捷径、直接学习“自然成像 vs 神经解码器痕迹”。

### 3.4 四大真正正交的从零训练模型家族

| 家族 | 代表模型 | 参数量 | 设计动机 |
|---|---|---:|---|
| **1. 截断受限感受野 ResNet-50** | `r50_l2_npr_srm` / `r50_l3_npr_srm` / `r50_full_npr` | 1.53M / 8.66M / 23.56M | 剥夺深层 `layer4` 记忆整图语义的能力，配混合空间汇聚 $z = 0.4\bar{L} + 0.3\sum \alpha_i L_i + 0.3\,\text{Top25\%}(L)$ 及 `0.15` 弱局部 BCE 监督 |
| **2. 跨层稠密复用 DenseNet-121** | `densenet121_npr_srm` | 7.01M | 稠密拼接让浅层高频取证特征直通最终分类头，局部梯度流通极强 |
| **3. 原生 16 图块 MIL ResNet-18** | `patch16_r18_npr_srm` | 11.26M | 切为 16 块原生 `128×128` 图块（训练随机抽 8 块、推理看满 16 块），混合 MIL 汇聚 |
| **4. 2D 频谱 + YCbCr 色度 CNN** | `freq_ycbcr_cnn` | 1.99M | GPU 端提取 16 个 `128×128` 窗口的 `3×3` 残差 2D FFT 功率谱（均值、标准差、高低纹理四分位差、径向相对谱、物理频率坐标 `(fy, fx, r)` 共 15 通道）+ 12 维跨通道色度残差相关性统计，**与空间 CNN 高度正交** |

### 3.5 无监督跨生成器 Logit 校准（[calibrate_prior.py](../experiments/03_batch3_multiscale_otsu/scripts/calibrate_prior.py), [calibrate_grand.py](../experiments/04_batch4_orthogonal_families/scripts/calibrate_grand.py)）

在 `test.zip` 上，由于存在未见生成器域偏移，多个高精度模型在 `thr=0.50` 下均表现为**极高精确率（~93%–97%）但低召回率**（大量测试样本 logit 聚集在 `[-4.5, -2.0)`，假图则拉平分布在 `[-1.5, +4.0)`）。

在**完全不使用测试集标签**的前提下，我们在集成平均 logit 分布 $z_i = \frac{1}{M}\sum_m \log\frac{p_{m,i}}{1-p_{m,i}}$ 上采用 **1D Otsu 最大类间方差阈值**：
$$t^* = \arg\max_t \; \omega_0(t)\,\omega_1(t)\,\big(\mu_0(t) - \mu_1(t)\big)^2$$
自动寻找双峰谷底切分点。在 Batch 3 多尺度集成上，该无监督校准将 Kaggle 得分从 **0.68900 直接拉升至 0.75900（+7.0 pt）**。

---

## 四、训练配置与核心实验结果汇总

- **硬件与精度**：4× NVIDIA A100 80GB PCIe，`bfloat16` 混合精度，PyTorch `2.6.0+cu124`。
- **优化器**：`AdamW(lr=1e-3, wd=0.02)`，4 轮线性 warmup + Cosine 退火至 `1e-5`，梯度裁剪 `1.0`，标签平滑 `0.05`，`EMA decay=0.995`（Batch 2–4），推理统一使用水平翻转 TTA。

### 4.1 关键消融汇总（`fold0`，详见 `experiments/01..04_*/results/`）

- **`r34_clean`（无增强）**：Clean **98.19%**（AUC 0.9978），但 `JPEG60` 跌至 **64.50%**、`Res75+Q60` 跌至 **61.31%**（`leave_c3` / `leave_c2` 加 JPEG60 直接跌成 **50.4% / 50.0%** 抛硬币！）。
- **`native_jpeg` + NPR + Real-AE 单调递进**：
  - `r34_natjpeg`：Clean 97.56% | JPEG60 94.19% | Res75+Q60 80.81%
  - `r34_npr_natjpeg`：Clean 97.94% | JPEG60 94.31% | Res75+Q60 89.94%（+9.13 pt）
  - `r34_npr_natjpeg_ae`（2-AE）：Clean **98.12%** | JPEG60 **95.00%** | Res75+Q60 **93.87%**（零缩放增强，比 RGB 暴涨 **+13.06 pt**！）
- **Batch 3 & 4 四大新家族（3-AE）**：
  - `r50_l2_npr_srm_ae3`（1.53M）：Clean 97.75% | AUC **0.9981** | JPEG60 93.50% | Res75+Q60 92.25%
  - `r50_l3_npr_srm_ae3`（8.66M）：Clean 98.12% | AUC **0.9980** | JPEG60 94.19% | Res75+Q60 91.69%
  - `patch16_r18_npr_srm_ae3`（11.26M）：Clean 98.19% | AUC **0.9981** | JPEG60 94.06% | Res75+Q60 **92.69%**
  - `densenet121_npr_srm_ae3`（7.01M）：Clean **98.31%** | AUC **0.9985** | JPEG60 **94.25%** | Res75+Q60 90.25%
  - `freq_ycbcr_ae3`（1.99M，纯频域）：Clean 95.75% | AUC **0.9938** | JPEG60 88.50% | Res75+Q60 80.37%

### 4.2 四家族正交性验证（`test.zip` 两两 Logit 相关系数）

| | DenseNet121 | Freq-YCbCr | Patch16-R18 | ResNet50-MS |
|---|---:|---:|---:|---:|
| **DenseNet121** | 1.000 | **0.497** | 0.913 | 0.947 |
| **Freq-YCbCr** | **0.497** | 1.000 | **0.498** | **0.521** |
| **Patch16-R18** | 0.913 | **0.498** | 1.000 | 0.955 |
| **ResNet50-MS** | 0.947 | **0.521** | 0.955 | 1.000 |

三大空间家族高度一致（`0.91–0.96`），而 **`Freq-YCbCr` 与它们仅呈 `0.497–0.521` 的低相关性**，实现了真正意义上的频域/空间域互补。

### 4.3 下一步计划（论文撰写前）
1. 在 Kaggle 上实测 Batch 4 导出的跨家族联合提交 CSV（`b4_grand4fam_otsu.csv`、`b4_spatial3fam_otsu.csv`、`b4_freq_ycbcr.csv`、`b4_grand4fam_prior500.csv`）；
2. 根据 Kaggle 反馈选出最强 2–3 个正交家族，用 4× A100 跑满 **5-Fold 全量集成**（同时补齐 `leave_c2` / `leave_c3` 最终对照表）；
3. 导出可视化解释图（`ResNet50-L2` / `Patch16` 空间异常热力图 + 典型错例分析）；
4. 最后统一撰写并编译 ≤8 页 CVPR 2027 双栏课程论文。
