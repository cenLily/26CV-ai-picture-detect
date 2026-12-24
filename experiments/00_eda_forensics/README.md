# Round 00：物理取证探索性数据分析（Forensic EDA）

## 目标与动机
在搭建任何检测网络之前，对全部 **8,000 张 `512×512 RGB PNG` 训练集**进行像素级与频域级物理取证，定位潜在伪影捷径（shortcut）与生成器子分布聚类，指导后续数据增强、网络前端设计与划分策略。

## 核心发现
- **8×8 JPEG 块效应捷径**：仅用 `(block_h, block_v)` 两个标量即可在训练集获得 **77.21% Acc / 0.782 AUROC**（Fake 中位数 `1.053` vs Real `1.010`）。
- **噪声指纹聚类（UMAP）**：Fake 图像明显分裂为 **C2**（84.4% Fake，重块效应 `1.092`，377 KB）和 **C3**（81.3% Fake，锐利高频，弱块效应 `1.026`，638 KB）；后续据此设计 `leave_c2` / `leave_c3` 跨源泛化划分。
- **中频能量差异**：Real 图像在 `r ≈ 0.22–0.25 cycles/px` 存在显著中频峰。

## 复现命令
```bash
source env.sh
python experiments/00_eda_forensics/scripts/eda.py
python src/splits.py
```

## 目录索引
- `scripts/`：[eda.py](scripts/eda.py)
- `logs/`：[eda.log](logs/eda.log)
- `results/`：[summary.json](results/summary.json)、[forensic_spectra.png](results/forensic_spectra.png)、[noise_umap_clusters.png](results/noise_umap_clusters.png)、[cluster_representatives.jpg](results/cluster_representatives.jpg)、[samples_real_grid.jpg](results/samples_real_grid.jpg)、[samples_fake_grid.jpg](results/samples_fake_grid.jpg)
