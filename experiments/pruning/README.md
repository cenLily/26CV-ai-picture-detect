# B6 逐家族移除消融

**5 个家族，8 个变体，40 个分类器。** 每次从完整 B6 独立移除一个家族的全部变体及其五折权重。剩余四个家族各占 25%，家族内变体等权。纯 RGB 组只含 RGB ResNet-50，删除多尺度组时仍保留该分支。

[四份新增提交 CSV](submissions/) · [公开榜登记表](public_scores.csv) · [消融结果](results/ablation.csv)

| 移除家族 | 移除的变体 | 保留模型 | 节省参数 | OOF 均值 | 变化（百分点） | 测试改判 | 公开榜 |
|---|---|---:|---:|---:|---:|---:|---:|
| [完整 B6](../../outputs/submissions/batch6/b6_40model_grand_otsu.csv) | 无 | 40 | 0 | 95.500% | 0 | 0 | 0.796 |
| [DenseNet](submissions/b6_drop_densenet.csv) | JPEG、Mild | 30 | 70.05M | 95.421% | −0.079 | 8 | 0.794 |
| [Patch16 MIL](submissions/b6_drop_pt16.csv) | Patch16 ResNet-18 | 35 | 56.30M | 95.442% | −0.058 | 7 | 0.791 |
| [多尺度 ResNet](submissions/b6_drop_multiscale.csv) | L2、L3、L4 | 25 | 168.74M | 95.450% | −0.050 | 5 | **0.799** |
| [SE-ResNeXt](submissions/b6_drop_serx.csv) | SE-ResNeXt-50 | 35 | 127.82M | 95.250% | −0.250 | 9 | 0.795 |
| [纯 RGB](../../outputs/submissions/batch6/b6_35model_npr_mild_otsu.csv) | 纯 RGB ResNet-50 | 35 | 117.79M | 95.371% | −0.129 | 19 | 0.789 |

## 公开榜与折外验证

相对 0.796 的完整 B6，移除多尺度 ResNet 是五组中唯一公开榜上涨的方案（+0.3 个百分点）。它保留 25 个模型和 371.96M 参数，减少 31.21% 的推理参数，估算千图前向耗时从 107.24 秒降至 72.45 秒。1,000 张中只有 5 张改判，折外均值下降 0.050 个百分点。这个结果限于本次公开榜，不能据此断言多尺度信息本身有害。

移除纯 RGB 在公开榜损失最大（−0.7 个百分点），其次是 Patch16（−0.5）、DenseNet（−0.2）和 SE-ResNeXt（−0.1）。SE-ResNeXt 在折外验证中的移除损失最大。两种评估的数据、折数和阈值不同。原始 40 个教师仍用于蒸馏，25 模型版只用于消融。

## 结果口径

- 折外验证每张图只用各变体对应的留出折，按单视图 logit 的零阈值分类。分别计算原图、JPEG Q60、缩放再 JPEG Q60 的平衡准确率，三者等权平均。按折和类别分层对 8,000 张图配对重采样 10,000 次，保留每图的三种视图。区间未校正多重比较，不涵盖重新训练的不确定性。
- 测试用原图和水平翻转平均 logit，在各变体内平均五折，按家族融合，沿用 B6 历史批量阈值实现。每组独立重算阈值，原函数遗漏最小的 99 项的行为也保持不变。参数量按测试时实际保留的全部分类器计算。
- [逐家族结果](results/ablation.csv)和[分条件表现](results/by_condition.csv)显示，SE 移除降幅最大，多尺度组移除节省参数最多。移除纯 RGB 的 1,000 个预测与已提交的 B6 35 模型版逐行一致，复用[项目记录](../../README.md)的成绩。其余四项分数按组员提供的 Kaggle 截图中状态为 Complete 的单份 CSV 记录。ZIP 仅供打包，不参与评分。
- [家族相关性](results/pairwise.csv)先融合组内变体，再计算五家族之间的十对关系。Patch16 和多尺度家族在无标签测试集上的相关系数为 0.973，在 8,000 张有标签图上的分类分歧从原图的 92 张上升至缩放再 JPEG 的 471 张。单次删除测量整个家族的边际作用，无法单独归因于某个输入特征。
- [文件与校验值](results/submission_manifest.csv) · [改判样本](results/changed_predictions.csv) · [家族图](figures/redundancy.png) · [参数开销](figures/tradeoff.png)

历史 B6 与移除纯 RGB 的 CSV 按 Git 存储的 LF 换行计算 SHA-256，四份新增提交按文件原始字节计算。

## 复现

从仓库根目录运行第一条命令即可用已提交的五折均值复现四份提交文件和本地 ZIP，无需 GPU。第二条命令用于复算完整结果，依赖 [slimming 采集的缓存](../slimming/README.md)，默认位于 `experiments/pruning/inputs/`，也可用 `--inputs` 指定。更新 public_scores.csv 后重新运行完整分析即可刷新结果表。第三条命令用 ReportLab 绘制图表。

```powershell
python -B experiments/pruning/study.py --submissions-only
python -B experiments/pruning/study.py
python -B experiments/pruning/figures.py
```

本轮只比较五个完整家族。历史逐变体文件和原始缓存均不随仓库发布。
