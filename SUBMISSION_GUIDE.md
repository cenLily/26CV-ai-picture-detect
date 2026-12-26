# eLearning 最终提交指南（第 18 周 · 1 月 5 日）

本页以 KD7 Full 为主模型。原 B6 集成保留为教师与对照。

## 一、小组成员（按论文首页顺序）

| 姓名 | 学号 |
|---|---|
| 严淅 | 24307140086 |
| 高鑫 | 24307140025 |
| 郑德泓 | 23307130129 |

---

## 二、Kaggle 记录

[比赛提交页](https://www.kaggle.com/competitions/ai-generated-image-detection/submissions)中，当前项目记录最高的两份公开榜提交如下。此清单不代表已在网站上完成最终勾选。

1. [kd7_full.csv](experiments/distill7/kd7_full.csv) 取得 **0.80600**，使用全量折外蒸馏，预测 350 张 AI 图（与 25 模型剪枝教师蒸馏的 [kd7_25t_full.csv](experiments/distill7_25t/kd7_25t_full.csv) 逐字节完全一致）。
2. [b6_drop_multiscale.csv](experiments/pruning/submissions/b6_drop_multiscale.csv) 与 [kd7_25t_fold0.csv](experiments/distill7_25t/kd7_25t_fold0.csv) 并列取得 **0.79900**：前者移除多尺度 ResNet 家族后保留 25 个模型（371.96M，预测 341 张 AI 图），后者仅用 25 模型教师在 `fold0` 上蒸馏单个 7.01M 学生（预测 329 张 AI 图）。

## 三、eLearning 材料

| 材料 | 文件与核对项 |
|---|---|
| 代码和检查点 | [GitHub 仓库](https://github.com/cenLily/26CV-ai-picture-detect) 与 [Hugging Face 公开权重仓库](https://huggingface.co/cen6655/26CV-ai-gen-images-detect)（含 `student/kd7_full.tar`、`pruning/`、`ablations/`、`teacher/b6_40model.tar` 及 `SHA256SUMS.txt`，详见 [CHECKPOINTS.md](CHECKPOINTS.md)）。 |
| 训练与评估记录 | [蒸馏日志和消融](experiments/distill7/README.md)、[25 模型教师蒸馏对照](experiments/distill7_25t/README.md)、[五家族移除](experiments/pruning/README.md)、[全量从零训练](experiments/full_scratch/README.md)、[精简实验](experiments/slimming/README.md)、[教师训练日志](logs/) 与 [历史实验](outputs/)。完整复训还需服务器的逐图预测及训练数据。 |
| 论文 | 最终版以 [paper/kd7_five/main.pdf](paper/kd7_five/main.pdf) 为准（[paper/03-experiment-report.pdf](paper/03-experiment-report.pdf) 仅为早期 Batches 1–7 归档版）。提交前核对论文中主结果、署名顺序（严淅、高鑫、郑德泓）、页数和权重对应关系。 |

## 四、结果摘要

项目仅使用课程数据和组内从零训练的权重。我们将 5 个家族的 8 个变体各训练 5 折，共 40 个分类器用于蒸馏。每张图使用对应验证折的 8 个教师分数。最终推理使用一个 7.01M 参数的 DenseNet121，公开榜达到 0.80600。全量普通续训对照和原 40 模型集成均为 0.79600。全量从零训练的单模取得 0.78800。将教师替换为剪掉多尺度 ResNet 的 25 模型集成（371.96M，`0.79900`）并在其余条件完全不变下重做蒸馏，`fold0` 单模学生由 `0.79700` 升至 `0.79900`（追平 25 模型教师），全量学生预测与 `kd7_full.csv` 逐字节一致（`0.80600`）。全部教师、学生、剪枝、全量从零训练及 25 模型教师蒸馏权重包已公开托管于 [Hugging Face](https://huggingface.co/cen6655/26CV-ai-gen-images-detect)（commit `79c0086dd0f562a34186252091b1979043a18fd2`）。
