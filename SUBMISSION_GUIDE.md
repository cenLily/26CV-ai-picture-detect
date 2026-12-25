# eLearning 最终提交指南（第 18 周 · 1 月 5 日）

本页以 KD7 Full 为主模型。原 B6 集成保留为教师与对照。

## 一、小组成员（按论文首页顺序）

| 姓名 | 学号 |
|---|---|
| 郑德泓 | 23307130129 |
| 严淅 | 24307140086 |
| 高鑫 | 24307140025 |

---

## 二、Kaggle 记录

[比赛提交页](https://www.kaggle.com/competitions/ai-generated-image-detection/submissions)中，当前项目记录最高的两份公开榜提交如下。此清单不代表已在网站上完成最终勾选。

1. [kd7_full.csv](experiments/distill7/kd7_full.csv) 取得 **0.80600**，使用全量折外蒸馏，预测 350 张 AI 图。
2. [kd7_fold0.csv](experiments/distill7/kd7_fold0.csv) 取得 **0.79700**，使用同折蒸馏，预测 327 张 AI 图。

## 三、eLearning 材料

| 材料 | 文件与核对项 |
|---|---|
| 代码和检查点 | [GitHub 仓库](https://github.com/cenLily/26CV-ai-picture-detect) 与 [Hugging Face 公开权重仓库](https://huggingface.co/cen6655/26CV-ai-gen-images-detect)（含 `student/kd7_full.tar`、`pruning/`、`ablations/`、`teacher/b6_40model.tar` 及 `SHA256SUMS.txt`，详见 [CHECKPOINTS.md](CHECKPOINTS.md)）。 |
| 训练与评估记录 | [蒸馏日志和消融](experiments/distill7/README.md)、[精简实验](experiments/slimming/README.md)、[教师训练日志](logs/) 与 [历史实验](outputs/)。完整复训还需服务器的逐图预测及训练数据。 |
| 论文 | [原版报告](paper/03-experiment-report.pdf) 仅覆盖 Batches 1–7，尚未纳入 KD7。提交前核对论文中主结果、署名、页数和权重对应关系。 |

## 四、结果摘要

项目仅使用课程数据和组内从零训练的权重。我们将 8 个家族、5 折共 40 个分类器的预测用于蒸馏。每张图使用对应验证折的 8 个教师分数。最终推理使用一个 7.01M 参数的 DenseNet121，公开榜达到 0.80600。全量普通续训对照和原 40 模型集成均为 0.79600。全部检查点已公开上传至 [Hugging Face](https://huggingface.co/cen6655/26CV-ai-gen-images-detect)（commit `b01bfca9113314d28de6edc591a01e1fa6005b95`）。
