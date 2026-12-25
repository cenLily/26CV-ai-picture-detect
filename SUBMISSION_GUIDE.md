# eLearning 最终提交指南（第 18 周 · 1 月 5 日）

本项目的全部实验、日志整理、模型打包与 CVPR 2027 双栏实验报告已全部完成。

## 一、小组成员（按论文首页顺序）

| 姓名 | 学号 |
|---|---|
| 郑德泓 | 23307130129 |
| 严淅 | 24307140086 |
| 高鑫 | 24307140025 |

---

## 二、Kaggle 竞赛最终选模提醒

> [!IMPORTANT]
> 请务必在团队主力 Kaggle 账号的 **Submissions** 页面手动勾选以下 **2 份最高分提交** 作为最终榜单计分（[竞赛页面](https://www.kaggle.com/competitions/ai-generated-image-detection/submissions)）：
> 1. **`outputs/submissions/batch6/b6_40model_grand_otsu.csv`** — Public LB **`0.79600`**（历史最高，+5.50 pt vs 旧版 V3 `0.74100`；340/1000 预测为 Fake）
> 2. **`outputs/submissions/batch6/b6_15model_mild_only_otsu.csv`** — Public LB **`0.79300`**（第二高，仅 15 个 `native_mild` 模型；333/1000 预测为 Fake）
>
> *注：此前截图账号上手动勾选了 `b7_30model_mild6fam_otsu (0.78400)` 与 `b7_45model_clean9fam_otsu (0.78300)`，如在同一队伍/账号提交请记得切换回上述 `0.79600` 与 `0.79300` 两份。*

---

## 三、eLearning 三项提交清单

| 要求条目 | 对应文件 / 链接 | 状态 |
|---|---|---|
| **(1) 最终代码和检查点文件**（允许外链） | 代码仓库：<https://github.com/cenLily/26CV-ai-picture-detect>（含 `src/`、`env.sh`、`src/reproduce_final_0796.sh`）；<br>权重归档：远端服务器 `/datadrive1/v-xyan/CV-final/release/final_40model_0796_checkpoints.tar`（含 40 个胜出分类器 + 3 个 Real-Only AE 权重 + `MANIFEST.txt` + `SHA256SUMS.txt`） | 需上传 `.tar` 至 GitHub Release / Hugging Face / 网盘，并把公开下载链接填入 [CHECKPOINTS.md](CHECKPOINTS.md) |
| **(2) 训练日志**（含 loss/accuracy 曲线、逐 epoch 结果、配置） | 仓库内 `logs/batch{1..7}/`、`outputs/batch{1..7}/`（含每折 `history.csv`、`config.json`、`eval_summary.json`、`val_preds.csv`）及 `outputs/figures/` 曲线图 | 已全部就绪并同步至 GitHub |
| **(3) 课程论文（实验报告）**（CVPR 2027 双栏 PDF，正文 ≤ 8 页） | [paper/03-experiment-report.pdf](paper/03-experiment-report.pdf)（源码位于 `paper/main.tex`、`paper/references.bib`、`paper/vendor/`） | 已编译并通过版面与页数检查 |

---

## 四、上传权重归档参考命令（任选一种）

在本地打包提交或上传前，先在服务器确认归档完整：

```bash
cd /datadrive1/v-xyan/CV-final/release
ls -lh final_40model_0796_checkpoints.tar SHA256SUMS.txt MANIFEST.txt
```

推荐方式：
- **GitHub Release**（需将 >2 GB 单个文件拆分成两卷 `split -b 1500m` 或直接用 Hugging Face Model Repo，因 GitHub Release 单文件上限为 2 GiB）；
- **Hugging Face / 复旦或商业网盘**：直接上传单个 `final_40model_0796_checkpoints.tar` 并开启公开只读链接，将链接填入 [CHECKPOINTS.md](CHECKPOINTS.md) 顶部。

---

## 五、可直接粘贴的 eLearning 提交备注

> 项目为 AI 生成图像识别（选题三）。组员：郑德泓（23307130129）、严淅（24307140086）、高鑫（24307140025）。全部模型均从随机初始化训练（零预训练权重、零外部数据）。基于像素取证诊断发现 8×8 JPEG 块效应与中频驼峰捷径后，我们设计了无早期下采样 Stride-1 取证前端（NPR+SRM）、无损 native_jpeg / 温和 native_mild 增强、零泄漏 3 解码器 Real-Only 自编码器困难负样本、受限感受野多尺度与异构 8 家族（40 模型）集成，以及无监督 1D Otsu Logit 校准。最终模型在 8,000 张全 5 折 OOF 上达到 98.50% Balanced Acc（AUROC 0.9985），Kaggle 公开榜取得 **79.60%**（较旧版 V3 基线 74.10% 提升 +5.50 个百分点）。代码与完整训练/评估日志托管于 GitHub（https://github.com/cenLily/26CV-ai-picture-detect），40 模型最终检查点归档外链见仓库内 CHECKPOINTS.md，CVPR 2027 双栏实验报告（03-experiment-report.pdf）已随作业上传。
