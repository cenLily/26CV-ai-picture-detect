# AI 生成图检测的轻量化实验

根据组员提供的 Kaggle 提交截图，[15.54M 三模型版](slim15_f0.csv) 公开榜为 **0.78800**，[57.65M 四模型版](slim58_f0.csv) 为 **0.79000**。三模型版保留一条纯 RGB 分支和两条高频特征分支，权重从 2,175,082,134 字节降到 63,334,122 字节，参数减少 97.13%。后续实验见 [7M 单模型蒸馏](../distill7/README.md)。

## 已有证据

项目报告的 5 个等权大组实际包含 8 个家族，每个家族 5 折。模型数和参数量需要分开统计。单个分类器最多 25.56M，完整的两个 ResNet50 和 SE-ResNeXt50 合计占全套参数约 67%。3 个 AE 只参与构造训练样本，不计入推理。原始权重、训练、校准和默认提交文件均未修改。

| 历史方案 | 分类器数 | 总参数 | 项目记录的 Kaggle Public |
|---|---:|---:|---:|
| B6 Grand | 40 | 540.69M | 79.60% |
| B6 Mild | 15 | 280.63M | 79.30% |
| B4 Spatial，含 3 个不同深度的 ResNet50 | 5 | 52.01M | 77.90% |

历史成绩取自[项目记录](../../README.md)。重跑 B6 Grand 和 Mild 的 1,000 张测试图，预测均与相应历史 CSV 全部一致。B4 使用当时的概率文件和融合方式，只引用历史结果。

## 候选对比

| 方案 | 单套参数 | 原图 | JPEG Q60 | 缩放再 Q60 | fold0 与原提交一致 | 每千图前向耗时 |
|---|---:|---:|---:|---:|---:|---:|
| B6 Grand 参照 | 540.69M | 98.50% | 94.36% | 93.64% | 原提交 | 107.24 s |
| [4 模型](slim58_f0.csv) · dn + l2 + serx + rgb | 57.65M | 98.40% | 94.36% | 93.54% | 986/1000 | 11.47 s |
| [3 模型](slim15_f0.csv) · mdn + l2 + dn_rgb | 15.54M | 98.46% | 94.10% | 93.18% | 968/1000 | 8.66 s |
| [单模型](single7_f0.csv) · mdn | 7.01M | 98.35% | 93.15% | 91.54% | 952/1000 | 3.56 s |

- 三项带标签指标均按项目 [OOF 脚本](../../src/batch6/summarize_batch6_final.py)的口径，用 val_preds.csv 的单视图概率还原 logit，融合后以 0 为阈值。各折 800 真、800 假，按图像 ID 对齐，合计 8,000 张。每张图只使用其验证折的权重，Grand 每张用 8 个模型。OOF 衡量组合在不同折的表现，无法直接测出同一家族从 5 折减到 1 折的代价。
- 3 模型相对 Grand 在三项上分别净少判对 3、21、37 张。单独取打包的 fold0，在其 1,600 张验证集上分别为 98.25%、94.00%、94.19%，同折 Grand 为 98.56%、94.94%、94.63%。
- 新组合都固定用同一折、等权平均 logit。逐折分别在 1,000 张无标签图上跑原版 ltta2 和项目阈值，与完整 40 模型历史提交比较。三模型的 5 套权重一致率为 94.8%～96.8%，四模型为 97.5%～98.6%。交付统一取 fold0。筛选参考了验证指标和无标签一致率，存在选择偏差，不能据此推断新榜分。
- A100 80GB PCIe，512×512，batch 64，BF16，原图与水平翻转。每份权重预热一批后计时一次，输入已缓存在 GPU。Grand 用 40 份耗时之和，新方案用各折耗时之和再取五折均值。约 12.4 倍的三模型加速只覆盖前向与取回分数，不含读图、载入权重及校准。
- [原版阈值函数](../../src/calibration_utils.py)从 k=100 起累计，未纳入前 99 个分值。L2 和 Patch16 单独使用时，每折均预测 900 张 Fake。为保持与历史提交的可比性，本次保留原实现，未用标准 Otsu 替换。

## 复现和交付

项目服务器上的独立包为 `/datadrive1/v-xyan/CV-final/release/slim15_f0.tar`，共 63,416,320 字节，SHA-256 为 `083d427e03e521581549a5943bfa85b9826b2b3a12614edf4b6113b282bbf1ee`。见[推理说明](USAGE.md)。解包内容含 3 份权重、代码、校验清单和预期 CSV。已独立从 test.zip 复跑并逐字节核对。服务器原代码以平铺目录存放，缺少本地最终校准模块。包内使用本地对应模块。两端模型、训练、推理源码的 SHA-256 一致。

[权重清单](checkpoints.csv)列出 55 份权重的路径、参数、字节数与实测秒数。[组合明细](comparison.csv)包含 11 个家族中任选 1～5 个的 1,023 种组合及 grand 单折参照。grand 行的参数与耗时对应 8 个模型，完整推理需乘 5。字段后缀 f0 表示只取第 0 折，agree 表示与原提交一致的比例。家族缩写可按清单路径查找。

如需复跑筛选，在本地仓库根目录用 PowerShell 执行以下命令。它会读取远端已有验证结果，并在一张 GPU 上重跑测试图。先将环境变量 `CV_SERVER` 设为本机已配置的 SSH 主机名，再选择空闲卡，生成的中间结果仅写入本机临时目录。

```powershell
$work = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $work | Out-Null
$remote = 'cd /datadrive1/v-xyan/CV-final && source env.sh && OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=3 python -B -'
foreach ($pair in @{'test'=''; 'val'='--validation'; 'extra'='--extra'; 'extra_val'='--extra --validation'}.GetEnumerator()) {
    Get-Content -Raw experiments/slimming/collect.py | ssh $env:CV_SERVER "$remote $($pair.Value)" | Set-Content -Encoding utf8 "$work/$($pair.Key).jsonl"
    if ($LASTEXITCODE -ne 0) { throw '远端采集失败' }
}
python -B experiments/slimming/compare.py "$work/test.jsonl" "$work/val.jsonl" "$work/extra.jsonl" "$work/extra_val.jsonl" "$work/results"
```
