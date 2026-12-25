# 单模型蒸馏复现实验

本实验保留原仓库训练和默认推理流程，所有新增脚本与日志位于 experiments/distill7。服务器上的工程根目录为 /datadrive1/v-xyan/CV-final，已验证环境见 [USAGE.md](USAGE.md)。已有结果所在的目录不宜重复写入。只验证推理时直接用 release/kd7_full.tar。

## 在原工程中新建实验目录

以下命令在原服务器项目根目录执行。需要原训练图片、splits.csv、3 个 AE 重建池、B6 各家族 40 份 val_preds.csv、8 份 fold0 权重和配置、测试数据。只下载原始权重归档无法重建完整的折外标签。复现前确认所选卡空闲。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2
run=$(mktemp -d "$ROOT/experiments/kd7_repro_XXXXXX")
cp experiments/distill7/{targets,views,fit,predict,evaluate_pair,export}.py "$run/"
if [ -f src/calibration_utils.py ]; then
    cp src/calibration_utils.py "$run/"
else
    cp experiments/distill7/calibration_utils.py "$run/"
fi
cp experiments/distill7/USAGE.md "$run/"
cd "$run"
python -B targets.py
python -Bu fit.py full
python -Bu fit.py full_control
python -Bu views.py
python -Bu fit.py fold0
python -Bu fit.py control
python -B evaluate_pair.py
for mode in full full_control fold0 control; do
    python -Bu export.py "$mode" --dest "$run/packages"
done
```

本地 Git 仓库的校准模块在 src/calibration_utils.py，实际服务器已在 experiments/distill7 中放置同一份文件。训练种子为 42，未强制所有 CUDA 算子确定性。独立包的复跑校验针对已保存的权重。

## 训练设置与对照

- 学生从项目自身 B6 fold0 的 densenet121_npr_srm_mild_ae3 第 43 轮权重开始。教师和学生都源自项目内随机初始化训练，没有下载外部权重。继承 15 通道取证前端，模型结构不变。
- 各组均固定取第 3 轮 EMA，batch 64，AdamW，weight decay 0.02，梯度范数上限 1，逐轮学习率 0.00003、0.00002、0.00001。EMA 系数 0.995，BN 缓冲区直接复制。没有用测试集选轮次。
- 硬标签取 0.025 和 0.975。蒸馏损失为 0.3 倍硬标签 BCE 加 0.7 倍温度缩放的软标签 BCE。温度为 2，教师和学生 logit 均除以 2，软标签损失乘 4。对照组只用硬标签损失。日志的 loss 数组依次记录总损失和硬标签损失，跨组不宜直接比较总损失。
- 教师保留 B6 权重。两种 DenseNet 各占 10%，Patch16 占 20%，L2、L3、L4 平分 20%，SE-ResNeXt50 和纯 RGB ResNet50 各占 20%。初始学生本身是其中的一个成员。
- fold0 和 control 共用 6,400 张训练图，逐图逐轮固定增强种子。沿用 native_mild 与假样本 35% 概率替换为 AE 图像。8 个 fold0 教师在相同增强视图上生成软目标。蒸馏加载时校验样本 ID 和抽样像素，避免将被替换的 AE 图配到原图分数。只评估剩余 1,600 张，验证集曾用于原模型选轮，不是全新盲测集。
- full 使用全部 8,000 张。每张图取其所在验证折的 8 个教师，反变换缓存概率并在 logit 空间融合。各折合计用到 40 个模型。通过 3 轮循环，每张图对应的原图、JPEG Q60、缩放再 JPEG Q60 各训练一次。这组没有使用 AE 替换或随机增强，防止输入与已有教师分数错配。学生初始权重本身已经训练过其中的 6,400 张图，因此只有教师目标是折外的。full 没有独立验证集，无法单独归因蒸馏增益。
- full_control 复用 full 的初始化、样本和处理顺序、学习率、优化器、EMA 与推理校准。蒸馏权重从 0.7 设为 0，完全使用原平滑标签 BCE，不读取教师分数。单独运行此模式无需生成 oof.csv。全量配对比较用同一榜单的 full 得分减 full_control 得分，不能用 fold0 的验证数据评估已经见过这批图的全量权重。
- 验证使用单视图和 0.5 概率阈值。提交使用原图、水平翻转和项目原有的阈值实现。测试图片和历史提交标签没有用于梯度更新。
