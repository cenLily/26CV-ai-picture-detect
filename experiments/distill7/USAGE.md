# 7M 单模型推理包

仅加载 student.pt 的一份 DenseNet121 NPR+SRM 权重。无需教师、AE 或训练集，模型共 7,005,281 个参数。config.json 记录了训练来源。full 和 full_control 分别为 8,000 张全量蒸馏与无蒸馏续训，fold0 和 control 分别为 6,400 张同折蒸馏与无蒸馏续训。

在本目录、原项目 Python 环境中运行。将 DATA 指向含 test.zip 和 sample_submission.csv 的目录，并为 --out 选择一个不存在的文件。

```bash
sha256sum -c SHA256SUMS.txt
DATA=/datadrive1/v-xyan/CV-final/data/raw
python -B predict.py --data "$DATA" --out replay.csv
cmp replay.csv kd7_*.csv
```

实测环境为 Python 3.11.18、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、timm 1.0.32、NumPy 2.4.6、pandas 3.1.2、opencv-python-headless 5.1.0.95、A100 80GB。BF16、512×512、batch 64，原图和水平翻转先平均 logit。保留原项目批量阈值函数的行为，包括其累计和遗漏前 99 个值的问题。仅适用于课程的整批 1,000 张图，不能直接作为单图阈值。包内 CSV 是预期输出。
