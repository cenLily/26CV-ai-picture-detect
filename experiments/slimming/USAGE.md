# 15.54M 三模型推理包

该包只用于课程的 1,000 张无标签测试图。三个分类器均为项目从零训练的 fold0 最佳检查点，直接使用 FP32 原权重。模型参数合计 15,535,844，三个文件共 63,334,122 字节。无需 AE、额外训练或外部权重。

| 模型 | 训练增强 | 参数量 | 最佳轮次 |
|---|---|---:|---:|
| DenseNet121 NPR+SRM | native_mild | 7,005,281 | 43 |
| ResNet50-L2 NPR+SRM | native_jpeg | 1,528,738 | 44 |
| DenseNet121 RGB | native_mild | 7,001,825 | 44 |

## 在原服务器上运行

```bash
cd /datadrive1/v-xyan/CV-final
source env.sh
cd release/slim15_f0
sha256sum -c SHA256SUMS.txt
python -B run_slim.py --data "$ROOT/data/raw" --out new_predictions.csv
cmp new_predictions.csv slim15_f0.csv
```

解压独立包后也可以在 slim15_f0 目录中运行最后三行，手动把 --data 指向同时含 test.zip 与 sample_submission.csv 的目录。请为 --out 指定新文件。数据不在包内。实际验证环境为 NVIDIA A100 80GB PCIe、Python 3.11.18、torch 2.6.0+cu124、torchvision 0.21.0+cu124、timm 1.0.32、numpy 2.4.6、pandas 3.1.2、opencv-python-headless 5.1.0.95。

## 推理与校验

保留 512×512 输入、原图与水平翻转、BF16 自动混合精度、每批 64 张。先平均两视图 logit，再等权平均三个模型的 logit，最后调用项目原有的 otsu_threshold。它从第 100 个切分点开始累加，漏了最小的 99 个值，和标准 Otsu 有差异。此处为可复现性保留原实现，阈值随整批数据变化，不应用于单图。

复跑得到阈值约 −2.0841513，预测 332 张 Fake。与原 40 模型有 968 条预测一致。该比例不代表正确率。该提交的 Kaggle 公开榜得分为 0.78800。

预期 CSV 的 SHA-256 为 `dddc65498e084c28ac3befe5c1580d662fadb575ef5d9625e5f2c250621a98b1`。
