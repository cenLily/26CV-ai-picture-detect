# Batch 5 Summary: Full 5-Fold Cross-Validation (4 Winning Spatial Architectures = 20 Models)

All folds trained from scratch (`weights=None`) with `native_jpeg`, EMA `0.995`, 45 epochs, and **leakage-free** 3-AE hard-negative pools (each fold strictly excludes AE reconstructions of its own validation Real images).

## 1. 5-Fold Mean ± Std (Validation Metrics)

| Family | Clean Acc | Clean Bal | Clean AUROC | JPEG Q60 Bal | Res75+Q60 Bal |
| --- | :---: | :---: | :---: | :---: | :---: |
| Patch16-R18 (NPR+SRM) | 0.9808 ± 0.0025 | 0.9808 ± 0.0025 | 0.9974 ± 0.0009 | 0.9316 ± 0.0084 | 0.9185 ± 0.0086 |
| ResNet50-L2 (NPR+SRM) | 0.9775 ± 0.0019 | 0.9775 ± 0.0019 | 0.9978 ± 0.0004 | 0.9303 ± 0.0071 | 0.9113 ± 0.0096 |
| ResNet50-L3 (NPR+SRM) | 0.9824 ± 0.0036 | 0.9824 ± 0.0036 | 0.9978 ± 0.0011 | 0.9349 ± 0.0071 | 0.9073 ± 0.0121 |
| DenseNet121 (NPR+SRM) | 0.9816 ± 0.0044 | 0.9816 ± 0.0044 | 0.9977 ± 0.0010 | 0.9381 ± 0.0059 | 0.9085 ± 0.0064 |

## 3. 8,000-Image Out-Of-Fold (OOF) Metrics & 4-Family Ensemble

| Model / Ensemble | Condition | N | Acc | Bal Acc | AUROC | Fake Recall | Real Spec |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Patch16-R18 (NPR+SRM) | clean | 8000 | 0.9808 | 0.9808 | 0.9972 | 0.9755 | 0.9860 |
| Patch16-R18 (NPR+SRM) | jpeg60 | 8000 | 0.9316 | 0.9316 | 0.9799 | 0.9230 | 0.9403 |
| Patch16-R18 (NPR+SRM) | resize75_q60 | 8000 | 0.9185 | 0.9185 | 0.9745 | 0.9193 | 0.9177 |
| ResNet50-L2 (NPR+SRM) | clean | 8000 | 0.9775 | 0.9775 | 0.9978 | 0.9685 | 0.9865 |
| ResNet50-L2 (NPR+SRM) | jpeg60 | 8000 | 0.9303 | 0.9303 | 0.9807 | 0.9177 | 0.9427 |
| ResNet50-L2 (NPR+SRM) | resize75_q60 | 8000 | 0.9114 | 0.9114 | 0.9710 | 0.9155 | 0.9073 |
| ResNet50-L3 (NPR+SRM) | clean | 8000 | 0.9824 | 0.9824 | 0.9978 | 0.9780 | 0.9868 |
| ResNet50-L3 (NPR+SRM) | jpeg60 | 8000 | 0.9349 | 0.9349 | 0.9809 | 0.9297 | 0.9400 |
| ResNet50-L3 (NPR+SRM) | resize75_q60 | 8000 | 0.9073 | 0.9073 | 0.9711 | 0.9387 | 0.8758 |
| DenseNet121 (NPR+SRM) | clean | 8000 | 0.9816 | 0.9816 | 0.9974 | 0.9780 | 0.9852 |
| DenseNet121 (NPR+SRM) | jpeg60 | 8000 | 0.9381 | 0.9381 | 0.9812 | 0.9375 | 0.9387 |
| DenseNet121 (NPR+SRM) | resize75_q60 | 8000 | 0.9085 | 0.9085 | 0.9709 | 0.9337 | 0.8832 |
| **4-Family OOF Logit-Mean** | clean | 8000 | **0.9824** | **0.9824** | **0.9982** | 0.9770 | 0.9878 |
| **4-Family OOF Logit-Mean** | jpeg60 | 8000 | **0.9381** | **0.9381** | **0.9847** | 0.9295 | 0.9467 |
| **4-Family OOF Logit-Mean** | resize75_q60 | 8000 | **0.9245** | **0.9245** | **0.9802** | 0.9387 | 0.9103 |

## 2. Per-Fold Breakdown

| Family | Fold | Best Ep | Clean Acc | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal | Sec |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Patch16-R18 (NPR+SRM) | F0 | 44 | 0.9819 | 0.9819 | 0.9981 | 0.9406 | 0.9269 | 678 |
| Patch16-R18 (NPR+SRM) | F1 | 32 | 0.9806 | 0.9806 | 0.9967 | 0.9356 | 0.9244 | 687 |
| Patch16-R18 (NPR+SRM) | F2 | 38 | 0.9769 | 0.9769 | 0.9962 | 0.9194 | 0.9163 | 683 |
| Patch16-R18 (NPR+SRM) | F3 | 43 | 0.9806 | 0.9806 | 0.9983 | 0.9356 | 0.9200 | 694 |
| Patch16-R18 (NPR+SRM) | F4 | 36 | 0.9838 | 0.9838 | 0.9979 | 0.9269 | 0.9050 | 696 |
| ResNet50-L2 (NPR+SRM) | F0 | 44 | 0.9775 | 0.9775 | 0.9981 | 0.9350 | 0.9225 | 1438 |
| ResNet50-L2 (NPR+SRM) | F1 | 45 | 0.9806 | 0.9806 | 0.9980 | 0.9344 | 0.9206 | 1446 |
| ResNet50-L2 (NPR+SRM) | F2 | 44 | 0.9769 | 0.9769 | 0.9973 | 0.9200 | 0.9012 | 1443 |
| ResNet50-L2 (NPR+SRM) | F3 | 43 | 0.9756 | 0.9756 | 0.9982 | 0.9363 | 0.9062 | 1458 |
| ResNet50-L2 (NPR+SRM) | F4 | 45 | 0.9769 | 0.9769 | 0.9976 | 0.9256 | 0.9062 | 1448 |
| ResNet50-L3 (NPR+SRM) | F0 | 39 | 0.9812 | 0.9812 | 0.9980 | 0.9419 | 0.9169 | 1652 |
| ResNet50-L3 (NPR+SRM) | F1 | 43 | 0.9831 | 0.9831 | 0.9980 | 0.9363 | 0.9100 | 1639 |
| ResNet50-L3 (NPR+SRM) | F2 | 40 | 0.9775 | 0.9775 | 0.9958 | 0.9269 | 0.8862 | 1634 |
| ResNet50-L3 (NPR+SRM) | F3 | 45 | 0.9875 | 0.9875 | 0.9987 | 0.9413 | 0.9119 | 1653 |
| ResNet50-L3 (NPR+SRM) | F4 | 43 | 0.9825 | 0.9825 | 0.9984 | 0.9281 | 0.9113 | 1640 |
| DenseNet121 (NPR+SRM) | F0 | 45 | 0.9831 | 0.9831 | 0.9985 | 0.9425 | 0.9025 | 2138 |
| DenseNet121 (NPR+SRM) | F1 | 44 | 0.9844 | 0.9844 | 0.9976 | 0.9387 | 0.9100 | 2127 |
| DenseNet121 (NPR+SRM) | F2 | 41 | 0.9738 | 0.9738 | 0.9960 | 0.9331 | 0.9013 | 2121 |
| DenseNet121 (NPR+SRM) | F3 | 41 | 0.9831 | 0.9831 | 0.9985 | 0.9450 | 0.9156 | 2162 |
| DenseNet121 (NPR+SRM) | F4 | 43 | 0.9838 | 0.9838 | 0.9981 | 0.9312 | 0.9131 | 2122 |
