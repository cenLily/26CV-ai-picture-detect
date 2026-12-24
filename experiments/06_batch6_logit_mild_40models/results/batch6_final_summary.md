# Batch 6 Final Summary: 8 Full 5-Fold Families (40 Models) — Grand Heterogeneous Ensemble

All 40 models trained 100% from scratch (`weights=None`) with EMA `0.995`, 45 epochs, and **strictly leakage-free** 3-AE hard-negative pools (each fold excludes AE reconstructions of its own validation Real images).

## 1. 5-Fold Mean ± Std (All 8 Spatial Families)

| Family | Aug | Clean Bal | Clean AUROC | JPEG Q60 Bal | Res75+Q60 Bal |
| --- | :---: | :---: | :---: | :---: | :---: |
| Patch16-R18 (native_jpeg) | native_jpeg | 0.9808 ± 0.0025 | 0.9974 ± 0.0009 | 0.9316 ± 0.0084 | 0.9185 ± 0.0086 |
| ResNet50-L2 (native_jpeg) | native_jpeg | 0.9775 ± 0.0019 | 0.9978 ± 0.0004 | 0.9303 ± 0.0071 | 0.9113 ± 0.0096 |
| ResNet50-L3 (native_jpeg) | native_jpeg | 0.9824 ± 0.0036 | 0.9978 ± 0.0011 | 0.9349 ± 0.0071 | 0.9073 ± 0.0121 |
| ResNet50-Full (native_jpeg) | native_jpeg | 0.9749 ± 0.0048 | 0.9950 ± 0.0015 | 0.9265 ± 0.0093 | 0.9099 ± 0.0062 |
| DenseNet121 (native_jpeg) | native_jpeg | 0.9816 ± 0.0044 | 0.9977 ± 0.0010 | 0.9381 ± 0.0059 | 0.9085 ± 0.0064 |
| ResNet50-RGB (native_mild) | native_mild | 0.9710 ± 0.0027 | 0.9943 ± 0.0021 | 0.9244 ± 0.0071 | 0.9069 ± 0.0084 |
| SEResNeXt50 (native_mild) | native_mild | 0.9841 ± 0.0023 | 0.9973 ± 0.0014 | 0.9355 ± 0.0062 | 0.9185 ± 0.0084 |
| DenseNet121 (native_mild) | native_mild | 0.9835 ± 0.0043 | 0.9978 ± 0.0013 | 0.9315 ± 0.0066 | 0.9154 ± 0.0104 |

## 2. 8,000-Image Out-Of-Fold (OOF) Metrics & Grand Heterogeneous Ensembles

| Model / Ensemble | Condition | N | Acc | Bal | AUROC | Fake Recall | Real Spec |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet50-RGB (mild, 5F OOF) | clean | 8000 | 0.9710 | 0.9710 | 0.9943 | 0.9725 | 0.9695 |
| ResNet50-RGB (mild, 5F OOF) | jpeg60 | 8000 | 0.9244 | 0.9244 | 0.9765 | 0.9213 | 0.9275 |
| ResNet50-RGB (mild, 5F OOF) | resize75_q60 | 8000 | 0.9069 | 0.9069 | 0.9678 | 0.8860 | 0.9277 |
| SEResNeXt50 (mild, 5F OOF) | clean | 8000 | 0.9841 | 0.9841 | 0.9972 | 0.9858 | 0.9825 |
| SEResNeXt50 (mild, 5F OOF) | jpeg60 | 8000 | 0.9355 | 0.9355 | 0.9831 | 0.9317 | 0.9393 |
| SEResNeXt50 (mild, 5F OOF) | resize75_q60 | 8000 | 0.9185 | 0.9185 | 0.9761 | 0.9305 | 0.9065 |
| DenseNet121 (mild, 5F OOF) | clean | 8000 | 0.9835 | 0.9835 | 0.9978 | 0.9815 | 0.9855 |
| DenseNet121 (mild, 5F OOF) | jpeg60 | 8000 | 0.9315 | 0.9315 | 0.9814 | 0.9237 | 0.9393 |
| DenseNet121 (mild, 5F OOF) | resize75_q60 | 8000 | 0.9154 | 0.9154 | 0.9749 | 0.9195 | 0.9113 |
| **15-Model Mild-Only OOF** | clean | 8000 | **0.9846** | **0.9846** | **0.9982** | 0.9842 | 0.9850 |
| **15-Model Mild-Only OOF** | jpeg60 | 8000 | **0.9427** | **0.9427** | **0.9866** | 0.9353 | 0.9503 |
| **15-Model Mild-Only OOF** | resize75_q60 | 8000 | **0.9340** | **0.9340** | **0.9828** | 0.9317 | 0.9363 |
| **35-Model NPR+SRM+Mild OOF** | clean | 8000 | **0.9856** | **0.9856** | **0.9986** | 0.9835 | 0.9878 |
| **35-Model NPR+SRM+Mild OOF** | jpeg60 | 8000 | **0.9426** | **0.9426** | **0.9874** | 0.9345 | 0.9507 |
| **35-Model NPR+SRM+Mild OOF** | resize75_q60 | 8000 | **0.9329** | **0.9329** | **0.9838** | 0.9390 | 0.9267 |
| **40-Model Grand Heterogeneous OOF** | clean | 8000 | **0.9850** | **0.9850** | **0.9985** | 0.9830 | 0.9870 |
| **40-Model Grand Heterogeneous OOF** | jpeg60 | 8000 | **0.9436** | **0.9436** | **0.9875** | 0.9350 | 0.9523 |
| **40-Model Grand Heterogeneous OOF** | resize75_q60 | 8000 | **0.9364** | **0.9364** | **0.9843** | 0.9370 | 0.9357 |

## 3. 8-Family (5-Fold Each) Pairwise Test-Logit Correlation (`ltta2`)

| | pt16 | l2 | l3 | l4 | dn | rgb | serx | mdn |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **pt16** | 1.000 | 0.977 | 0.967 | 0.921 | 0.926 | 0.872 | 0.898 | 0.898 |
| **l2** | 0.977 | 1.000 | 0.966 | 0.921 | 0.928 | 0.873 | 0.897 | 0.905 |
| **l3** | 0.967 | 0.966 | 1.000 | 0.944 | 0.963 | 0.887 | 0.932 | 0.940 |
| **l4** | 0.921 | 0.921 | 0.944 | 1.000 | 0.937 | 0.944 | 0.912 | 0.923 |
| **dn** | 0.926 | 0.928 | 0.963 | 0.937 | 1.000 | 0.873 | 0.932 | 0.966 |
| **rgb** | 0.872 | 0.873 | 0.887 | 0.944 | 0.873 | 1.000 | 0.890 | 0.889 |
| **serx** | 0.898 | 0.897 | 0.932 | 0.912 | 0.932 | 0.890 | 1.000 | 0.961 |
| **mdn** | 0.898 | 0.905 | 0.940 | 0.923 | 0.966 | 0.889 | 0.961 | 1.000 |

## 4. Wave 6C Per-Fold Breakdown (New `native_mild` 5-Fold Families)

| Family | Fold | Best Ep | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal | Sec |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet50-RGB (native_mild) | F0 | 42 | 0.9700 | 0.9958 | 0.9300 | 0.9094 | 1654 |
| ResNet50-RGB (native_mild) | F1 | 42 | 0.9706 | 0.9932 | 0.9294 | 0.9075 | 1662 |
| ResNet50-RGB (native_mild) | F2 | 43 | 0.9719 | 0.9922 | 0.9238 | 0.9106 | 1662 |
| ResNet50-RGB (native_mild) | F3 | 44 | 0.9750 | 0.9972 | 0.9263 | 0.9144 | 1686 |
| ResNet50-RGB (native_mild) | F4 | 45 | 0.9675 | 0.9930 | 0.9125 | 0.8925 | 1659 |
| SEResNeXt50 (native_mild) | F0 | 39 | 0.9844 | 0.9967 | 0.9400 | 0.9200 | 2197 |
| SEResNeXt50 (native_mild) | F1 | 42 | 0.9844 | 0.9984 | 0.9394 | 0.9287 | 2161 |
| SEResNeXt50 (native_mild) | F2 | 45 | 0.9812 | 0.9959 | 0.9300 | 0.9119 | 2152 |
| SEResNeXt50 (native_mild) | F3 | 37 | 0.9831 | 0.9964 | 0.9406 | 0.9237 | 2194 |
| SEResNeXt50 (native_mild) | F4 | 38 | 0.9875 | 0.9993 | 0.9275 | 0.9081 | 2162 |
| DenseNet121 (native_mild) | F0 | 43 | 0.9831 | 0.9981 | 0.9325 | 0.9313 | 2141 |
| DenseNet121 (native_mild) | F1 | 44 | 0.9850 | 0.9981 | 0.9394 | 0.9187 | 2134 |
| DenseNet121 (native_mild) | F2 | 44 | 0.9763 | 0.9955 | 0.9287 | 0.9144 | 2131 |
| DenseNet121 (native_mild) | F3 | 45 | 0.9869 | 0.9985 | 0.9350 | 0.9050 | 2167 |
| DenseNet121 (native_mild) | F4 | 40 | 0.9863 | 0.9988 | 0.9219 | 0.9075 | 2143 |
