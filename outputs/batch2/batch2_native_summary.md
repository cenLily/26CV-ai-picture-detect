=== BATCH 2 NATIVE_JPEG SUMMARY ===
| Batch | Exp | Best Ep | Params | Clean Acc | Clean Bal | Clean AUC | Clean TPR | Clean TNR | JPEG60 Bal | Res75+Q60 Bal | Time(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | r34_clean | 30 | 21.33M | 0.9819 | 0.9819 | 0.9978 | 0.9875 | 0.9762 | 0.6450 | 0.6131 | 1086.2 |
| B1 | r34_antishortcut | 35 | 21.33M | 0.9237 | 0.9238 | 0.9758 | 0.9175 | 0.9300 | 0.8944 | 0.8250 | 1112.4 |
| B1 | r34_npr_antishortcut | 38 | 21.33M | 0.9169 | 0.9169 | 0.9722 | 0.9500 | 0.8838 | 0.8925 | 0.8725 | 1131.4 |
| B2N | r34_natjpeg | 38 | 21.33M | 0.9756 | 0.9756 | 0.9961 | 0.9675 | 0.9838 | 0.9419 | 0.8081 | 1240.8 |
| B2N | r34_npr_natjpeg | 44 | 21.33M | 0.9794 | 0.9794 | 0.9970 | 0.9775 | 0.9812 | 0.9431 | 0.8994 | 1254.2 |
| B2N | r34_npr_natjpeg_ae | 45 | 21.33M | 0.9812 | 0.9812 | 0.9971 | 0.9838 | 0.9788 | 0.9500 | 0.9387 | 1267.0 |
| B2N | r50_npr_natjpeg_ae | 43 | 23.56M | 0.9788 | 0.9788 | 0.9972 | 0.9875 | 0.9700 | 0.9387 | 0.9313 | 1678.3 |

### Fold 0 Per-Cluster Clean Acc / Fake Recall
| Batch | Exp | C0 (F56%) | C1 (F61%) | C2 (F84%) | C3 (F81%) | C4 (F30%) | C5 (F9%) |
|---|---|---|---|---|---|---|---|
| B1 | r34_clean | 0.997 / 1.000 | 0.954 / 0.970 | 1.000 / 1.000 | 0.964 / 0.975 | 0.976 / 0.976 | 0.988 / 1.000 |
| B1 | r34_antishortcut | 0.954 / 0.962 | 0.904 / 0.893 | 0.882 / 0.986 | 0.842 / 0.822 | 0.929 / 0.842 | 0.973 / 0.857 |
| B1 | r34_npr_antishortcut | 0.939 / 0.962 | 0.897 / 0.953 | 0.901 / 0.995 | 0.906 / 0.966 | 0.877 / 0.829 | 0.958 / 0.786 |
| B2N | r34_natjpeg | 0.988 / 0.984 | 0.933 / 0.929 | 1.000 / 1.000 | 0.950 / 0.958 | 0.976 / 0.939 | 0.991 / 0.964 |
| B2N | r34_npr_natjpeg | 0.991 / 0.995 | 0.961 / 0.953 | 0.992 / 1.000 | 0.964 / 0.966 | 0.960 / 0.939 | 0.994 / 1.000 |
| B2N | r34_npr_natjpeg_ae | 0.991 / 1.000 | 0.950 / 0.959 | 0.996 / 1.000 | 0.978 / 0.983 | 0.968 / 0.951 | 0.997 / 1.000 |
| B2N | r50_npr_natjpeg_ae | 0.988 / 0.995 | 0.965 / 0.976 | 0.996 / 1.000 | 0.971 / 0.983 | 0.960 / 0.963 | 0.985 / 1.000 |
=== FROZEN TEST INFERENCE (TTA) ===
  [r34_natjpeg] model=resnet34_nostride ep=38 tta=True | fake=176/1000 (0.176) | mean=0.207 q=[0.016,0.020,0.046,0.288,0.754]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b2_r34_natjpeg_tta.csv (1000 rows) | pred_fake=176/1000 (0.176) | mean_prob=0.207 q=[0.016,0.020,0.046,0.288,0.754]
  [r34_npr_natjpeg] model=resnet34_npr ep=44 tta=True | fake=145/1000 (0.145) | mean=0.187 q=[0.018,0.023,0.043,0.237,0.672]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b2_r34_npr_natjpeg_tta.csv (1000 rows) | pred_fake=145/1000 (0.145) | mean_prob=0.187 q=[0.018,0.023,0.043,0.237,0.672]
  [r34_npr_natjpeg_ae] model=resnet34_npr ep=45 tta=True | fake=217/1000 (0.217) | mean=0.250 q=[0.021,0.026,0.076,0.450,0.805]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b2_r34_npr_natjpeg_ae_tta.csv (1000 rows) | pred_fake=217/1000 (0.217) | mean_prob=0.250 q=[0.021,0.026,0.076,0.450,0.805]
  [r50_npr_natjpeg_ae] model=resnet50_npr ep=43 tta=True | fake=237/1000 (0.237) | mean=0.263 q=[0.014,0.021,0.074,0.467,0.860]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b2_r50_npr_natjpeg_ae_tta.csv (1000 rows) | pred_fake=237/1000 (0.237) | mean_prob=0.263 q=[0.014,0.021,0.074,0.467,0.860]
  [r34_npr_natjpeg] model=resnet34_npr ep=44 tta=True | fake=145/1000 (0.145) | mean=0.187 q=[0.018,0.023,0.043,0.237,0.672]
  [r34_npr_natjpeg_ae] model=resnet34_npr ep=45 tta=True | fake=217/1000 (0.217) | mean=0.250 q=[0.021,0.026,0.076,0.450,0.805]
  [r50_npr_natjpeg_ae] model=resnet50_npr ep=43 tta=True | fake=237/1000 (0.237) | mean=0.263 q=[0.014,0.021,0.074,0.467,0.860]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b2_ens3_npr_tta.csv (1000 rows) | pred_fake=198/1000 (0.198) | mean_prob=0.233 q=[0.019,0.024,0.077,0.361,0.742]
  [r34_natjpeg] model=resnet34_nostride ep=38 tta=True | fake=176/1000 (0.176) | mean=0.207 q=[0.016,0.020,0.046,0.288,0.754]
  [r34_npr_natjpeg] model=resnet34_npr ep=44 tta=True | fake=145/1000 (0.145) | mean=0.187 q=[0.018,0.023,0.043,0.237,0.672]
  [r34_npr_natjpeg_ae] model=resnet34_npr ep=45 tta=True | fake=217/1000 (0.217) | mean=0.250 q=[0.021,0.026,0.076,0.450,0.805]
  [r50_npr_natjpeg_ae] model=resnet50_npr ep=43 tta=True | fake=237/1000 (0.237) | mean=0.263 q=[0.014,0.021,0.074,0.467,0.860]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b2_ens4_all_tta.csv (1000 rows) | pred_fake=183/1000 (0.183) | mean_prob=0.227 q=[0.019,0.024,0.081,0.363,0.709]
