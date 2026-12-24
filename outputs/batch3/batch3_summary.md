=== BATCH 3 SUMMARY ===
| Batch | Exp | Best Ep | Params | Clean Acc | Clean Bal | Clean AUC | Clean TPR | Clean TNR | JPEG60 Bal | Res75+Q60 Bal | Time(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B2N | r34_natjpeg | 38 | 21.33M | 0.9756 | 0.9756 | 0.9961 | 0.9675 | 0.9838 | 0.9419 | 0.8081 | 1240.8 |
| B2N | r34_npr_natjpeg | 44 | 21.33M | 0.9794 | 0.9794 | 0.9970 | 0.9775 | 0.9812 | 0.9431 | 0.8994 | 1254.2 |
| B2N | r34_npr_natjpeg_ae | 45 | 21.33M | 0.9812 | 0.9812 | 0.9971 | 0.9838 | 0.9788 | 0.9500 | 0.9387 | 1267.0 |
| B2N | r50_npr_natjpeg_ae | 43 | 23.56M | 0.9788 | 0.9788 | 0.9972 | 0.9875 | 0.9700 | 0.9387 | 0.9313 | 1678.3 |
| B3 | r50_l2_npr_ae3 | 45 | 1.53M | 0.9775 | 0.9775 | 0.9972 | 0.9750 | 0.9800 | 0.9431 | 0.9100 | 1396.0 |
| B3 | r50_l2_npr_srm_ae3 | 44 | 1.53M | 0.9775 | 0.9775 | 0.9981 | 0.9750 | 0.9800 | 0.9350 | 0.9225 | 1438.4 |
| B3 | r50_l3_npr_ae3 | 42 | 8.66M | 0.9812 | 0.9812 | 0.9969 | 0.9850 | 0.9775 | 0.9394 | 0.9200 | 1608.1 |
| B3 | r50_full_npr_ae3 | 42 | 23.56M | 0.9769 | 0.9769 | 0.9963 | 0.9812 | 0.9725 | 0.9300 | 0.9094 | 1674.7 |

### Fold 0 Per-Cluster Clean Acc / Fake Recall
| Batch | Exp | C0 (F56%) | C1 (F61%) | C2 (F84%) | C3 (F81%) | C4 (F30%) | C5 (F9%) |
|---|---|---|---|---|---|---|---|
| B2N | r34_natjpeg | 0.988 / 0.984 | 0.933 / 0.929 | 1.000 / 1.000 | 0.950 / 0.958 | 0.976 / 0.939 | 0.991 / 0.964 |
| B2N | r34_npr_natjpeg | 0.991 / 0.995 | 0.961 / 0.953 | 0.992 / 1.000 | 0.964 / 0.966 | 0.960 / 0.939 | 0.994 / 1.000 |
| B2N | r34_npr_natjpeg_ae | 0.991 / 1.000 | 0.950 / 0.959 | 0.996 / 1.000 | 0.978 / 0.983 | 0.968 / 0.951 | 0.997 / 1.000 |
| B2N | r50_npr_natjpeg_ae | 0.988 / 0.995 | 0.965 / 0.976 | 0.996 / 1.000 | 0.971 / 0.983 | 0.960 / 0.963 | 0.985 / 1.000 |
| B3 | r50_l2_npr_ae3 | 0.988 / 0.989 | 0.950 / 0.941 | 0.996 / 1.000 | 0.986 / 1.000 | 0.956 / 0.939 | 0.988 / 0.893 |
| B3 | r50_l2_npr_srm_ae3 | 0.988 / 0.995 | 0.957 / 0.947 | 0.996 / 1.000 | 0.986 / 1.000 | 0.952 / 0.915 | 0.985 / 0.893 |
| B3 | r50_l3_npr_ae3 | 0.994 / 0.995 | 0.957 / 0.959 | 0.996 / 1.000 | 0.986 / 1.000 | 0.960 / 0.951 | 0.991 / 1.000 |
| B3 | r50_full_npr_ae3 | 0.988 / 1.000 | 0.961 / 0.965 | 0.992 / 1.000 | 0.964 / 0.975 | 0.964 / 0.951 | 0.982 / 0.929 |
=== FROZEN TEST INFERENCE (TTA) ===
  [r50_l2_npr_ae3] model=resnet50_l2_npr ep=45 tta=True | fake=200/1000 (0.200) | mean=0.233 q=[0.014,0.027,0.076,0.331,0.813]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b3_r50_l2_npr_ae3.csv (1000 rows) | pred_fake=200/1000 (0.200) | mean_prob=0.233 q=[0.014,0.027,0.076,0.331,0.813]
  [r50_l2_npr_srm_ae3] model=resnet50_l2_npr_srm ep=44 tta=True | fake=156/1000 (0.156) | mean=0.187 q=[0.010,0.019,0.045,0.199,0.741]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b3_r50_l2_srm_ae3.csv (1000 rows) | pred_fake=156/1000 (0.156) | mean_prob=0.187 q=[0.010,0.019,0.045,0.199,0.741]
  [r50_l3_npr_ae3] model=resnet50_l3_npr ep=42 tta=True | fake=226/1000 (0.226) | mean=0.253 q=[0.015,0.021,0.074,0.433,0.854]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b3_r50_l3_npr_ae3.csv (1000 rows) | pred_fake=226/1000 (0.226) | mean_prob=0.253 q=[0.015,0.021,0.074,0.433,0.854]
  [r50_full_npr_ae3] model=resnet50_npr ep=42 tta=True | fake=224/1000 (0.224) | mean=0.248 q=[0.020,0.030,0.064,0.405,0.840]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b3_r50_full_npr_ae3.csv (1000 rows) | pred_fake=224/1000 (0.224) | mean_prob=0.248 q=[0.020,0.030,0.064,0.405,0.840]
  [r50_l2_npr_ae3] model=resnet50_l2_npr ep=45 tta=True | fake=200/1000 (0.200) | mean=0.233 q=[0.014,0.027,0.076,0.331,0.813]
  [r50_l2_npr_srm_ae3] model=resnet50_l2_npr_srm ep=44 tta=True | fake=156/1000 (0.156) | mean=0.187 q=[0.010,0.019,0.045,0.199,0.741]
  [r50_l3_npr_ae3] model=resnet50_l3_npr ep=42 tta=True | fake=226/1000 (0.226) | mean=0.253 q=[0.015,0.021,0.074,0.433,0.854]
  [r50_full_npr_ae3] model=resnet50_npr ep=42 tta=True | fake=224/1000 (0.224) | mean=0.248 q=[0.020,0.030,0.064,0.405,0.840]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b3_ens4_multiscale_tta.csv (1000 rows) | pred_fake=193/1000 (0.193) | mean_prob=0.231 q=[0.018,0.025,0.074,0.355,0.772]
  [r50_l2_npr_srm_ae3] model=resnet50_l2_npr_srm ep=44 tta=True | fake=156/1000 (0.156) | mean=0.187 q=[0.010,0.019,0.045,0.199,0.741]
  [r50_full_npr_ae3] model=resnet50_npr ep=42 tta=True | fake=224/1000 (0.224) | mean=0.248 q=[0.020,0.030,0.064,0.405,0.840]
  [r50_npr_natjpeg_ae] model=resnet50_npr ep=43 tta=True | fake=237/1000 (0.237) | mean=0.263 q=[0.014,0.021,0.074,0.467,0.860]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b3_ens_l2_l4_tta.csv (1000 rows) | pred_fake=201/1000 (0.201) | mean_prob=0.233 q=[0.018,0.025,0.063,0.364,0.785]
