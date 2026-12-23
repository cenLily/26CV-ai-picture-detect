=== BATCH 4 SUMMARY ===
| Batch | Exp | Best Ep | Params | Clean Acc | Clean Bal | Clean AUC | Clean TPR | Clean TNR | JPEG60 Bal | Res75+Q60 Bal | Time(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B3 | r50_l2_npr_ae3 | 45 | 1.53M | 0.9775 | 0.9775 | 0.9972 | 0.9750 | 0.9800 | 0.9431 | 0.9100 | 1396.0 |
| B3 | r50_l2_npr_srm_ae3 | 44 | 1.53M | 0.9775 | 0.9775 | 0.9981 | 0.9750 | 0.9800 | 0.9350 | 0.9225 | 1438.4 |
| B3 | r50_l3_npr_ae3 | 42 | 8.66M | 0.9812 | 0.9812 | 0.9969 | 0.9850 | 0.9775 | 0.9394 | 0.9200 | 1608.1 |
| B3 | r50_full_npr_ae3 | 42 | 23.56M | 0.9769 | 0.9769 | 0.9963 | 0.9812 | 0.9725 | 0.9300 | 0.9094 | 1674.7 |
| B4 | densenet121_npr_srm_ae3 | 45 | 7.01M | 0.9831 | 0.9831 | 0.9985 | 0.9875 | 0.9788 | 0.9425 | 0.9025 | 2138.5 |
| B4 | freq_ycbcr_ae3 | 33 | 1.99M | 0.9575 | 0.9575 | 0.9938 | 0.9788 | 0.9363 | 0.8850 | 0.8037 | 602.3 |
| B4 | patch16_r18_npr_srm_ae3 | 44 | 11.26M | 0.9819 | 0.9819 | 0.9981 | 0.9800 | 0.9838 | 0.9406 | 0.9269 | 677.8 |
| B4 | r50_l3_npr_srm_ae3 | 39 | 8.66M | 0.9812 | 0.9812 | 0.9980 | 0.9775 | 0.9850 | 0.9419 | 0.9169 | 1652.2 |

### Fold 0 Per-Cluster Clean Acc / Fake Recall
| Batch | Exp | C0 (F56%) | C1 (F61%) | C2 (F84%) | C3 (F81%) | C4 (F30%) | C5 (F9%) |
|---|---|---|---|---|---|---|---|
| B3 | r50_l2_npr_ae3 | 0.988 / 0.989 | 0.950 / 0.941 | 0.996 / 1.000 | 0.986 / 1.000 | 0.956 / 0.939 | 0.988 / 0.893 |
| B3 | r50_l2_npr_srm_ae3 | 0.988 / 0.995 | 0.957 / 0.947 | 0.996 / 1.000 | 0.986 / 1.000 | 0.952 / 0.915 | 0.985 / 0.893 |
| B3 | r50_l3_npr_ae3 | 0.994 / 0.995 | 0.957 / 0.959 | 0.996 / 1.000 | 0.986 / 1.000 | 0.960 / 0.951 | 0.991 / 1.000 |
| B3 | r50_full_npr_ae3 | 0.988 / 1.000 | 0.961 / 0.965 | 0.992 / 1.000 | 0.964 / 0.975 | 0.964 / 0.951 | 0.982 / 0.929 |
| B4 | densenet121_npr_srm_ae3 | 0.991 / 1.000 | 0.968 / 0.970 | 0.996 / 1.000 | 0.986 / 1.000 | 0.976 / 0.963 | 0.982 / 0.929 |
| B4 | freq_ycbcr_ae3 | 0.933 / 0.995 | 0.929 / 0.947 | 0.958 / 0.991 | 0.978 / 0.992 | 0.960 / 0.951 | 0.994 / 1.000 |
| B4 | patch16_r18_npr_srm_ae3 | 0.994 / 0.995 | 0.968 / 0.959 | 0.996 / 1.000 | 0.986 / 1.000 | 0.960 / 0.939 | 0.985 / 0.893 |
| B4 | r50_l3_npr_srm_ae3 | 0.985 / 0.984 | 0.968 / 0.965 | 0.996 / 1.000 | 0.986 / 0.992 | 0.960 / 0.927 | 0.991 / 0.929 |
=== FROZEN TEST INFERENCE (TTA) ===
  [densenet121_npr_srm_ae3] model=densenet121_npr_srm ep=45 tta=True | fake=194/1000 (0.194) | mean=0.211 q=[0.018,0.023,0.032,0.325,0.805]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b4_densenet121.csv (1000 rows) | pred_fake=194/1000 (0.194) | mean_prob=0.211 q=[0.018,0.023,0.032,0.325,0.805]
  [freq_ycbcr_ae3] model=freq_ycbcr_cnn ep=33 tta=True | fake=369/1000 (0.369) | mean=0.388 q=[0.039,0.084,0.276,0.711,0.898]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b4_freq_ycbcr.csv (1000 rows) | pred_fake=369/1000 (0.369) | mean_prob=0.388 q=[0.039,0.084,0.276,0.711,0.898]
  [patch16_r18_npr_srm_ae3] model=patch16_r18_npr_srm ep=44 tta=True | fake=138/1000 (0.138) | mean=0.183 q=[0.014,0.021,0.050,0.202,0.680]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b4_patch16_r18.csv (1000 rows) | pred_fake=138/1000 (0.138) | mean_prob=0.183 q=[0.014,0.021,0.050,0.202,0.680]
  [r50_l3_npr_srm_ae3] model=resnet50_l3_npr_srm ep=39 tta=True | fake=161/1000 (0.161) | mean=0.187 q=[0.011,0.018,0.034,0.191,0.747]
SAVED /datadrive1/v-xyan/CV-final/outputs/submissions/b4_r50_l3_srm.csv (1000 rows) | pred_fake=161/1000 (0.161) | mean_prob=0.187 q=[0.011,0.018,0.034,0.191,0.747]
=== GRAND ENSEMBLE & ORTHOGONALITY ===
=== 4-Family Pairwise Logit Correlation ===
             DenseNet121   Freq-YCbCr  Patch16-R18  ResNet50-MS
DenseNet121        1.000        0.497        0.913        0.947
Freq-YCbCr         0.497        1.000        0.498        0.521
Patch16-R18        0.913        0.498        1.000        0.955
ResNet50-MS        0.947        0.521        0.955        1.000

Grand 4-Family Mean-Logit Histogram:
  [ -5.0,  -4.5):    0 
  [ -4.5,  -4.0):    6 #
  [ -4.0,  -3.5):  144 ####################################
  [ -3.5,  -3.0):  223 #######################################################
  [ -3.0,  -2.5):  151 #####################################
  [ -2.5,  -2.0):  100 #########################
  [ -2.0,  -1.5):   65 ################
  [ -1.5,  -1.0):   40 ##########
  [ -1.0,  -0.5):   48 ############
  [ -0.5,   0.0):   44 ###########
  [  0.0,   0.5):   45 ###########
  [  0.5,   1.0):   31 #######
  [  1.0,   1.5):   28 #######
  [  1.5,   2.0):   23 #####
  [  2.0,   2.5):   19 ####
  [  2.5,   3.0):   20 #####
  [  3.0,   3.5):    9 ##
  [  3.5,   4.0):    3 
  [  4.0,   4.5):    1 
  [  4.5,   5.0):    0 
  Grand4 Otsu threshold: z >= -1.5767 (prob ~ 0.1713)
SAVED b4_grand4fam_050.csv         | fake=179/1000 | V3-pos covered=N/A
SAVED b4_grand4fam_otsu.csv        | fake=318/1000 | V3-pos covered=N/A
  Spatial3 Otsu threshold: z >= -1.9021 (prob ~ 0.1299)
SAVED b4_spatial3fam_otsu.csv      | fake=313/1000 | V3-pos covered=N/A
SAVED b4_grand4fam_prior500.csv    | fake=500/1000 | V3-pos covered=N/A
=== GENERATING CURVE & CALIBRATION FIGURES ===
Saved /datadrive1/v-xyan/CV-final/outputs/figures/training_curves.png (337.1 KB)
Saved /datadrive1/v-xyan/CV-final/outputs/figures/ablation_progression.png (103.0 KB)
Saved /datadrive1/v-xyan/CV-final/outputs/figures/grand_ensemble_calibration.png (104.3 KB)
