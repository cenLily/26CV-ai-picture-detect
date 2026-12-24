# From-Scratch AI-Generated Image Detection

> **100% trained from random initialization** (`weights=None` / `pretrained=False`), zero external data or pretrained weights.  
> **Current Kaggle Public LB Best**: **0.79600** (`b6_40model_grand_otsu.csv`, 40-model 8-family Grand Heterogeneous Ensemble + `ltta2` + Otsu), surpassing our previous V3 3-seed baseline (**0.74100**, **+5.50 pt**!) and V4/V5 (**0.59600 / 0.59800**). Batch 7 adds **3 new 5-fold `native_mild` families (55 total models across 11 families)** — **45-Model High-Sep 9-Family OOF** reaches **0.9459 / AUROC 0.9891** (Q60) and **0.9435 / AUROC 0.9867** (Res75+Q60), with razor-sharp **`15.4σ`** Real-peak separation!  
> **易读版技术报告（含架构图与设计动机）**：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)  
> **详细公式与实验配置**：[docs/METHOD_AND_EXPERIMENTS.md](docs/METHOD_AND_EXPERIMENTS.md) · **专业术语速查（NPR/SRM/Otsu 等）**：[docs/GLOSSARY.md](docs/GLOSSARY.md) · **Checkpoint 清单与外链**：[CHECKPOINTS.md](CHECKPOINTS.md)

![整体系统架构图](outputs/figures/overall_framework.png)

## Visual Summary

- Architecture diagrams: [outputs/figures/overall_framework.png](outputs/figures/overall_framework.png), [outputs/figures/module_details.png](outputs/figures/module_details.png)
- Training loss / Balanced Acc / AUROC curves (Batch 1–4): [outputs/figures/training_curves.png](outputs/figures/training_curves.png)
- Ablation & Kaggle Public LB progression: [outputs/figures/ablation_progression.png](outputs/figures/ablation_progression.png)
- 4-Family orthogonality heatmap & Otsu logit calibration: [outputs/figures/grand_ensemble_calibration.png](outputs/figures/grand_ensemble_calibration.png)

## Key Scientific Findings

1. **Shortcut Discovery via Forensic EDA** ([outputs/eda/forensic_spectra.png](outputs/eda/forensic_spectra.png), [outputs/eda/noise_umap_clusters.png](outputs/eda/noise_umap_clusters.png)):
   - Although all 8,000 labeled images are stored as `512x512 RGB PNG`, **two 8x8 JPEG blockiness numbers alone (`block_h, block_v`) achieve 77.21% Acc / 0.782 AUROC** on the training set (Fake median `1.053` vs Real `1.010`).
   - Real photos (ImageNet-1k style) exhibit a strong mid-frequency band hump around `r ≈ 0.22–0.25 cycles/px`; Fake images split into distinct noise clusters, notably **C2** (84.4% Fake, heavy JPEG blocking `1.092`, blurry 377 KB) and **C3** (81.3% Fake, sharp high-frequency energy, low blocking `1.026`, 638 KB).
   - Unregularized `ResNet34` (`r34_clean`) hits **98.19%** on clean `fold0`, but collapses to **64.50%** on JPEG Q60 and **50.40% / 50.04%** (random chance) on unseen `leave_c3` / `leave_c2` under JPEG Q60!

2. **Native-Resolution `native_jpeg` + NPR + From-Scratch Real-Only Autoencoders** ([outputs/batch2/batch2_native_summary.md](outputs/batch2/batch2_native_summary.md)):
   - Destructive augmentations (strong resize + blur + spectral dropout) suppressed Kaggle precision (`b1_r34_npr`: 0.65000). Switching to **`native_jpeg`** (100% native `512x512` geometry + flips/rot90 + JPEG Q45–95 `p=0.50`) restored high precision (**92.8%**) and pushed single-fold `r50_npr_natjpeg_ae` to **0.70300**.
   - **3 Color-Faithful Real-Only Autoencoders** trained solely on `fold0` Real training images (`deconv` 31.8 dB, `bilinear` 30.9 dB, `pixelshuffle` 32.0 dB; color-shifted `latent8x` caught by visual inspection and excluded) inject semantically identical neural-decoder hard negatives. On `fold0`, adding AE raised `Res75+Q60` balanced accuracy from **89.94% → 93.87%** (+32.56 pt over `r34_clean`!) with **zero resize augmentation**.

3. **Restricted Receptive Field Depth Ablation & Unsupervised Otsu Logit Calibration** ([outputs/batch3/batch3_summary.md](outputs/batch3/batch3_summary.md)):
   - Truncated `ResNet50-L2 + NPR + SRM + 3-AE` (only **1.53M** params!) achieves **0.9981 AUROC** on `fold0` (highest of all experiments) and **100.0%** Fake recall on sharp cluster C3.
   - Across `test.zip`, cross-generator logit shift compresses most unseen fakes below `0.50` (`[0.00, 0.05)` holds 427 images; `0.10–1.00` holds 437). Unsupervised 1D Otsu thresholding in ensemble mean-logit space (`z >= -1.7435`, **zero test labels**) lifts `b3_ens4` from **0.68900 → 0.75900** (+7.0 pt!).

4. **Cross-Family Orthogonality & Heteroscedastic GMM Calibration** ([outputs/batch4/batch4_summary.md](outputs/batch4/batch4_summary.md), [src/calibrate_gmm.py](src/calibrate_gmm.py)):
   - Pure frequency-domain CNN (`freq_ycbcr_ae3`, 1.99M) achieves low logit correlation (`0.497–0.521`) with spatial families, yet fails cross-source on Kaggle (**0.59900**). Removing it from the ensemble lifted Public LB from **0.76200 → 0.77900** (+1.7 pt, est. **94.6% precision** at 313 fakes).
   - Unsupervised logit histograms reveal an asymmetric heteroscedastic structure: a narrow Real spike (`μ0≈-3.70, σ0≈0.37`) vs. a wide Fake distribution (`μ1≈-0.67, σ1≈1.94`, **~5.2×** std ratio). Equal-variance Otsu cuts too conservatively; 1D 2-component heteroscedastic GMM recovers the natural Bayes boundary without test labels (`b4_spatial3fam_gmm.csv`: 435 fakes, 97.5% V3-pos coverage; `b5_20model_gmm.csv`: 386 fakes, 0 left-tail flips).

5. **Batch 5: Full 5-Fold CV & 20-Model 4× Dihedral TTA Ensemble** ([outputs/batch5/batch5_summary.md](outputs/batch5/batch5_summary.md)):
   - All 4 winning spatial families (`patch16_r18_npr_srm`, `resnet50_l2_npr_srm`, `resnet50_l3_npr_srm`, `densenet121_npr_srm`) were trained across all 5 stratified folds (20 total models) with **strictly leakage-free AE pools** (each fold excludes AE reconstructions of its own validation Real images).
   - **8,000-image OOF Ensemble** (equal-weight logit mean across 4 families): Clean **0.9824 / AUROC 0.9982**, JPEG Q60 **0.9381 / AUROC 0.9847**, Res75+Q60 **0.9245 / AUROC 0.9802**.
   - **Root-cause diagnosis of B5 (`0.769–0.774`) vs B4 (`0.779`)**: (1) `infer_test.py` averaged folds & inverted `tta4` views in probability space rather than logit space; (2) B5 omitted global-RF `resnet50_npr` (L4); (3) unsupervised `test.zip` forensic check revealed low JPEG blocking (`blk≈1.002`) and ~30% weaker `NPR` residual energy (`0.014` vs `0.020` in train), creating a shared blind spot across the 4 homogeneous NPR+SRM `native_jpeg` families (`r=0.92–0.98`).

6. **Batch 6: Logit-Space `ltta2`, Gentle `native_mild`, Stride-1 ConvNeXt & 40-Model Grand Heterogeneous Ensemble** ([outputs/batch6/batch6_final_summary.md](outputs/batch6/batch6_final_summary.md)):
   - Fixed `infer_test.py` to average TTA views and checkpoints in **logit space** (`ltta2`: H-flip only) and completed 5-fold global-RF `resnet50_npr` (25-model OOF Res75+Q60 **0.9307 / AUROC 0.9815**).
   - Added gentle anti-resampling augmentation **`native_mild`** (`p=0.40` roundtrip `0.75–0.95→512` + `JPEG Q50–95`, no blur/crop/dropout) and 3 orthogonal architectures: pure RGB `resnet50_rgb`, `seresnext50_npr_srm` (**F4 record: `bal=0.9875 / AUROC=0.9993`!**), and stride-1-stem **`convnext_tiny_s1_npr_srm`** (fixing the patchify `4×4` stem jumped `fold0` from **0.5731 → 0.9581 / AUROC 0.9915**, kept as ablation).
   - Expanded the 3 forensic-verified `native_mild` winners (`resnet50_rgb`, `seresnext50_npr_srm`, `densenet121_npr_srm`) to all 5 folds (**8 families × 5 folds = 40 models**).
   - **8,000-image OOF Grand Heterogeneous Ensemble**: Clean **0.9850 / AUROC 0.9985**, JPEG Q60 **0.9436 / AUROC 0.9875**, Res75+Q60 **0.9364 / AUROC 0.9843** (**+1.19 pt** Bal over B5 20-model!). `35-Model NPR+SRM+Mild` hit **0.9856 / AUROC 0.9986** clean. Zero left-tail GMM flips across all calibrated submissions.

7. **Batch 7: Championship Pure-RGB & `native_mild` 5-Fold Expansion (55 Total Models) + Cross-Generator `leave_c3/c2` Table** ([outputs/batch7/batch7_summary.md](outputs/batch7/batch7_summary.md)):
   - Completed 2 new **100% Pure-RGB** 5-fold `native_mild` families (`seresnext50_rgb`: **`14.4σ`** Real-peak separation, Q60 `0.9395`, Res75+Q60 **`0.9306`**; `densenet121_rgb`: **`11.4σ`** separation, Q60 `0.9336`) and upgraded `resnet50_l3_npr_srm` to 5-fold `native_mild` (Clean **`0.9840 ± 0.0029`**, F0/F1 AUROC **`0.9987`**).
   - **8,000-image OOF Ensembles**: `30-Model All-Mild 6-Family` hits Clean **0.9845 / AUROC 0.9986**, Q60 **0.9464 / AUROC 0.9889**, Res75+Q60 **0.9426 / AUROC 0.9865**; `45-Model High-Sep 9-Family` (dropping `3.5σ` `pt16_nj`/`l2_nj`) hits Q60 **AUROC 0.9891** & Res75+Q60 **0.9435 / AUROC 0.9867**; `55-Model Full 11-Family` hits Clean **0.9848 / AUROC 0.9986**.
   - **Cross-Generator `leave_c3` / `leave_c2` breakthrough**: `seresnext50_mild_ae3` jumps `leave_c3` from Batch 1 `r34_clean` (`0.5040 / 0.5008`) to **`0.8685 / 0.8189`** (Clean **`0.9763 / AUROC 0.9976`**) and `leave_c2` to **`0.6817 / 0.6455`** (Clean AUC **`0.8772`**).

## Kaggle Leaderboard Progression

| Submission | Model / Calibration | Pred Fake (`/1000`) | Public LB |
|---|---|---:|---:|
| Old V4 / V5 | Prior iterations (dual-stream / proxy-cohort) | 118 / 106 | 0.59600 / 0.59800 |
| Old V3 | 16-tile PatchNet (3-seed, 467K) | 279 | 0.74100 |
| `b1_r34_npr.csv` | `fold0` ResNet34-NPR (`antishortcut` heavy aug) | 350 | 0.65000 |
| `b1_ens_rgb_npr_tta.csv` | `fold0` RGB+NPR (`antishortcut` heavy aug) | 277 | 0.58300 |
| `b2_r34_npr_natjpeg_ae_tta.csv` | `fold0` ResNet34-NPR + `native_jpeg` + 2-AE | 217 | 0.66300 |
| `b2_ens3_npr_tta.csv` | `fold0` 3-model mix (incl. no-AE) | 198 | 0.65800 |
| `b2_r50_npr_natjpeg_ae_tta.csv` | `fold0` ResNet50-NPR + `native_jpeg` + 2-AE | 237 | 0.70300 |
| `b3_r50_l2_npr_ae3.csv` | `fold0` ResNet50-L2 (1.53M) + NPR + 3-AE | 200 | 0.65800 |
| `b3_r50_l3_npr_ae3.csv` | `fold0` ResNet50-L3 (8.66M) + NPR + 3-AE | 226 | 0.68000 |
| `b3_ens_l2_l4_tta.csv` | `fold0` L2-SRM + L4 ensemble (`thr=0.50`, ~97% prec) | 201 | 0.68900 |
| `b3_ens4_rank_prior500.csv` | `fold0` Multi-Scale 4-model rank Top-500 | 500 | 0.73800 |
| `b3_ens4_logit_otsu359.csv` | `fold0` Multi-Scale 4-model logit Otsu | 359 | **0.75900** |
| `b4_freq_ycbcr.csv` | `fold0` Pure 2D-FFT + YCbCr CNN (negative ablation) | 369 | 0.59900 |
| `b4_grand4fam_prior500.csv` | `fold0` 4-Family Grand Ensemble Top-500 | 500 | 0.71800 |
| `b4_grand4fam_otsu.csv` | `fold0` 4-Family Grand Ensemble logit Otsu | 318 | 0.76200 |
| `b4_spatial3fam_otsu.csv` | `fold0` 3 Spatial Families logit Otsu (`z>=-1.87`) | 313 | **0.77900** |
| `b4_spatial3fam_gmm.csv` | `fold0` 3 Spatial Families heteroscedastic GMM (`P>=0.5`) | 435 | *Not submitted* |
| `b4_spatial3fam_gmm_eqprior.csv` | `fold0` 3 Spatial Families GMM eq-prior (`z*>=-2.90`) | 438 | 0.77000 |
| `b5_20model_050.csv` | 5-Fold × 4 Families (20 models, `tta4`, `thr=0.50`) | 145 | *Not submitted* |
| `b5_20model_otsu.csv` | 5-Fold × 4 Families (20 models, `tta4`, Otsu `z>=-2.08`) | 325 | 0.76900 |
| `b5_20model_gmm.csv` | 5-Fold × 4 Families (20 models, `tta4`, GMM `P>=0.5`) | 386 | 0.77400 |
| `b5_20model_gmm_eqprior.csv` | 5-Fold × 4 Families (20 models, `tta4`, GMM eq-prior) | 396 | 0.77400 |
| `b6_40model_grand_otsu.csv` | **40-Model** Grand Heterogeneous (`ltta2`, Otsu `z>=-1.93`) | 340 | **0.79600** |
| `b6_40model_grand_gmm.csv` | **40-Model** Grand Heterogeneous (`ltta2`, GMM `P>=0.5`) | 456 | 0.76600 |
| `b6_35model_npr_mild_otsu.csv` | **35-Model** NPR+SRM+Mild (`ltta2`, Otsu `z>=-1.98`) | 325 | 0.78900 |
| `b6_35model_npr_mild_gmm.csv` | **35-Model** NPR+SRM+Mild (`ltta2`, GMM `P>=0.5`) | 422 | 0.78600 |
| `b6_15model_mild_only_otsu.csv` | **15-Model** Mild-Only (`rgb+serx+mdn`, `ltta2`, Otsu) | 333 | **0.79300** |
| `b6_25model_3fam_otsu.csv` | 25-Model `native_jpeg` (+L4, `ltta2`, Otsu) | 318 | *Ablation* |
| `b7_45model_clean9fam_otsu.csv` | **45-Model** High-Sep 9-Fam (`15.4σ`, `ltta2`, Otsu) | 341 | *Ready (#1)* |
| `b7_30model_mild6fam_otsu.csv` | **30-Model** All-Mild 6-Fam (`15.2σ`, `ltta2`, Otsu) | 330 | *Ready (#2)* |
| `b7_15model_pure_rgb_otsu.csv` | **15-Model** 100% Pure-RGB 3-Arch (`15.4σ`, Otsu) | 372 | *Ready (#3)* |
| `b7_30model_mild6fam_gmm75.csv` | **30-Model** All-Mild 6-Fam (GMM `P>=0.75`, wide!) | 542 | *Ready (alt)* |
| `b7_45model_clean9fam_gmm75.csv` | **45-Model** High-Sep 9-Fam (GMM `P>=0.75`, wide!) | 566 | *Ready (alt)* |

## Repository Structure

```text
├── CHECKPOINTS.md              # Checkpoint inventory & external hosting instructions
├── docs/
│   ├── TECHNICAL_REPORT.md        # 易读版技术报告（含架构图与动机）
│   ├── METHOD_AND_EXPERIMENTS.md  # Full principles, formulas, protocols & results
│   └── GLOSSARY.md                # 核心专业术语速查手册（NPR/SRM/MIL/AE/Otsu 等）
├── env.sh                      # Remote environment & cache paths
├── requirements.txt
├── src/
│   ├── eda.py                  # Forensic EDA (2D residual FFT, 8x8 blockiness, UMAP)
│   ├── splits.py               # Stratified 5-fold + leave-C2 / leave-C3 splits
│   ├── models.py               # ResNet34/50, L2/L3, DenseNet121, SEResNeXt50 (+RGB), ConvNeXt-S1, Freq-YCbCr, Patch16-R18
│   ├── dataset.py              # Native 512x512 loader, native_jpeg/native_mild/antishortcut, leak-free AE injection
│   ├── train.py                # Unified bf16 training + EMA + RealCentric + patch loss
│   ├── train_ae.py             # From-scratch Real-only Autoencoders (deconv/bilinear/pixelshuffle/latent8x)
│   ├── infer_test.py           # Pure-forward test.zip inference with logit-space TTA (ltta2/ltta4)
│   ├── calibrate_prior.py      # Unsupervised prior-matching & 1D Otsu logit calibration
│   ├── calibrate_grand.py      # Cross-family orthogonality correlation & grand ensemble
│   ├── calibrate_gmm.py        # 1D 2-component heteroscedastic GMM calibration (pure stdlib)
│   ├── calibrate_b6*.py        # Batch 6 25/35/40/15-model logit-space calibration & comparisons
│   ├── calibrate_b7_final.py   # Batch 7 15/30/45-model calibration & comparisons
│   ├── plot_curves.py          # Training curves, ablation bars & calibration plots
│   └── summarize_batch{1..7}*.py
├── logs/                       # Complete EDA and training logs (Batch 1–7)
└── outputs/
    ├── eda/                    # Contact sheets, spectra, UMAP, summary.json
    ├── figures/                # training_curves, ablation_progression, grand_ensemble_calibration
    ├── batch1/                 # Batch 1 configs, histories, eval summaries & summary table
    ├── batch2/                 # AE preview + Batch 2 native_jpeg summary
    ├── batch2_native/          # Batch 2 native_jpeg configs, histories, eval summaries
    ├── batch3/                 # 4-AE preview + Batch 3 configs, histories, eval summaries
    ├── batch4/                 # Batch 4 configs, histories, eval summaries & summary table
    ├── batch5/                 # Batch 5 (Folds 1–4 × 4 families) configs, histories, OOF summary
    ├── batch6/                 # Batch 6 (Wave 6A/6B/6C, 40-model OOF summary & configs)
    ├── batch7/                 # Batch 7 (3 new 5-fold families, 55-model OOF & 11-family corr)
    ├── batch7_xgen/            # Cross-generator leave_c3 / leave_c2 paper ablation runs
    └── submissions/            # Ready-to-upload Kaggle submission CSVs & probs
```

## Quick Reproduction

```bash
source env.sh
python src/eda.py
python src/splits.py
python src/train_ae.py --decoder deconv --epochs 25
python src/train_ae.py --decoder bilinear --epochs 25
python src/train_ae.py --decoder pixelshuffle --epochs 30
python src/train.py --exp_name r50_l2_npr_srm_ae3 --model resnet50_l2_npr_srm \
  --aug native_jpeg --split fold0 --epochs 45 --ema_decay 0.995 \
  --ae_dirs "outputs/batch2/ae_recon_fold0/deconv,outputs/batch2/ae_recon_fold0/bilinear,outputs/batch2/ae_recon_fold0/pixelshuffle" \
  --ae_prob 0.40 --out_root outputs/batch3
python src/infer_test.py --ckpts outputs/batch3/fold0/r50_l2_npr_srm_ae3/best.pt --tta --save_probs --out_csv outputs/submissions/b3_r50_l2_srm_ae3.csv
python src/calibrate_prior.py
```
