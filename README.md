# AI-Generated Image Detection with Out-of-Fold Distillation

**KD7 Full** scores **0.80600** on the Kaggle public leaderboard with a single DenseNet121 detector. The B6 ensemble scores 0.79600 with 40 classifiers. All models originated from random initialization on the course data. The student starts from our own fold-0 checkpoint and trains for three more epochs.

| Model | Parameters | Forward time per 1,000 images | Public score |
|---|---:|---:|---:|
| B6 Grand, 40 classifiers | 540.69M | 107.24 s | 0.79600 |
| B6 without multi-scale ResNet | 371.96M | 72.45 s | 0.79900 |
| Slim58, four classifiers | 57.65M | 11.47 s | 0.79000 |
| Slim15, three classifiers | 15.54M | 8.66 s | 0.78800 |
| Full data, random initialization (epoch 44) | 7.01M | 3.60 s | 0.78800 |
| KD7 Full control, hard labels only | 7.01M | 3.58 s | 0.79600 |
| KD7-25T Fold-0, 25-model teacher KD | 7.01M | 3.54 s | 0.79900 |
| KD7-25T Full, 25-model teacher KD | 7.01M | 3.54 s | 0.80600 |
| **KD7 Full, out-of-fold distillation** | **7.01M** | **3.52 s** | **0.80600** |

The student uses 98.70% fewer inference parameters. Timings cover two views per image on an A100 80GB PCIe with cached inputs, batch size 64 and BF16. They exclude decoding, loading weights and calibration. B6 and its family-removal timings sum the measured runtimes of the retained classifiers. Slim timings average the single-fold configurations. These are forward-pass measurements from the project runs.

The teacher combines five equally weighted families, eight variants and five folds per variant. Each training image receives soft targets from the eight classifiers that held it out. The two refinement runs see the same 8,000 images in three conditions. The student changes 22 decisions relative to the hard-label control and gains 1.00 percentage point on the public split.

The separate [full-data run from scratch](experiments/full_scratch/README.md) uses the same 7.01M detector with randomly initialized classifier weights. We selected epoch 44 in advance using [five-fold training histories](experiments/distill7/results/densenet_epoch_selection.csv). Its [predictions](experiments/full_scratch/full_scratch_e44.csv) scored 0.78800, 1.8 percentage points below the distilled student. Only the paired refinement comparison isolates the 1.0-point change associated with teacher supervision. All three full-data runs use the entire labeled archive, so none has independent validation accuracy.

The [five-family removal study](experiments/pruning/README.md) now has public scores for all five cases. Removing all three multi-scale ResNet variants reduced the ensemble to 25 classifiers and raised the public score from 0.79600 to 0.79900. Only five of the 1,000 decisions changed. Dropping the RGB-only family incurred the largest public loss (0.78900). KD7 Full used the original 40-classifier teacher bank. In a controlled follow-up, [25-model teacher distillation](experiments/distill7_25t/README.md) kept the same initialization, hyperparameters, and three-epoch paired views while swapping in the pruned 25-classifier teacher (`0.79900`): `fold0` KD improved from `0.79700` to **`0.79900`** (+0.20 pt, tying the 371.96M teacher with one 7.01M model), and full-data KD reproduced the exact `0.80600` predictions byte-for-byte (`1000/1000` identical to `kd7_full.csv`).

- [Primary prediction CSV](experiments/distill7/kd7_full.csv) · [Paired ablations and logs](experiments/distill7/README.md) · [25-model teacher KD](experiments/distill7_25t/README.md) · [Model subset study](experiments/slimming/README.md)
- [Hugging Face checkpoints](https://huggingface.co/cen6655/26CV-ai-gen-images-detect) · [Inference package and checksums](CHECKPOINTS.md) · [Training protocol](experiments/distill7/REPRODUCE.md) · [Course submission guide](SUBMISSION_GUIDE.md)
- [Earlier Batches 1–7 report](paper/03-experiment-report.pdf) · [Technical background](docs/TECHNICAL_REPORT.md) · [Glossary](docs/GLOSSARY.md)

## Run KD7 Full

Download the verified package from [Hugging Face](https://huggingface.co/cen6655/26CV-ai-gen-images-detect) (or check [CHECKPOINTS.md](CHECKPOINTS.md) for hashes and alternate bundles). Extract it into a new directory. The archive includes the inference code and a reference CSV. The original course test files are required.

```bash
hf download cen6655/26CV-ai-gen-images-detect student/kd7_full.tar --local-dir .
tar -xf student/kd7_full.tar
cd kd7_full
sha256sum -c SHA256SUMS.txt
python -B predict.py --data /path/to/data/raw --out replay.csv
cmp replay.csv kd7_full.csv
```

The package preserves the historical batch threshold implementation for reproducibility. Its cumulative sum omits the smallest 99 logits. It is specific to this 1,000-image submission. See [inference notes](experiments/distill7/USAGE.md).

## Historical experiments and teacher construction (Batches 1–7)

The B6 teacher combines five families, eight variants and five folds per variant. KD7 Full uses one student at inference.

![B6 teacher training and inference pipeline](paper/figures/overall_framework_final.png)

## Visual Summary

- [B6 pipeline](paper/figures/overall_framework_final.pdf) · [Teacher architectures](paper/figures/network_architectures_final.png) · [Forensic inputs, autoencoders and hybrid pooling](paper/figures/module_details_final.png)
- Earlier detailed diagrams for reference — [Pipeline](outputs/figures/overall_framework.png) · [Networks](outputs/figures/network_architectures.png) · [Modules](outputs/figures/module_details.png)
- Forensic EDA & AE QC: [outputs/eda/forensic_spectra.png](outputs/eda/forensic_spectra.png), [outputs/eda/noise_umap_clusters.png](outputs/eda/noise_umap_clusters.png), [outputs/batch3/ae4_preview.jpg](outputs/batch3/ae4_preview.jpg)
- Training loss / Balanced Acc / AUROC curves (Batches 1–7, incl. ConvNeXt stride-1 `+38.5 pt` fix): [outputs/figures/training_curves.png](outputs/figures/training_curves.png)
- Kaggle LB progression, Pure-RGB ratio U-curve & Otsu vs GMM: [outputs/figures/ablation_progression.png](outputs/figures/ablation_progression.png)
- 11-Family correlation heatmap & B6 40-model Otsu vs GMM calibration: [outputs/figures/grand_ensemble_calibration.png](outputs/figures/grand_ensemble_calibration.png)
- Qualitative spatial anomaly heatmaps & error analysis (`fold0` val, zero test images): [outputs/figures/qualitative_heatmaps.jpg](outputs/figures/qualitative_heatmaps.jpg)

## Key Scientific Findings

1. **Shortcut Discovery via Forensic EDA** ([outputs/eda/forensic_spectra.png](outputs/eda/forensic_spectra.png), [outputs/eda/noise_umap_clusters.png](outputs/eda/noise_umap_clusters.png)):
   - Although all 8,000 labeled images are stored as `512×512 RGB PNG`, **two 8×8 JPEG blockiness numbers alone (`block_h, block_v`) achieve 77.21% Acc / 0.782 AUROC** (Fake median `1.053` vs Real `1.010`).
   - Real photos exhibit a strong mid-frequency band hump around `r ≈ 0.22–0.25 cycles/px`; Fake images split into distinct noise clusters, notably **C2** (84.4% Fake, heavy JPEG blocking `1.092`, blurry 377 KB) and **C3** (81.3% Fake, sharp high-frequency energy, low blocking `1.026`, 638 KB).
   - Unregularized `ResNet34` (`r34_clean`) hits **98.19%** on clean `fold0`, but collapses to **64.50%** on JPEG Q60 and **50.40% / 50.04%** (random chance) on unseen `leave_c3` / `leave_c2` under JPEG Q60.

2. **Augmentation Sweet Spot: `antishortcut` → `native_jpeg` → `native_mild`** ([outputs/batch2/batch2_native_summary.md](outputs/batch2/batch2_native_summary.md), [outputs/batch6/batch6_final_summary.md](outputs/batch6/batch6_final_summary.md)):
   - Destructive heavy augmentation (`antishortcut`) hurt Kaggle precision (`b1_r34_npr`: **0.65000**). Switching to **`native_jpeg`** (100% native `512×512` + flips/rot90 + JPEG Q45–95 `p=0.50`) pushed single-fold `r50_npr_natjpeg_ae` to **0.70300** (92.8% precision).
   - Unsupervised `test.zip` forensics revealed very low JPEG blocking (`blk≈1.002`) and ~30% weaker `NPR` residual energy (`0.014` vs `0.020` in train), motivating gentle **`native_mild`** (`p=0.40` roundtrip `0.75–0.95→512` + `JPEG Q50–95`, no blur/crop/dropout). Just 15 `native_mild` models reached **0.79300** Public LB!

3. **Leak-Free From-Scratch Real-Only 3-AE Hard Negatives** ([outputs/batch3/ae4_preview.jpg](outputs/batch3/ae4_preview.jpg)):
   - 3 color-faithful 4×-bottleneck AEs trained solely on 3,200 `fold0`-train Real photos (`deconv` 31.84 dB, `bilinear` 30.85 dB, `pixelshuffle` 31.96 dB; color-shifted `latent8x` 25.83 dB caught by visual QC and excluded).
   - Adding AE raised `Res75+Q60` balanced accuracy on `fold0` from **89.94% → 93.87%** (+3.93 pt, +32.56 pt over `r34_clean`) with **zero resize augmentation**. Per-fold filtering removes validation Real reconstructions for strictly leakage-free 5-fold CV.

4. **Stride-1 Anti-Aliased Stem & Restricted Receptive Field** ([outputs/batch3/batch3_summary.md](outputs/batch3/batch3_summary.md), [outputs/batch6/batch6_summary.md](outputs/batch6/batch6_summary.md)):
   - Replacing ConvNeXt-Tiny's `4×4` patchify stem with a `stride=1` 3×3 forensic stem resurrected from-scratch training from **57.31% → 95.81% / AUROC 0.9915 (+38.50 pt!)**.
   - Truncated `ResNet50-L2 + NPR + SRM + 3-AE` (only **1.53M** params) achieves **0.9981 AUROC** on `fold0` and 100.0% Fake recall on sharp cluster C3.

5. **Orthogonal Families & Cross-Generator `leave_c3 / leave_c2` Breakthrough** ([outputs/batch4/batch4_summary.md](outputs/batch4/batch4_summary.md), [outputs/batch7/batch7_summary.md](outputs/batch7/batch7_summary.md)):
   - Pure frequency-domain CNN (`freq_ycbcr_ae3`, 1.99M) had low correlation (`r≈0.50`) with spatial CNNs yet failed cross-source (**0.59900**). Removing it lifted LB **0.76200 → 0.77900**.
   - On unseen `leave_c3`, `seresnext50_mild_ae3` jumped Q60 Balanced Acc from Batch 1 `r34_clean` (`0.5040`) to **`0.8685`** (**+36.5 pt**), and `dn121_natjpeg_ae3` jumped `Res75+Q60` from `0.5008` to **`0.8635`** (**+36.3 pt**). On `leave_c2`, `seresnext50_mild_ae3` reached **`0.6817`** Q60 (**+18.1 pt**, Clean AUC `0.8772`).

6. **Logit-Space `ltta2` & Unsupervised Calibration: Why 1D Otsu Beat Heteroscedastic GMM** ([outputs/figures/grand_ensemble_calibration.png](outputs/figures/grand_ensemble_calibration.png)):
   - Switching from Batch 5 prob-mean `tta4` (**0.76900 / 0.77400**) to logit-space H-flip `ltta2` + adding global-RF `L4`, `native_mild`, and Pure-RGB pushed **B6 40-model Otsu to `0.79600`**.
   - As Real peaks sharpen (`σ0 = 0.17–0.40`, up to `19.8σ` separation), heteroscedastic 1D GMM over-cuts into the Real shoulder (`456–566` fakes → LB **`0.76600 / 0.74800 / 0.73000`**), whereas equal-variance **1D Otsu** consistently stays near the optimal precision-recall valley (`325–341` fakes → LB **`0.78300–0.79600`**).

7. **Pure-RGB : NPR+SRM U-Shaped Ratio Curve (Batches 6 & 7)** ([outputs/figures/ablation_progression.png](outputs/figures/ablation_progression.png)):
   - `0%` Pure-RGB (`b6_35model_npr_mild_otsu`): **`0.78900`**
   - **`20%` Pure-RGB + full multi-RF (`b6_40model_grand_otsu`): `0.79600` (PEAK, +0.70 pt!)**
   - `50%` Pure-RGB without `Patch16`/`L2` (`b7_30model_mild6fam_otsu` / `b7_45model_clean9fam_otsu`): **`0.78400` / `0.78300`**
   - `100%` Pure-RGB (`b7_15model_pure_rgb_otsu`): **`0.76800`** (zero high-pass filters, still **+2.70 pt** over V3 `0.74100`!)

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
| `b3_ens4_logit_otsu359.csv` | `fold0` Multi-Scale 4-model logit Otsu | 359 | 0.75900 |
| `b4_freq_ycbcr.csv` | `fold0` Pure 2D-FFT + YCbCr CNN (negative ablation) | 369 | 0.59900 |
| `b4_grand4fam_prior500.csv` | `fold0` 4-Family Grand Ensemble Top-500 | 500 | 0.71800 |
| `b4_grand4fam_otsu.csv` | `fold0` 4-Family Grand Ensemble logit Otsu | 318 | 0.76200 |
| `b4_spatial3fam_otsu.csv` | `fold0` 3 Spatial Families logit Otsu (`z>=-1.87`) | 313 | 0.77900 |
| `b4_spatial3fam_gmm_eqprior.csv` | `fold0` 3 Spatial Families GMM eq-prior (`z*>=-2.90`) | 438 | 0.77000 |
| `b5_20model_otsu.csv` | 5-Fold × 4 Families (20 models, `tta4`, Otsu `z>=-2.08`) | 325 | 0.76900 |
| `b5_20model_gmm.csv` | 5-Fold × 4 Families (20 models, `tta4`, GMM `P>=0.5`) | 386 | 0.77400 |
| `b5_20model_gmm_eqprior.csv` | 5-Fold × 4 Families (20 models, `tta4`, GMM eq-prior) | 396 | 0.77400 |
| **`b6_40model_grand_otsu.csv`** | **40-Model 8-Fam Grand (`ltta2`, 20% RGB, Otsu `z>=-1.93`) ★** | **340** | **`0.79600`** |
| **`b6_15model_mild_only_otsu.csv`** | **15-Model Mild-Only (`rgb+serx+mdn`, `ltta2`, Otsu) ★** | **333** | **`0.79300`** |
| `b6_35model_npr_mild_otsu.csv` | 35-Model NPR+SRM+Mild (0% RGB, `ltta2`, Otsu) | 325 | 0.78900 |
| `b6_35model_npr_mild_gmm.csv` | 35-Model NPR+SRM+Mild (`ltta2`, GMM `P>=0.5`) | 422 | 0.78600 |
| `b6_40model_grand_gmm.csv` | 40-Model 8-Fam Grand (`ltta2`, GMM `P>=0.5`) | 456 | 0.76600 |
| `b7_30model_mild6fam_otsu.csv` | 30-Model All-Mild 6-Fam (50% RGB, `ltta2`, Otsu) | 330 | 0.78400 |
| `b7_45model_clean9fam_otsu.csv` | 45-Model High-Sep 9-Fam (50% RGB, `ltta2`, Otsu) | 341 | 0.78300 |
| `b7_15model_pure_rgb_otsu.csv` | 15-Model 100% Pure-RGB 3-Arch (`ltta2`, Otsu) | 372 | 0.76800 |
| `b7_30model_mild6fam_gmm75.csv` | 30-Model All-Mild 6-Fam (GMM `P>=0.75`) | 542 | 0.74800 |
| `b7_45model_clean9fam_gmm75.csv` | 45-Model High-Sep 9-Fam (GMM `P>=0.75`) | 566 | 0.73000 |

## Repository Structure

```text
├── CHECKPOINTS.md              # Checkpoint inventory, release tarball & SHA256
├── SUBMISSION_GUIDE.md         # eLearning Jan 5 checklist & Kaggle final selection guide
├── docs/
│   ├── TECHNICAL_REPORT.md     # 易读版技术报告（完整 Batch 1–7）
│   ├── METHOD_AND_EXPERIMENTS.md  # Full principles, formulas, protocols & results
│   └── GLOSSARY.md             # 核心专业术语速查手册（NPR/SRM/MIL/AE/Otsu 等）
├── experiments/                # slimming/, pruning/, distill7/, distill7_25t/ and full_scratch/
├── paper/
│   ├── 03-experiment-report.pdf # Compiled CVPR 2027 double-column report (≤8 pp body)
│   ├── main.tex / authors.tex / references.bib
│   ├── vendor/                 # cvpr.sty & ieeenat_fullname.bst
│   └── figures/                # Embedded publication-grade figures
├── env.sh / requirements.txt
├── src/                        # 10 shared modules + reproduce_final_0796.sh + batch{1..7}/
├── logs/                       # eda.log + batch{1..7}/ complete logs
└── outputs/                    # eda/, figures/, batch{1..7}/, submissions/batch{1..7}/
```

## Reproduce the B6 teacher ensemble (0.79600)

```bash
source env.sh
# After extracting final_40model_0796_checkpoints.tar into repo root:
bash src/reproduce_final_0796.sh
# Outputs: outputs/submissions/batch6/b6_40model_grand_otsu.csv (340/1000 Fake, Public LB 0.79600)
```
