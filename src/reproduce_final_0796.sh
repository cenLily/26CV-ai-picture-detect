#!/usr/bin/env bash
# Standalone reproduction script for the winning Kaggle Public LB 0.79600 submission:
# b6_40model_grand_otsu.csv (40 from-scratch models, 8 full 5-fold families, logit-space ltta2, 1D Otsu)
#
# Prerequisites:
#   1. Environment activated (`source env.sh`)
#   2. `data/raw/test.zip` placed under `/datadrive1/v-xyan/CV-final/data/raw/test.zip`
#   3. Extract `final_40model_0796_checkpoints.tar` into the repo root so all 40 checkpoints exist under `outputs/`

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

SUB_DIR="outputs/submissions/batch6"
mkdir -p "${SUB_DIR}"

echo "[1/9] 5-Fold Patch16-R18 (native_jpeg, ltta2)"
python src/infer_test.py --tta --save_probs \
  --ckpts \
    outputs/batch4/fold0/patch16_r18_npr_srm_ae3/best.pt \
    outputs/batch5/fold1/patch16_r18_npr_srm/best.pt \
    outputs/batch5/fold2/patch16_r18_npr_srm/best.pt \
    outputs/batch5/fold3/patch16_r18_npr_srm/best.pt \
    outputs/batch5/fold4/patch16_r18_npr_srm/best.pt \
  --out_csv "${SUB_DIR}/b6_5fold_patch16_ltta2.csv"

echo "[2/9] 5-Fold ResNet50-L2 NPR+SRM (native_jpeg, ltta2)"
python src/infer_test.py --tta --save_probs \
  --ckpts \
    outputs/batch3/fold0/r50_l2_npr_srm_ae3/best.pt \
    outputs/batch5/fold1/resnet50_l2_npr_srm/best.pt \
    outputs/batch5/fold2/resnet50_l2_npr_srm/best.pt \
    outputs/batch5/fold3/resnet50_l2_npr_srm/best.pt \
    outputs/batch5/fold4/resnet50_l2_npr_srm/best.pt \
  --out_csv "${SUB_DIR}/b6_5fold_r50_l2_ltta2.csv"

echo "[3/9] 5-Fold ResNet50-L3 NPR+SRM (native_jpeg, ltta2)"
python src/infer_test.py --tta --save_probs \
  --ckpts \
    outputs/batch4/fold0/r50_l3_npr_srm_ae3/best.pt \
    outputs/batch5/fold1/resnet50_l3_npr_srm/best.pt \
    outputs/batch5/fold2/resnet50_l3_npr_srm/best.pt \
    outputs/batch5/fold3/resnet50_l3_npr_srm/best.pt \
    outputs/batch5/fold4/resnet50_l3_npr_srm/best.pt \
  --out_csv "${SUB_DIR}/b6_5fold_r50_l3_ltta2.csv"

echo "[4/9] 5-Fold ResNet50-Full L4 NPR (native_jpeg, ltta2)"
python src/infer_test.py --tta --save_probs \
  --ckpts \
    outputs/batch3/fold0/r50_full_npr_ae3/best.pt \
    outputs/batch6/fold1/resnet50_npr/best.pt \
    outputs/batch6/fold2/resnet50_npr/best.pt \
    outputs/batch6/fold3/resnet50_npr/best.pt \
    outputs/batch6/fold4/resnet50_npr/best.pt \
  --out_csv "${SUB_DIR}/b6_5fold_r50_full_ltta2.csv"

echo "[5/9] 5-Fold DenseNet121 NPR+SRM (native_jpeg, ltta2)"
python src/infer_test.py --tta --save_probs \
  --ckpts \
    outputs/batch4/fold0/densenet121_npr_srm_ae3/best.pt \
    outputs/batch5/fold1/densenet121_npr_srm/best.pt \
    outputs/batch5/fold2/densenet121_npr_srm/best.pt \
    outputs/batch5/fold3/densenet121_npr_srm/best.pt \
    outputs/batch5/fold4/densenet121_npr_srm/best.pt \
  --out_csv "${SUB_DIR}/b6_5fold_densenet121_ltta2.csv"

echo "[6/9] 5-Fold ResNet50 Pure-RGB (native_mild, ltta2)"
python src/infer_test.py --tta --save_probs \
  --ckpts \
    outputs/batch6/fold0/r50_rgb_mild_ae3/best.pt \
    outputs/batch6/fold1/r50_rgb_mild_ae3/best.pt \
    outputs/batch6/fold2/r50_rgb_mild_ae3/best.pt \
    outputs/batch6/fold3/r50_rgb_mild_ae3/best.pt \
    outputs/batch6/fold4/r50_rgb_mild_ae3/best.pt \
  --out_csv "${SUB_DIR}/b6_5fold_r50_rgb_mild_ltta2.csv"

echo "[7/9] 5-Fold SEResNeXt50 NPR+SRM (native_mild, ltta2)"
python src/infer_test.py --tta --save_probs \
  --ckpts \
    outputs/batch6/fold0/seresnext50_npr_srm_mild_ae3/best.pt \
    outputs/batch6/fold1/seresnext50_npr_srm_mild_ae3/best.pt \
    outputs/batch6/fold2/seresnext50_npr_srm_mild_ae3/best.pt \
    outputs/batch6/fold3/seresnext50_npr_srm_mild_ae3/best.pt \
    outputs/batch6/fold4/seresnext50_npr_srm_mild_ae3/best.pt \
  --out_csv "${SUB_DIR}/b6_5fold_seresnext50_mild_ltta2.csv"

echo "[8/9] 5-Fold DenseNet121 NPR+SRM (native_mild, ltta2)"
python src/infer_test.py --tta --save_probs \
  --ckpts \
    outputs/batch6/fold0/densenet121_npr_srm_mild_ae3/best.pt \
    outputs/batch6/fold1/densenet121_npr_srm_mild_ae3/best.pt \
    outputs/batch6/fold2/densenet121_npr_srm_mild_ae3/best.pt \
    outputs/batch6/fold3/densenet121_npr_srm_mild_ae3/best.pt \
    outputs/batch6/fold4/densenet121_npr_srm_mild_ae3/best.pt \
  --out_csv "${SUB_DIR}/b6_5fold_densenet121_mild_ltta2.csv"

echo "[9/9] Unsupervised 1D Otsu Calibration -> b6_40model_grand_otsu.csv (expected: 340/1000 Fake, LB 0.79600)"
python src/batch6/calibrate_b6_final.py
echo "Done! Final submission: ${SUB_DIR}/b6_40model_grand_otsu.csv"
