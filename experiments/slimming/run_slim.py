"""Reproduce the three-checkpoint candidate, preserving B6 calibration."""
import argparse
import csv
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from calibration_utils import otsu_threshold
from infer_test import ZipTestDataset, predict_single_ckpt

WEIGHTS = (
    "outputs/batch6/fold0/densenet121_npr_srm_mild_ae3/best.pt",
    "outputs/batch3/fold0/r50_l2_npr_srm_ae3/best.pt",
    "outputs/batch7/fold0/densenet121_rgb_mild_ae3/best.pt",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw"),
                        help="Directory containing test.zip and sample_submission.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a BF16-capable CUDA GPU to reproduce B6 inference.")
    with (args.data / "sample_submission.csv").open(encoding="utf-8-sig") as f:
        ids = [r["image_id"] for r in csv.DictReader(f)]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError("This calibration expects the course test set of 1,000 images.")
    test_zip = args.data / "test.zip"
    with zipfile.ZipFile(test_zip) as zf:
        members = {Path(n).name: n for n in zf.namelist() if "__MACOSX" not in n}
    ds = ZipTestDataset(ids, members, test_zip, size=512)
    loader = torch.utils.data.DataLoader(ds, 64, num_workers=4, pin_memory=True)
    logits = []
    for path in WEIGHTS:
        z, model, epoch = predict_single_ckpt(ROOT / path, loader, torch.device("cuda"), tta=True)
        print(model, epoch, flush=True)
        logits.append(z.astype(np.float64))
    score = sum(z * (1/3) for z in logits)
    threshold = otsu_threshold(score.tolist())
    labels = (score >= threshold).astype(int)
    print(f"threshold={threshold:.7f}, fake={labels.sum()}/{len(ids)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label"])
        writer.writerows(zip(ids, labels))


if __name__ == "__main__":
    main()
