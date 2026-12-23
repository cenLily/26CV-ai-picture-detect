"""Cross-family orthogonality analysis and Grand Ensemble calibration (zero test labels)."""

import csv
import math
from pathlib import Path
import numpy as np

SUB_DIR = Path(__file__).resolve().parent.parent / "outputs" / "submissions"
V3_CSV = Path(__file__).resolve().parent.parent.parent / "handout" / "04-kaggle-submission.csv"


def load_probs(name: str):
    path = SUB_DIR / name
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["image_id"] for r in rows], np.array([float(r["prob"]) for r in rows], dtype=np.float64)


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def otsu_threshold(values: np.ndarray) -> float:
    sv = np.sort(values)
    n = len(sv)
    total = float(sv.sum())
    c_sum = 0.0
    best_var, best_t = -1.0, 0.0
    for k in range(100, n - 100):
        c_sum += float(sv[k - 1])
        w0 = k / n
        w1 = 1.0 - w0
        m0 = c_sum / k
        m1 = (total - c_sum) / (n - k)
        bv = w0 * w1 * (m0 - m1) ** 2
        if bv > best_var:
            best_var = bv
            best_t = 0.5 * float(sv[k - 1] + sv[k])
    return best_t


def save_csv(filename: str, ref_ids, preds, v3_pos):
    path = SUB_DIR / filename
    assert len(ref_ids) == len(preds) == 1000
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "label"])
        for iid, p in zip(ref_ids, preds):
            w.writerow([iid, int(p)])
    pos = {iid for iid, p in zip(ref_ids, preds) if p == 1}
    ov = len(pos & v3_pos)
    print(f"SAVED {filename:28s} | fake={len(pos):3d}/1000 | V3-pos covered={ov}/{len(v3_pos)} ({ov/len(v3_pos):.3f})")


def print_hist(title: str, z: np.ndarray):
    print(f"\n{title}:")
    for b in range(-10, 10):
        lo, hi = b * 0.5, (b + 1) * 0.5
        cnt = int(((z >= lo) & (z < hi)).sum())
        print(f"  [{lo:5.1f}, {hi:5.1f}): {cnt:4d} " + "#" * (cnt // 4))


def main():
    ref_ids, p_dn = load_probs("b4_densenet121.probs.csv")
    _, p_fq = load_probs("b4_freq_ycbcr.probs.csv")
    _, p_pt = load_probs("b4_patch16_r18.probs.csv")
    _, p_l3s = load_probs("b4_r50_l3_srm.probs.csv")
    _, p_l2s = load_probs("b3_r50_l2_srm_ae3.probs.csv")
    _, p_l4 = load_probs("b3_r50_full_npr_ae3.probs.csv")

    v3_pos = set()
    if V3_CSV.exists():
        with V3_CSV.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if int(r["label"]) == 1:
                    v3_pos.add(r["image_id"])

    z_dn = to_logit(p_dn)
    z_fq = to_logit(p_fq)
    z_pt = to_logit(p_pt)
    z_r50 = (to_logit(p_l2s) + to_logit(p_l3s) + to_logit(p_l4)) / 3.0

    names = ["DenseNet121", "Freq-YCbCr", "Patch16-R18", "ResNet50-MS"]
    mat = np.stack([z_dn, z_fq, z_pt, z_r50], axis=0)
    corr = np.corrcoef(mat)
    print("=== 4-Family Pairwise Logit Correlation ===")
    print("             " + "  ".join(f"{n:>11s}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:12s} " + "  ".join(f"{corr[i, j]:11.3f}" for j in range(4)))

    # 1. Grand 4-family ensemble (equal weight in logit space)
    z_grand4 = (z_dn + z_fq + z_pt + z_r50) / 4.0
    t4 = otsu_threshold(z_grand4)
    print_hist("Grand 4-Family Mean-Logit Histogram", z_grand4)
    print(f"  Grand4 Otsu threshold: z >= {t4:.4f} (prob ~ {1/(1+math.exp(-t4)):.4f})")
    save_csv("b4_grand4fam_050.csv", ref_ids, (z_grand4 >= 0.0).astype(int), v3_pos)
    save_csv("b4_grand4fam_otsu.csv", ref_ids, (z_grand4 >= t4).astype(int), v3_pos)

    # 2. Spatial 3-family ensemble (DenseNet121 + Patch16-R18 + ResNet50-MS)
    z_sp3 = (z_dn + z_pt + z_r50) / 3.0
    t3 = otsu_threshold(z_sp3)
    print(f"  Spatial3 Otsu threshold: z >= {t3:.4f} (prob ~ {1/(1+math.exp(-t3)):.4f})")
    save_csv("b4_spatial3fam_otsu.csv", ref_ids, (z_sp3 >= t3).astype(int), v3_pos)


if __name__ == "__main__":
    main()
