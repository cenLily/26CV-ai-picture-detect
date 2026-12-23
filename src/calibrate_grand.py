"""Cross-family orthogonality analysis and Grand Ensemble calibration (pure stdlib, zero test labels)."""

import csv
import math
from pathlib import Path

SUB_DIR = Path(__file__).resolve().parent.parent / "outputs" / "submissions"
V3_CSV = Path(__file__).resolve().parent.parent.parent / "handout" / "04-kaggle-submission.csv"


def load_probs(name: str):
    path = SUB_DIR / name
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["image_id"] for r in rows], [float(r["prob"]) for r in rows]


def to_logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def pearson(x, y) -> float:
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def otsu_threshold(values) -> float:
    sv = sorted(values)
    n = len(sv)
    total = sum(sv)
    c_sum = 0.0
    best_var, best_t = -1.0, 0.0
    for k in range(100, n - 100):
        c_sum += sv[k - 1]
        w0 = k / n
        w1 = 1.0 - w0
        m0 = c_sum / k
        m1 = (total - c_sum) / (n - k)
        bv = w0 * w1 * (m0 - m1) ** 2
        if bv > best_var:
            best_var = bv
            best_t = 0.5 * (sv[k - 1] + sv[k])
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
    ov_str = f"{len(pos & v3_pos)}/{len(v3_pos)} ({len(pos & v3_pos)/len(v3_pos):.3f})" if v3_pos else "N/A"
    print(f"SAVED {filename:28s} | fake={len(pos):3d}/1000 | V3-pos covered={ov_str}")


def print_hist(title: str, z):
    print(f"\n{title}:")
    for b in range(-10, 10):
        lo, hi = b * 0.5, (b + 1) * 0.5
        cnt = sum(1 for v in z if lo <= v < hi)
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

    n = len(ref_ids)
    z_dn = [to_logit(p) for p in p_dn]
    z_fq = [to_logit(p) for p in p_fq]
    z_pt = [to_logit(p) for p in p_pt]
    z_r50 = [(to_logit(a) + to_logit(b) + to_logit(c)) / 3.0 for a, b, c in zip(p_l2s, p_l3s, p_l4)]

    names = ["DenseNet121", "Freq-YCbCr", "Patch16-R18", "ResNet50-MS"]
    vecs = [z_dn, z_fq, z_pt, z_r50]
    print("=== 4-Family Pairwise Logit Correlation ===")
    print("             " + "  ".join(f"{nm:>11s}" for nm in names))
    for i, nm in enumerate(names):
        row_s = "  ".join(f"{pearson(vecs[i], vecs[j]):11.3f}" for j in range(4))
        print(f"{nm:12s} {row_s}")

    # 1. Grand 4-family ensemble (equal weight in logit space)
    z_grand4 = [(z_dn[i] + z_fq[i] + z_pt[i] + z_r50[i]) / 4.0 for i in range(n)]
    t4 = otsu_threshold(z_grand4)
    print_hist("Grand 4-Family Mean-Logit Histogram", z_grand4)
    print(f"  Grand4 Otsu threshold: z >= {t4:.4f} (prob ~ {1.0 / (1.0 + math.exp(-t4)):.4f})")
    save_csv("b4_grand4fam_050.csv", ref_ids, [1 if z >= 0.0 else 0 for z in z_grand4], v3_pos)
    save_csv("b4_grand4fam_otsu.csv", ref_ids, [1 if z >= t4 else 0 for z in z_grand4], v3_pos)

    # 2. Spatial 3-family ensemble (DenseNet121 + Patch16-R18 + ResNet50-MS)
    z_sp3 = [(z_dn[i] + z_pt[i] + z_r50[i]) / 3.0 for i in range(n)]
    t3 = otsu_threshold(z_sp3)
    print(f"  Spatial3 Otsu threshold: z >= {t3:.4f} (prob ~ {1.0 / (1.0 + math.exp(-t3)):.4f})")
    save_csv("b4_spatial3fam_otsu.csv", ref_ids, [1 if z >= t3 else 0 for z in z_sp3], v3_pos)

    # 3. Also export Grand 4-Family Top-500 (prior matching) for comparison if needed
    order = sorted(range(n), key=lambda i: -z_grand4[i])
    preds_500 = [0] * n
    for i in order[:500]:
        preds_500[i] = 1
    save_csv("b4_grand4fam_prior500.csv", ref_ids, preds_500, v3_pos)


if __name__ == "__main__":
    main()
