"""Local pure-stdlib calibration for Batch 7 Championship Ensembles (15 Pure-RGB / 30 All-Mild / 45 High-Sep)."""

import csv
import math
from pathlib import Path

from calibrate_gmm import (
    SUB_DIR,
    fit_gmm_1d,
    gmm_posterior_fake,
    load_v3_pos,
    otsu_threshold,
    print_hist,
    save_csv,
    to_logit,
)


def load_logits(fname: str):
    path = SUB_DIR / fname
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["image_id"] for r in rows]
    z = [float(r["logit"]) for r in rows] if "logit" in rows[0] else [to_logit(float(r["prob"])) for r in rows]
    return ids, z


def load_pos_set(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["image_id"] for r in csv.DictReader(f) if int(r["label"]) == 1}


def compare_vs_b6(ref_ids, preds, b6_pos: set, v3_pos: set):
    pos = {iid for iid, p in zip(ref_ids, preds) if p == 1}
    inter = len(pos & b6_pos)
    union = len(pos | b6_pos)
    only_new = pos - b6_pos
    only_b6 = b6_pos - pos
    jac = inter / union if union else 0.0
    print(
        f"    vs B6_40m_otsu(340, 0.796): shared={inter}, only_new={len(only_new)} (V3:{len(only_new & v3_pos)}), "
        f"only_B6={len(only_b6)} (V3:{len(only_b6 & v3_pos)}), jac={jac:.3f}"
    )


def find_prob_cutoff_between(g: dict, target_p: float = 0.75) -> float:
    lo, hi = g["mu0"], g["mu1"]
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if gmm_posterior_fake(mid, g) < target_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def calibrate_and_export(prefix: str, ref_ids, z_vals, b6_pos: set, v3_pos: set, export_gmm50: bool = True, export_gmm75: bool = True):
    print_hist(f"{prefix} Mean-Logit Histogram", z_vals)
    g = fit_gmm_1d(z_vals, n_iter=300, var_floor=1e-4)
    print(f"\n=== {prefix} 1D Heteroscedastic GMM (EM iters={g['iters']}, loglik={g['loglik']:.2f}) ===")
    print(f"  Component 0 (Real): mu0={g['mu0']:+.4f}, s0={g['s0']:.4f}, pi0={g['pi0']:.4f}")
    print(f"  Component 1 (Fake): mu1={g['mu1']:+.4f}, s1={g['s1']:.4f}, pi1={g['pi1']:.4f}")
    print(f"  Separation: (mu1-mu0)/s0 = {(g['mu1']-g['mu0'])/g['s0']:.2f} sigma")

    t_otsu = otsu_threshold(z_vals)
    z_50 = find_prob_cutoff_between(g, 0.50)
    z_75 = find_prob_cutoff_between(g, 0.75)
    print(f"  Otsu cutoff:       z* = {t_otsu:+.4f} (prob ~ {1.0/(1.0+math.exp(-t_otsu)):.4f})")
    print(f"  GMM P>=0.50 cut:   z* = {z_50:+.4f} (prob ~ {1.0/(1.0+math.exp(-z_50)):.4f})")
    print(f"  GMM P>=0.75 cut:   z* = {z_75:+.4f} (prob ~ {1.0/(1.0+math.exp(-z_75)):.4f})")

    preds_gmm50 = [1 if gmm_posterior_fake(z, g) >= 0.50 else 0 for z in z_vals]
    preds_gmm75 = [1 if gmm_posterior_fake(z, g) >= 0.75 else 0 for z in z_vals]
    lf50 = sum(1 for z, p in zip(z_vals, preds_gmm50) if z < g["mu0"] and p == 1)
    lf75 = sum(1 for z, p in zip(z_vals, preds_gmm75) if z < g["mu0"] and p == 1)
    print(f"  Left-tail flips (z < mu0 predicted Fake): P50={lf50}, P75={lf75}")

    p_otsu = [1 if z >= t_otsu else 0 for z in z_vals]
    save_csv(SUB_DIR / f"{prefix}_otsu.csv", ref_ids, p_otsu, v3_pos)
    compare_vs_b6(ref_ids, p_otsu, b6_pos, v3_pos)

    if export_gmm75:
        save_csv(SUB_DIR / f"{prefix}_gmm75.csv", ref_ids, preds_gmm75, v3_pos)
        compare_vs_b6(ref_ids, preds_gmm75, b6_pos, v3_pos)

    if export_gmm50:
        save_csv(SUB_DIR / f"{prefix}_gmm.csv", ref_ids, preds_gmm50, v3_pos)
        compare_vs_b6(ref_ids, preds_gmm50, b6_pos, v3_pos)


def main():
    files = {
        "r50_rgb": "b6_5fold_r50_rgb_mild_ltta2.probs.csv",
        "serx_rgb": "b7_5fold_seresnext50_rgb_mild_ltta2.probs.csv",
        "dn_rgb": "b7_5fold_densenet121_rgb_mild_ltta2.probs.csv",
        "serx_m": "b6_5fold_seresnext50_mild_ltta2.probs.csv",
        "dn_m": "b6_5fold_densenet121_mild_ltta2.probs.csv",
        "l3_m": "b7_5fold_r50_l3_mild_ltta2.probs.csv",
        "dn_nj": "b6_5fold_densenet121_ltta2.probs.csv",
        "l4_nj": "b6_5fold_r50_full_ltta2.probs.csv",
        "l3_nj": "b6_5fold_r50_l3_ltta2.probs.csv",
    }
    ref_ids = None
    zs = {}
    for k, fn in files.items():
        ids, z = load_logits(fn)
        if ref_ids is None:
            ref_ids = ids
        else:
            assert ids == ref_ids, f"image_id mismatch in {fn}"
        zs[k] = z

    v3_pos = load_v3_pos()
    b6_pos = load_pos_set(SUB_DIR / "b6_40model_grand_otsu.csv")
    n = len(ref_ids)

    z_15_rgb = [(zs["r50_rgb"][i] + zs["serx_rgb"][i] + zs["dn_rgb"][i]) / 3.0 for i in range(n)]
    z_30_mild = [
        (zs["r50_rgb"][i] + zs["serx_rgb"][i] + zs["dn_rgb"][i] + zs["serx_m"][i] + zs["dn_m"][i] + zs["l3_m"][i]) / 6.0
        for i in range(n)
    ]
    z_45_clean = [
        0.50 * z_15_rgb[i]
        + 0.50 * ((zs["serx_m"][i] + zs["dn_m"][i] + zs["l3_m"][i] + zs["dn_nj"][i] + zs["l4_nj"][i] + zs["l3_nj"][i]) / 6.0)
        for i in range(n)
    ]

    calibrate_and_export("b7_30model_mild6fam", ref_ids, z_30_mild, b6_pos, v3_pos, export_gmm50=True, export_gmm75=True)
    calibrate_and_export("b7_45model_clean9fam", ref_ids, z_45_clean, b6_pos, v3_pos, export_gmm50=True, export_gmm75=True)
    calibrate_and_export("b7_15model_pure_rgb", ref_ids, z_15_rgb, b6_pos, v3_pos, export_gmm50=False, export_gmm75=False)


if __name__ == "__main__":
    main()
