"""Local pure-stdlib calibration for Batch 6 Final (40-model / 35-model / 15-model) logit-space TTA2 ensembles."""

import csv
import math
from pathlib import Path

from calibrate_gmm import (
    SUB_DIR,
    find_cutoff_between,
    fit_gmm_1d,
    gmm_posterior_fake,
    load_v3_pos,
    log_gauss,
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


def compare_vs_b4(ref_ids, preds, b4_pos: set, v3_pos: set):
    pos = {iid for iid, p in zip(ref_ids, preds) if p == 1}
    inter = len(pos & b4_pos)
    union = len(pos | b4_pos)
    only_new = pos - b4_pos
    only_b4 = b4_pos - pos
    jac = inter / union if union else 0.0
    print(
        f"    vs B4_sp3_otsu(313): shared={inter}, only_new={len(only_new)} (V3:{len(only_new & v3_pos)}), "
        f"only_B4={len(only_b4)} (V3:{len(only_b4 & v3_pos)}), jac={jac:.3f}"
    )


def calibrate_and_export(prefix: str, ref_ids, z_vals, b4_pos: set, v3_pos: set, export_050: bool = False, export_eqprior: bool = False):
    print_hist(f"{prefix} Mean-Logit Histogram", z_vals)
    g = fit_gmm_1d(z_vals, n_iter=300, var_floor=1e-4)
    print(f"\n=== {prefix} 1D Heteroscedastic GMM (EM iters={g['iters']}, loglik={g['loglik']:.2f}) ===")
    print(f"  Component 0 (Real): mu0={g['mu0']:+.4f}, s0={g['s0']:.4f}, pi0={g['pi0']:.4f}")
    print(f"  Component 1 (Fake): mu1={g['mu1']:+.4f}, s1={g['s1']:.4f}, pi1={g['pi1']:.4f}")

    t_otsu = otsu_threshold(z_vals)
    z_post = find_cutoff_between(g, equal_prior=False)
    z_eq = find_cutoff_between(g, equal_prior=True)
    print(f"  Otsu cutoff:       z* = {t_otsu:+.4f} (prob ~ {1.0/(1.0+math.exp(-t_otsu)):.4f})")
    print(f"  GMM post cutoff:   z* = {z_post:+.4f} (prob ~ {1.0/(1.0+math.exp(-z_post)):.4f})")
    if export_eqprior:
        print(f"  GMM eqprior cut:   z* = {z_eq:+.4f} (prob ~ {1.0/(1.0+math.exp(-z_eq)):.4f})")

    preds_gmm = [1 if gmm_posterior_fake(z, g) >= 0.5 else 0 for z in z_vals]
    preds_eq = [
        1 if log_gauss(z, g["mu1"], g["var1"]) >= log_gauss(z, g["mu0"], g["var0"]) else 0
        for z in z_vals
    ]
    lf_post = sum(1 for z, p in zip(z_vals, preds_gmm) if z < g["mu0"] and p == 1)
    lf_eq = sum(1 for z, p in zip(z_vals, preds_eq) if z < g["mu0"] and p == 1)
    print(f"  Left-tail flips (z < mu0 predicted Fake): post={lf_post}, eqprior={lf_eq}")

    if export_050:
        p050 = [1 if z >= 0.0 else 0 for z in z_vals]
        save_csv(SUB_DIR / f"{prefix}_050.csv", ref_ids, p050, v3_pos)
        compare_vs_b4(ref_ids, p050, b4_pos, v3_pos)

    p_otsu = [1 if z >= t_otsu else 0 for z in z_vals]
    save_csv(SUB_DIR / f"{prefix}_otsu.csv", ref_ids, p_otsu, v3_pos)
    compare_vs_b4(ref_ids, p_otsu, b4_pos, v3_pos)

    save_csv(SUB_DIR / f"{prefix}_gmm.csv", ref_ids, preds_gmm, v3_pos)
    compare_vs_b4(ref_ids, preds_gmm, b4_pos, v3_pos)

    if export_eqprior:
        save_csv(SUB_DIR / f"{prefix}_gmm_eqprior.csv", ref_ids, preds_eq, v3_pos)
        compare_vs_b4(ref_ids, preds_eq, b4_pos, v3_pos)


def main():
    files = {
        "pt16": "b6_5fold_patch16_ltta2.probs.csv",
        "l2": "b6_5fold_r50_l2_ltta2.probs.csv",
        "l3": "b6_5fold_r50_l3_ltta2.probs.csv",
        "l4": "b6_5fold_r50_full_ltta2.probs.csv",
        "dn": "b6_5fold_densenet121_ltta2.probs.csv",
        "rgb": "b6_5fold_r50_rgb_mild_ltta2.probs.csv",
        "serx": "b6_5fold_seresnext50_mild_ltta2.probs.csv",
        "mdn": "b6_5fold_densenet121_mild_ltta2.probs.csv",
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
    b4_pos = load_pos_set(SUB_DIR / "b4_spatial3fam_otsu.csv")
    n = len(ref_ids)

    z_15 = [(zs["rgb"][i] + zs["serx"][i] + zs["mdn"][i]) / 3.0 for i in range(n)]
    z_35 = [
        0.25 * (0.5 * zs["dn"][i] + 0.5 * zs["mdn"][i])
        + 0.25 * zs["pt16"][i]
        + 0.25 * ((zs["l2"][i] + zs["l3"][i] + zs["l4"][i]) / 3.0)
        + 0.25 * zs["serx"][i]
        for i in range(n)
    ]
    z_40 = [
        0.20 * (0.5 * zs["dn"][i] + 0.5 * zs["mdn"][i])
        + 0.20 * zs["pt16"][i]
        + 0.20 * ((zs["l2"][i] + zs["l3"][i] + zs["l4"][i]) / 3.0)
        + 0.20 * zs["serx"][i]
        + 0.20 * zs["rgb"][i]
        for i in range(n)
    ]

    calibrate_and_export("b6_40model_grand", ref_ids, z_40, b4_pos, v3_pos, export_050=True, export_eqprior=True)
    calibrate_and_export("b6_35model_npr_mild", ref_ids, z_35, b4_pos, v3_pos, export_050=False, export_eqprior=False)
    calibrate_and_export("b6_15model_mild_only", ref_ids, z_15, b4_pos, v3_pos, export_050=False, export_eqprior=False)


if __name__ == "__main__":
    main()
