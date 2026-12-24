"""Local pure-stdlib calibration & comparison script for Batch 6 25-model logit-space TTA2 ensembles."""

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


def load_logits_and_ids(fname: str):
    path = SUB_DIR / fname
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["image_id"] for r in rows]
    if "logit" in rows[0]:
        z = [float(r["logit"]) for r in rows]
    else:
        z = [to_logit(float(r["prob"])) for r in rows]
    return ids, z


def load_pos_set(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["image_id"] for r in csv.DictReader(f) if int(r["label"]) == 1}


def compare_with_ref(name: str, ref_ids, preds, ref_pos: set, v3_pos: set):
    pos = {iid for iid, p in zip(ref_ids, preds) if p == 1}
    inter = len(pos & ref_pos)
    union = len(pos | ref_pos)
    only_new = pos - ref_pos
    only_ref = ref_pos - pos
    jac = inter / union if union else 0.0
    print(
        f"    vs B4_sp3_otsu(313): shared={inter}, only_new={len(only_new)} (V3:{len(only_new & v3_pos)}), "
        f"only_B4={len(only_ref)} (V3:{len(only_ref & v3_pos)}), jac={jac:.3f}"
    )


def run_calibration(prefix: str, ref_ids, z_vals, b4_pos: set, v3_pos: set):
    print_hist(f"{prefix} Mean-Logit Histogram", z_vals)
    g = fit_gmm_1d(z_vals, n_iter=300, var_floor=1e-4)
    print(f"\n=== {prefix} 1D Heteroscedastic GMM (EM iters={g['iters']}, loglik={g['loglik']:.2f}) ===")
    print(f"  Component 0 (Real): mu0={g['mu0']:+.4f}, s0={g['s0']:.4f}, pi0={g['pi0']:.4f}")
    print(f"  Component 1 (Fake): mu1={g['mu1']:+.4f}, s1={g['s1']:.4f}, pi1={g['pi1']:.4f}")

    z_post = find_cutoff_between(g, equal_prior=False)
    z_eq = find_cutoff_between(g, equal_prior=True)
    t_otsu = otsu_threshold(z_vals)
    print(f"  Otsu cutoff:       z* = {t_otsu:+.4f} (prob ~ {1.0/(1.0+math.exp(-t_otsu)):.4f})")
    print(f"  GMM post cutoff:   z* = {z_post:+.4f} (prob ~ {1.0/(1.0+math.exp(-z_post)):.4f})")
    print(f"  GMM eqprior cut:   z* = {z_eq:+.4f} (prob ~ {1.0/(1.0+math.exp(-z_eq)):.4f})")

    preds_otsu = [1 if z >= t_otsu else 0 for z in z_vals]
    preds_gmm = [1 if gmm_posterior_fake(z, g) >= 0.5 else 0 for z in z_vals]
    preds_eq = [
        1 if log_gauss(z, g["mu1"], g["var1"]) >= log_gauss(z, g["mu0"], g["var0"]) else 0
        for z in z_vals
    ]
    lf_post = sum(1 for z, p in zip(z_vals, preds_gmm) if z < g["mu0"] and p == 1)
    lf_eq = sum(1 for z, p in zip(z_vals, preds_eq) if z < g["mu0"] and p == 1)
    print(f"  Left-tail flips (z < mu0 predicted Fake): post={lf_post}, eqprior={lf_eq}")

    for tag, preds in [("otsu", preds_otsu), ("gmm", preds_gmm), ("gmm_eqprior", preds_eq)]:
        out_path = SUB_DIR / f"{prefix}_{tag}.csv"
        save_csv(out_path, ref_ids, preds, v3_pos)
        compare_with_ref(tag, ref_ids, preds, b4_pos, v3_pos)


def main():
    ref_ids, z_pt = load_logits_and_ids("b6_5fold_patch16_ltta2.probs.csv")
    ids2, z_l2 = load_logits_and_ids("b6_5fold_r50_l2_ltta2.probs.csv")
    ids3, z_l3 = load_logits_and_ids("b6_5fold_r50_l3_ltta2.probs.csv")
    ids4, z_l4 = load_logits_and_ids("b6_5fold_r50_full_ltta2.probs.csv")
    ids5, z_dn = load_logits_and_ids("b6_5fold_densenet121_ltta2.probs.csv")
    assert ref_ids == ids2 == ids3 == ids4 == ids5, "image_id mismatch!"

    v3_pos = load_v3_pos()
    b4_pos = load_pos_set(SUB_DIR / "b4_spatial3fam_otsu.csv")

    n = len(ref_ids)
    z_3fam = [(z_dn[i] + z_pt[i] + (z_l2[i] + z_l3[i] + z_l4[i]) / 3.0) / 3.0 for i in range(n)]
    z_eq5 = [(z_dn[i] + z_pt[i] + z_l2[i] + z_l3[i] + z_l4[i]) / 5.0 for i in range(n)]

    run_calibration("b6_25model_3fam", ref_ids, z_3fam, b4_pos, v3_pos)
    run_calibration("b6_25model_eq5", ref_ids, z_eq5, b4_pos, v3_pos)


if __name__ == "__main__":
    main()
