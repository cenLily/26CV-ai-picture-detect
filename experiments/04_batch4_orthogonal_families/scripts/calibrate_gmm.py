"""1D 2-component Heteroscedastic GMM calibration for Batch 4 & Batch 5 (pure Python stdlib, zero test labels)."""

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from calibration_utils import (
    find_cutoff_between,
    fit_gmm_1d,
    gmm_posterior_fake,
    load_probs,
    load_v3_pos,
    log_gauss,
    otsu_threshold,
    print_hist,
    save_csv,
    to_logit,
)

EXP = REPO_ROOT / "experiments"
B3_SUB = EXP / "03_batch3_multiscale_otsu" / "submissions"
B4_SUB = EXP / "04_batch4_orthogonal_families" / "submissions"
B5_SUB = EXP / "05_batch5_5fold_20models" / "submissions"


def calibrate_logits(ref_ids, z_vals, prefix: str, out_dir: Path, include_050_otsu: bool = False):
    v3_pos = load_v3_pos()
    print_hist(f"{prefix} Mean-Logit Histogram", z_vals)

    g = fit_gmm_1d(z_vals, n_iter=300, var_floor=1e-4)
    print(f"\n=== {prefix} 1D Heteroscedastic GMM (EM iters={g['iters']}, loglik={g['loglik']:.2f}) ===")
    print(f"  Component 0 (Real): mu0={g['mu0']:+.4f}, s0={g['s0']:.4f}, pi0={g['pi0']:.4f}")
    print(f"  Component 1 (Fake): mu1={g['mu1']:+.4f}, s1={g['s1']:.4f}, pi1={g['pi1']:.4f}")

    z_post = find_cutoff_between(g, equal_prior=False)
    z_eq = find_cutoff_between(g, equal_prior=True)
    print(f"  Posterior cutoff (in [mu0,mu1]):  z* = {z_post:+.4f} (prob ~ {1.0/(1.0+math.exp(-z_post)):.4f})")
    print(f"  Equal-prior cutoff (in [mu0,mu1]): z* = {z_eq:+.4f} (prob ~ {1.0/(1.0+math.exp(-z_eq)):.4f})")

    preds_post = [1 if gmm_posterior_fake(z, g) >= 0.5 else 0 for z in z_vals]
    preds_eq = [
        1 if log_gauss(z, g["mu1"], g["var1"]) >= log_gauss(z, g["mu0"], g["var0"]) else 0
        for z in z_vals
    ]

    left_flip_post = sum(1 for z, p in zip(z_vals, preds_post) if z < g["mu0"] and p == 1)
    left_flip_eq = sum(1 for z, p in zip(z_vals, preds_eq) if z < g["mu0"] and p == 1)
    print(f"  Left-tail flips (z < mu0 predicted Fake due to s1 > s0): post={left_flip_post}, eqprior={left_flip_eq}")
    if left_flip_post > 0:
        mono_cnt = sum(1 for z in z_vals if z >= z_post)
        print(f"    (Note: monotonic z >= {z_post:+.4f} would predict {mono_cnt} fakes)")
    if left_flip_eq > 0:
        mono_cnt = sum(1 for z in z_vals if z >= z_eq)
        print(f"    (Note: monotonic z >= {z_eq:+.4f} would predict {mono_cnt} fakes)")

    if include_050_otsu:
        t_otsu = otsu_threshold(z_vals)
        print(f"  Otsu threshold:                   z* = {t_otsu:+.4f} (prob ~ {1.0/(1.0+math.exp(-t_otsu)):.4f})")
        save_csv(out_dir / f"{prefix}_050.csv", ref_ids, [1 if z >= 0.0 else 0 for z in z_vals], v3_pos)
        save_csv(out_dir / f"{prefix}_otsu.csv", ref_ids, [1 if z >= t_otsu else 0 for z in z_vals], v3_pos)

    save_csv(out_dir / f"{prefix}_gmm.csv", ref_ids, preds_post, v3_pos)
    save_csv(out_dir / f"{prefix}_gmm_eqprior.csv", ref_ids, preds_eq, v3_pos)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["b4_spatial3fam", "b5_20model"], default="b4_spatial3fam")
    args = parser.parse_args()

    if args.mode == "b4_spatial3fam":
        ref_ids, p_dn = load_probs(B4_SUB / "b4_densenet121.probs.csv")
        ids_pt, p_pt = load_probs(B4_SUB / "b4_patch16_r18.probs.csv")
        ids_l2s, p_l2s = load_probs(B3_SUB / "b3_r50_l2_srm_ae3.probs.csv")
        ids_l3s, p_l3s = load_probs(B4_SUB / "b4_r50_l3_srm.probs.csv")
        ids_l4, p_l4 = load_probs(B3_SUB / "b3_r50_full_npr_ae3.probs.csv")
        assert ref_ids == ids_pt == ids_l2s == ids_l3s == ids_l4, "image_id mismatch!"

        z_dn = [to_logit(p) for p in p_dn]
        z_pt = [to_logit(p) for p in p_pt]
        z_r50_ms = [(to_logit(a) + to_logit(b) + to_logit(c)) / 3.0 for a, b, c in zip(p_l2s, p_l3s, p_l4)]
        z_sp3 = [(z_dn[i] + z_pt[i] + z_r50_ms[i]) / 3.0 for i in range(len(ref_ids))]

        calibrate_logits(ref_ids, z_sp3, "b4_spatial3fam", B4_SUB, include_050_otsu=False)
    else:
        fam_files = [
            "b5_5fold_patch16.probs.csv",
            "b5_5fold_r50_l2.probs.csv",
            "b5_5fold_r50_l3.probs.csv",
            "b5_5fold_densenet121.probs.csv",
        ]
        ref_ids = None
        logits_per_fam = []
        for fname in fam_files:
            ids, probs = load_probs(B5_SUB / fname)
            if ref_ids is None:
                ref_ids = ids
            else:
                assert ref_ids == ids, f"image_id mismatch in {fname}"
            logits_per_fam.append([to_logit(p) for p in probs])

        n = len(ref_ids)
        z_20 = [sum(lf[i] for lf in logits_per_fam) / len(logits_per_fam) for i in range(n)]
        calibrate_logits(ref_ids, z_20, "b5_20model", B5_SUB, include_050_otsu=True)


if __name__ == "__main__":
    main()
