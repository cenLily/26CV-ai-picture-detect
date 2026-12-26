"""Batch 7 Final Summary: 3 New 5-Fold Families + OOF Ensembles (15/30/45/55) + leave_c3/c2 Table + 11-Family Correlation."""

import os
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = ROOT / "outputs" / "batch7"
XGEN_DIR = ROOT / "outputs" / "batch7_xgen"
SUB_DIR = ROOT / "outputs" / "submissions"
CONDS = ("clean", "jpeg60", "resize75_q60")

# All 11 full 5-fold families (55 total models!)
FAMILIES_11 = [
    ("pt16_nj", "Patch16-R18 (natjpeg)", "native_jpeg",
     ROOT / "outputs/batch4/fold0/patch16_r18_npr_srm_ae3", ROOT / "outputs/batch5", "patch16_r18_npr_srm", "b6_5fold_patch16_ltta2.probs.csv"),
    ("l2_nj", "ResNet50-L2 (natjpeg)", "native_jpeg",
     ROOT / "outputs/batch3/fold0/r50_l2_npr_srm_ae3", ROOT / "outputs/batch5", "resnet50_l2_npr_srm", "b6_5fold_r50_l2_ltta2.probs.csv"),
    ("l3_nj", "ResNet50-L3 (natjpeg)", "native_jpeg",
     ROOT / "outputs/batch4/fold0/r50_l3_npr_srm_ae3", ROOT / "outputs/batch5", "resnet50_l3_npr_srm", "b6_5fold_r50_l3_ltta2.probs.csv"),
    ("l4_nj", "ResNet50-Full (natjpeg)", "native_jpeg",
     ROOT / "outputs/batch3/fold0/r50_full_npr_ae3", ROOT / "outputs/batch6", "resnet50_npr", "b6_5fold_r50_full_ltta2.probs.csv"),
    ("dn_nj", "DenseNet121 (natjpeg)", "native_jpeg",
     ROOT / "outputs/batch4/fold0/densenet121_npr_srm_ae3", ROOT / "outputs/batch5", "densenet121_npr_srm", "b6_5fold_densenet121_ltta2.probs.csv"),
    ("r50_rgb", "ResNet50-RGB (mild)", "native_mild",
     ROOT / "outputs/batch6/fold0/r50_rgb_mild_ae3", ROOT / "outputs/batch6", "r50_rgb_mild_ae3", "b6_5fold_r50_rgb_mild_ltta2.probs.csv"),
    ("serx_m", "SEResNeXt50 (mild)", "native_mild",
     ROOT / "outputs/batch6/fold0/seresnext50_npr_srm_mild_ae3", ROOT / "outputs/batch6", "seresnext50_npr_srm_mild_ae3", "b6_5fold_seresnext50_mild_ltta2.probs.csv"),
    ("dn_m", "DenseNet121 (mild)", "native_mild",
     ROOT / "outputs/batch6/fold0/densenet121_npr_srm_mild_ae3", ROOT / "outputs/batch6", "densenet121_npr_srm_mild_ae3", "b6_5fold_densenet121_mild_ltta2.probs.csv"),
    ("serx_rgb", "SEResNeXt50-RGB (mild)", "native_mild",
     ROOT / "outputs/batch7/fold0/seresnext50_rgb_mild_ae3", ROOT / "outputs/batch7", "seresnext50_rgb_mild_ae3", "b7_5fold_seresnext50_rgb_mild_ltta2.probs.csv"),
    ("dn_rgb", "DenseNet121-RGB (mild)", "native_mild",
     ROOT / "outputs/batch7/fold0/densenet121_rgb_mild_ae3", ROOT / "outputs/batch7", "densenet121_rgb_mild_ae3", "b7_5fold_densenet121_rgb_mild_ltta2.probs.csv"),
    ("l3_m", "ResNet50-L3 (mild)", "native_mild",
     ROOT / "outputs/batch7/fold0/r50_l3_mild_ae3", ROOT / "outputs/batch7", "r50_l3_mild_ae3", "b7_5fold_r50_l3_mild_ltta2.probs.csv"),
]

NEW_KEYS = ("serx_rgb", "dn_rgb", "l3_m")


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def load_test_logits(fname: str):
    df = pd.read_csv(SUB_DIR / fname)
    ids = df["image_id"].tolist()
    z = df["logit"].to_numpy(dtype=np.float64) if "logit" in df.columns else to_logit(df["prob"].to_numpy(dtype=np.float64))
    return ids, z


def metrics_from_probs(labels: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    pos = labels == 1
    neg = labels == 0
    return {
        "n": int(len(labels)),
        "acc": round(float(accuracy_score(labels, preds)), 4),
        "bal_acc": round(float(balanced_accuracy_score(labels, preds)), 4),
        "auroc": round(float(roc_auc_score(labels, probs)), 4),
        "fake_recall": round(float((preds[pos] == 1).mean()), 4),
        "real_spec": round(float((preds[neg] == 0).mean()), 4),
    }


def fit_gmm_1d_np(values: np.ndarray, n_iter: int = 300, var_floor: float = 1e-4):
    sv = np.sort(values)
    n = len(sv)
    lo, hi = sv[: n // 2], sv[n // 2 :]
    mu0, mu1 = float(lo.mean()), float(hi.mean())
    v0, v1 = max(var_floor, float(lo.var())), max(var_floor, float(hi.var()))
    pi0, pi1 = 0.5, 0.5
    c = -0.5 * math.log(2.0 * math.pi)
    for _ in range(n_iter):
        lp0 = math.log(max(pi0, 1e-12)) + c - 0.5 * math.log(v0) - 0.5 * ((values - mu0) ** 2) / v0
        lp1 = math.log(max(pi1, 1e-12)) + c - 0.5 * math.log(v1) - 0.5 * ((values - mu1) ** 2) / v1
        m = np.maximum(lp0, lp1)
        ln = m + np.log(np.exp(lp0 - m) + np.exp(lp1 - m))
        r1 = np.exp(lp1 - ln)
        r0 = 1.0 - r1
        s0, s1 = float(r0.sum()), float(r1.sum())
        mu0 = float((r0 * values).sum() / max(s0, 1e-12))
        mu1 = float((r1 * values).sum() / max(s1, 1e-12))
        v0 = max(var_floor, float((r0 * (values - mu0) ** 2).sum() / max(s0, 1e-12)))
        v1 = max(var_floor, float((r1 * (values - mu1) ** 2).sum() / max(s1, 1e-12)))
        pi0 = max(1e-6, s0 / n)
        pi1 = max(1e-6, s1 / n)
        pi0, pi1 = pi0 / (pi0 + pi1), pi1 / (pi0 + pi1)
    if mu0 > mu1:
        mu0, mu1 = mu1, mu0
        v0, v1 = v1, v0
        pi0, pi1 = pi1, pi0
    s0, s1 = math.sqrt(v0), math.sqrt(v1)
    return {"mu0": mu0, "s0": s0, "pi0": pi0, "mu1": mu1, "s1": s1, "pi1": pi1, "sep": (mu1 - mu0) / max(s0, 1e-6)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"new_families_mean_std": {}, "per_fold_new": {}, "oof_ensembles": {}, "xgen": {}, "corr_11fam": {}, "gmm_tightness": {}}
    lines = [
        "# Batch 7 Final Summary: Pure-RGB & `native_mild` 5-Fold Expansion (55 Total Models) + Cross-Generator `leave_c3/c2`",
        "",
        "## 1. New Batch 7 5-Fold Families (Mean ± Std)",
        "",
        "| Family | Clean Bal | Clean AUROC | JPEG Q60 Bal | Res75+Q60 Bal |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    per_fold_lines = [
        "",
        "## 5. Batch 7 Per-Fold Breakdown",
        "",
        "| Family | Fold | Best Ep | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal | Sec |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    oof_dfs = {}
    for key, label, aug, f0_dir, f14_root, exp14, _ in FAMILIES_11:
        fold_dirs = [f0_dir] + [f14_root / f"fold{f}" / exp14 for f in (1, 2, 3, 4)]
        vals = {c: {"bal": [], "auc": []} for c in CONDS}
        parts = []
        recs = []
        for f_idx, d in enumerate(fold_dirs):
            es = json.loads((d / "eval_summary.json").read_text(encoding="utf-8"))
            for c in CONDS:
                vals[c]["bal"].append(es["results"][c]["bal_acc"])
                vals[c]["auc"].append(es["results"][c]["auroc"])
            recs.append(es)
            if key in NEW_KEYS:
                per_fold_lines.append(
                    f"| {label} | F{f_idx} | {es['best_epoch']} | {es['results']['clean']['bal_acc']:.4f} | "
                    f"{es['results']['clean']['auroc']:.4f} | {es['results']['jpeg60']['bal_acc']:.4f} | "
                    f"{es['results']['resize75_q60']['bal_acc']:.4f} | {es['total_sec']:.0f} |"
                )
            vp = pd.read_csv(d / "val_preds.csv")
            vp["fold"] = f_idx
            parts.append(vp)
        oof_dfs[key] = pd.concat(parts, ignore_index=True)

        if key in NEW_KEYS:
            def ms(a):
                return f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"
            lines.append(f"| {label} | {ms(vals['clean']['bal'])} | {ms(vals['clean']['auc'])} | {ms(vals['jpeg60']['bal'])} | {ms(vals['resize75_q60']['bal'])} |")
            summary["new_families_mean_std"][key] = {
                c: {m: {"mean": round(float(np.mean(vals[c][m])), 4), "std": round(float(np.std(vals[c][m], ddof=1)), 4)} for m in ("bal", "auc")}
                for c in CONDS
            }
            summary["per_fold_new"][key] = recs

    # 2. 8,000-image OOF Ensembles
    lines.extend([
        "",
        "## 2. 8,000-Image Out-Of-Fold (OOF) Championship Ensembles",
        "",
        "| Ensemble | Condition | N | Acc | Bal | AUROC | Fake Recall | Real Spec |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    w_rgb = {"r50_rgb": 1/3, "serx_rgb": 1/3, "dn_rgb": 1/3}
    w_30 = {k: 1/6 for k in ("r50_rgb", "serx_rgb", "dn_rgb", "serx_m", "dn_m", "l3_m")}
    w_45 = {
        "r50_rgb": 0.5/3, "serx_rgb": 0.5/3, "dn_rgb": 0.5/3,
        "serx_m": 0.5/6, "dn_m": 0.5/6, "l3_m": 0.5/6,
        "dn_nj": 0.5/6, "l4_nj": 0.5/6, "l3_nj": 0.5/6,
    }
    w_55 = {x[0]: 1/len(FAMILIES_11) for x in FAMILIES_11}

    for ens_name, weights in [
        ("15-Model Pure-RGB (mild)", w_rgb),
        ("30-Model All-Mild 6-Family", w_30),
        ("45-Model High-Sep 9-Family", w_45),
        ("55-Model Full 11-Family", w_55),
    ]:
        summary["oof_ensembles"][ens_name] = {}
        for c in CONDS:
            ref = oof_dfs["pt16_nj"]
            ref = ref[ref["condition"] == c].sort_values("image_id").reset_index(drop=True)
            ids = ref["image_id"].to_numpy()
            labels = ref["label"].to_numpy()
            z_ens = np.zeros(len(ref), dtype=np.float64)
            for k, w in weights.items():
                sub = oof_dfs[k][oof_dfs[k]["condition"] == c].sort_values("image_id").reset_index(drop=True)
                assert len(sub) == 8000 and np.array_equal(ids, sub["image_id"].to_numpy())
                z_ens += w * to_logit(sub["prob"].to_numpy())
            p_ens = 1.0 / (1.0 + np.exp(-np.clip(z_ens, -40.0, 40.0)))
            m = metrics_from_probs(labels, p_ens)
            summary["oof_ensembles"][ens_name][c] = m
            lines.append(f"| **{ens_name}** | {c} | {m['n']} | **{m['acc']:.4f}** | **{m['bal_acc']:.4f}** | **{m['auroc']:.4f}** | {m['fake_recall']:.4f} | {m['real_spec']:.4f} |")

    # 3. Cross-Generator leave_c3 / leave_c2 Table
    lines.extend([
        "",
        "## 3. Cross-Generator Generalization (`leave_c3` / `leave_c2` Paper Table)",
        "",
        "| Split | Exp | Model / Aug | Clean Bal | Clean AUC | Q60 Bal | Res75+Q60 Bal |",
        "| :---: | --- | --- | :---: | :---: | :---: | :---: |",
    ])
    xgen_rows = [
        ("leave_c3", "B1 r34_clean", ROOT / "outputs/batch1/leave_c3/r34_clean/eval_summary.json"),
        ("leave_c3", "B1 r34_npr_antishortcut", ROOT / "outputs/batch1/leave_c3/r34_npr_antishortcut/eval_summary.json"),
        ("leave_c3", "B7 dn121_natjpeg_ae3", XGEN_DIR / "leave_c3/dn121_natjpeg_ae3/eval_summary.json"),
        ("leave_c3", "B7 dn121_mild_ae3", XGEN_DIR / "leave_c3/dn121_mild_ae3/eval_summary.json"),
        ("leave_c3", "B7 seresnext50_mild_ae3", XGEN_DIR / "leave_c3/seresnext50_mild_ae3/eval_summary.json"),
        ("leave_c2", "B1 r34_clean", ROOT / "outputs/batch1/leave_c2/r34_clean/eval_summary.json"),
        ("leave_c2", "B1 r34_npr_antishortcut", ROOT / "outputs/batch1/leave_c2/r34_npr_antishortcut/eval_summary.json"),
        ("leave_c2", "B7 seresnext50_mild_ae3", XGEN_DIR / "leave_c2/seresnext50_mild_ae3/eval_summary.json"),
        ("leave_c2", "B7 r50_rgb_mild_ae3", XGEN_DIR / "leave_c2/r50_rgb_mild_ae3/eval_summary.json"),
    ]
    for sp, tag, p in xgen_rows:
        if not p.exists():
            lines.append(f"| {sp} | {tag} | MISSING | - | - | - | - |")
            continue
        es = json.loads(p.read_text(encoding="utf-8"))
        summary["xgen"][f"{sp}/{tag}"] = es
        lines.append(
            f"| {sp} | {tag} | {es['model']} / {es['aug']} | "
            f"{es['results']['clean']['bal_acc']:.4f} | {es['results']['clean']['auroc']:.4f} | "
            f"{es['results']['jpeg60']['bal_acc']:.4f} | {es['results']['resize75_q60']['bal_acc']:.4f} |"
        )

    # 4. 11-family pairwise test-logit correlation matrix + GMM tightness
    ref_ids = None
    z_dict = {}
    for key, _, _, _, _, _, fn in FAMILIES_11:
        ids, z = load_test_logits(fn)
        if ref_ids is None:
            ref_ids = ids
        else:
            assert ids == ref_ids, f"ID mismatch in {fn}"
        z_dict[key] = z

    keys = [x[0] for x in FAMILIES_11]
    mat = np.zeros((len(keys), len(keys)))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            mat[i, j] = float(np.corrcoef(z_dict[a], z_dict[b])[0, 1])
    summary["corr_11fam"] = {"names": keys, "matrix": np.round(mat, 4).tolist()}

    lines.extend([
        "",
        "## 4. 11-Family (5-Fold Each) Pairwise Test-Logit Correlation (`ltta2`) & Real-Peak Tightness",
        "",
        "| | " + " | ".join(keys) + " |",
        "| --- | " + " | ".join([":---:"] * len(keys)) + " |",
    ])
    for i, a in enumerate(keys):
        row = " | ".join(f"{mat[i, j]:.3f}" for j in range(len(keys)))
        lines.append(f"| **{a}** | {row} |")

    lines.extend([
        "",
        "| Family | GMM mu0 | s0 | pi0 | mu1 | s1 | pi1 | Sep `(mu1-mu0)/s0` |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for k in keys:
        g = fit_gmm_1d_np(z_dict[k])
        summary["gmm_tightness"][k] = {kk: round(vv, 4) for kk, vv in g.items()}
        lines.append(f"| **{k}** | {g['mu0']:+.3f} | {g['s0']:.3f} | {g['pi0']:.3f} | {g['mu1']:+.3f} | {g['s1']:.3f} | {g['pi1']:.3f} | **{g['sep']:.1f}σ** |")

    lines.extend(per_fold_lines)
    md = "\n".join(lines) + "\n"
    (OUT_DIR / "batch7_summary.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "batch7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)
    print(f"Saved {OUT_DIR / 'batch7_summary.md'} and {OUT_DIR / 'batch7_summary.json'}")


if __name__ == "__main__":
    main()
