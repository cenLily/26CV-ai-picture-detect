"""Final Batch 6 Summary: All 8 Full 5-Fold Families (40 Models) + OOF Ensembles + 8-Family Test-Logit Correlation."""

import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = ROOT / "outputs" / "batch6"
SUB_DIR = ROOT / "outputs" / "submissions"
CONDS = ("clean", "jpeg60", "resize75_q60")

# (short_key, label, aug, f0_dir, f1_4_root, exp_name_f1_4, test_probs_csv)
FAMILIES_8 = [
    ("pt16", "Patch16-R18 (native_jpeg)", "native_jpeg",
     ROOT / "outputs/batch4/fold0/patch16_r18_npr_srm_ae3", ROOT / "outputs/batch5", "patch16_r18_npr_srm", "b6_5fold_patch16_ltta2.probs.csv"),
    ("l2", "ResNet50-L2 (native_jpeg)", "native_jpeg",
     ROOT / "outputs/batch3/fold0/r50_l2_npr_srm_ae3", ROOT / "outputs/batch5", "resnet50_l2_npr_srm", "b6_5fold_r50_l2_ltta2.probs.csv"),
    ("l3", "ResNet50-L3 (native_jpeg)", "native_jpeg",
     ROOT / "outputs/batch4/fold0/r50_l3_npr_srm_ae3", ROOT / "outputs/batch5", "resnet50_l3_npr_srm", "b6_5fold_r50_l3_ltta2.probs.csv"),
    ("l4", "ResNet50-Full (native_jpeg)", "native_jpeg",
     ROOT / "outputs/batch3/fold0/r50_full_npr_ae3", ROOT / "outputs/batch6", "resnet50_npr", "b6_5fold_r50_full_ltta2.probs.csv"),
    ("dn", "DenseNet121 (native_jpeg)", "native_jpeg",
     ROOT / "outputs/batch4/fold0/densenet121_npr_srm_ae3", ROOT / "outputs/batch5", "densenet121_npr_srm", "b6_5fold_densenet121_ltta2.probs.csv"),
    ("rgb", "ResNet50-RGB (native_mild)", "native_mild",
     ROOT / "outputs/batch6/fold0/r50_rgb_mild_ae3", ROOT / "outputs/batch6", "r50_rgb_mild_ae3", "b6_5fold_r50_rgb_mild_ltta2.probs.csv"),
    ("serx", "SEResNeXt50 (native_mild)", "native_mild",
     ROOT / "outputs/batch6/fold0/seresnext50_npr_srm_mild_ae3", ROOT / "outputs/batch6", "seresnext50_npr_srm_mild_ae3", "b6_5fold_seresnext50_mild_ltta2.probs.csv"),
    ("mdn", "DenseNet121 (native_mild)", "native_mild",
     ROOT / "outputs/batch6/fold0/densenet121_npr_srm_mild_ae3", ROOT / "outputs/batch6", "densenet121_npr_srm_mild_ae3", "b6_5fold_densenet121_mild_ltta2.probs.csv"),
]


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def load_test_logits(fname: str):
    df = pd.read_csv(SUB_DIR / fname)
    ids = df["image_id"].tolist()
    z = df["logit"].to_numpy(dtype=np.float64) if "logit" in df.columns else to_logit(df["prob"].to_numpy(dtype=np.float64))
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    return ids, z, p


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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"families_mean_std": {}, "per_fold": {}, "oof_families": {}, "oof_ensembles": {}, "corr_8fam": {}}
    lines = [
        "# Batch 6 Final Summary: 8 Full 5-Fold Families (40 Models) — Grand Heterogeneous Ensemble",
        "",
        "All 40 models trained 100% from scratch (`weights=None`) with EMA `0.995`, 45 epochs, and **strictly leakage-free** 3-AE hard-negative pools (each fold excludes AE reconstructions of its own validation Real images).",
        "",
        "## 1. 5-Fold Mean ± Std (All 8 Spatial Families)",
        "",
        "| Family | Aug | Clean Bal | Clean AUROC | JPEG Q60 Bal | Res75+Q60 Bal |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ]

    per_fold_lines = [
        "",
        "## 4. Wave 6C Per-Fold Breakdown (New `native_mild` 5-Fold Families)",
        "",
        "| Family | Fold | Best Ep | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal | Sec |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    oof_dfs = {}
    for key, label, aug, f0_dir, f14_root, exp14, _ in FAMILIES_8:
        fold_dirs = [f0_dir] + [f14_root / f"fold{f}" / exp14 for f in (1, 2, 3, 4)]
        vals = {c: {"bal": [], "auc": []} for c in CONDS}
        parts = []
        fold_recs = []
        for f_idx, d in enumerate(fold_dirs):
            es = json.loads((d / "eval_summary.json").read_text(encoding="utf-8"))
            for c in CONDS:
                vals[c]["bal"].append(es["results"][c]["bal_acc"])
                vals[c]["auc"].append(es["results"][c]["auroc"])
            fold_recs.append(es)
            if key in ("rgb", "serx", "mdn"):
                per_fold_lines.append(
                    f"| {label} | F{f_idx} | {es['best_epoch']} | {es['results']['clean']['bal_acc']:.4f} | "
                    f"{es['results']['clean']['auroc']:.4f} | {es['results']['jpeg60']['bal_acc']:.4f} | "
                    f"{es['results']['resize75_q60']['bal_acc']:.4f} | {es['total_sec']:.0f} |"
                )
            vp = pd.read_csv(d / "val_preds.csv")
            vp["fold"] = f_idx
            parts.append(vp)
        oof_dfs[key] = pd.concat(parts, ignore_index=True)

        def ms(a):
            return f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"

        lines.append(f"| {label} | {aug} | {ms(vals['clean']['bal'])} | {ms(vals['clean']['auc'])} | {ms(vals['jpeg60']['bal'])} | {ms(vals['resize75_q60']['bal'])} |")
        summary["families_mean_std"][key] = {
            c: {m: {"mean": round(float(np.mean(vals[c][m])), 4), "std": round(float(np.std(vals[c][m], ddof=1)), 4)} for m in ("bal", "auc")}
            for c in CONDS
        }
        if key in ("rgb", "serx", "mdn"):
            summary["per_fold"][key] = fold_recs

    # 2. 8,000-image OOF table
    lines.extend([
        "",
        "## 2. 8,000-Image Out-Of-Fold (OOF) Metrics & Grand Heterogeneous Ensembles",
        "",
        "| Model / Ensemble | Condition | N | Acc | Bal | AUROC | Fake Recall | Real Spec |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for key, label in [("rgb", "ResNet50-RGB (mild, 5F OOF)"), ("serx", "SEResNeXt50 (mild, 5F OOF)"), ("mdn", "DenseNet121 (mild, 5F OOF)")]:
        summary["oof_families"][key] = {}
        for c in CONDS:
            sub = oof_dfs[key][oof_dfs[key]["condition"] == c].sort_values("image_id").reset_index(drop=True)
            assert len(sub) == 8000 and sub["image_id"].nunique() == 8000
            m = metrics_from_probs(sub["label"].to_numpy(), sub["prob"].to_numpy())
            summary["oof_families"][key][c] = m
            lines.append(f"| {label} | {c} | {m['n']} | {m['acc']:.4f} | {m['bal_acc']:.4f} | {m['auroc']:.4f} | {m['fake_recall']:.4f} | {m['real_spec']:.4f} |")

    ens_specs = [
        ("15-Model Mild-Only OOF", {"rgb": 1/3, "serx": 1/3, "mdn": 1/3}),
        ("35-Model NPR+SRM+Mild OOF", {"dn": 0.125, "mdn": 0.125, "pt16": 0.25, "l2": 0.25/3, "l3": 0.25/3, "l4": 0.25/3, "serx": 0.25}),
        ("40-Model Grand Heterogeneous OOF", {"dn": 0.10, "mdn": 0.10, "pt16": 0.20, "l2": 0.20/3, "l3": 0.20/3, "l4": 0.20/3, "serx": 0.20, "rgb": 0.20}),
    ]
    for ens_name, weights in ens_specs:
        summary["oof_ensembles"][ens_name] = {}
        for c in CONDS:
            ref = oof_dfs["pt16"][oof_dfs["pt16"]["condition"] == c].sort_values("image_id").reset_index(drop=True)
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

    # 3. 8-family pairwise test-logit correlation matrix (ltta2)
    ref_ids = None
    z_dict = {}
    for key, _, _, _, _, _, fn in FAMILIES_8:
        ids, z, _ = load_test_logits(fn)
        if ref_ids is None:
            ref_ids = ids
        else:
            assert ids == ref_ids, f"ID mismatch in {fn}"
        z_dict[key] = z

    keys = [x[0] for x in FAMILIES_8]
    mat = np.zeros((len(keys), len(keys)))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            mat[i, j] = float(np.corrcoef(z_dict[a], z_dict[b])[0, 1])
    summary["corr_8fam"] = {"names": keys, "matrix": np.round(mat, 4).tolist()}

    lines.extend([
        "",
        "## 3. 8-Family (5-Fold Each) Pairwise Test-Logit Correlation (`ltta2`)",
        "",
        "| | " + " | ".join(keys) + " |",
        "| --- | " + " | ".join([":---:"] * len(keys)) + " |",
    ])
    for i, a in enumerate(keys):
        row = " | ".join(f"{mat[i, j]:.3f}" for j in range(len(keys)))
        lines.append(f"| **{a}** | {row} |")

    lines.extend(per_fold_lines)
    md = "\n".join(lines) + "\n"
    (OUT_DIR / "batch6_final_summary.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "batch6_final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)
    print(f"Saved {OUT_DIR / 'batch6_final_summary.md'} and {OUT_DIR / 'batch6_final_summary.json'}")


if __name__ == "__main__":
    main()
