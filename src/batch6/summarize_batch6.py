"""Summarize Batch 6 Phase 1 (Wave 6A 5-fold ResNet50-Full + 25-model OOF + Wave 6B native_mild + 9-family correlation)."""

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

FAMILIES_5 = [
    ("patch16_r18_npr_srm", "Patch16-R18 (L-MIL)", ROOT / "outputs" / "batch4" / "fold0" / "patch16_r18_npr_srm_ae3", ROOT / "outputs" / "batch5"),
    ("resnet50_l2_npr_srm", "ResNet50-L2 (Local)", ROOT / "outputs" / "batch3" / "fold0" / "r50_l2_npr_srm_ae3", ROOT / "outputs" / "batch5"),
    ("resnet50_l3_npr_srm", "ResNet50-L3 (Mid)", ROOT / "outputs" / "batch4" / "fold0" / "r50_l3_npr_srm_ae3", ROOT / "outputs" / "batch5"),
    ("resnet50_npr", "ResNet50-Full (Global)", ROOT / "outputs" / "batch3" / "fold0" / "r50_full_npr_ae3", ROOT / "outputs" / "batch6"),
    ("densenet121_npr_srm", "DenseNet121 (Dense)", ROOT / "outputs" / "batch4" / "fold0" / "densenet121_npr_srm_ae3", ROOT / "outputs" / "batch5"),
]

WAVE6B = [
    ("r50_rgb_mild_ae3", "R50-RGB (mild)"),
    ("convnext_s1_npr_srm_mild_ae3", "ConvNeXt-S1 (mild)"),
    ("seresnext50_npr_srm_mild_ae3", "SEResNeXt50 (mild)"),
    ("densenet121_npr_srm_mild_ae3", "DenseNet121 (mild)"),
]

TEST_MODELS_9 = [
    ("b5_pt16", "b6_5fold_patch16_ltta2.probs.csv"),
    ("b5_l2", "b6_5fold_r50_l2_ltta2.probs.csv"),
    ("b5_l3", "b6_5fold_r50_l3_ltta2.probs.csv"),
    ("b6_l4", "b6_5fold_r50_full_ltta2.probs.csv"),
    ("b5_dn", "b6_5fold_densenet121_ltta2.probs.csv"),
    ("m_rgb", "b6_f0_r50_rgb_mild.probs.csv"),
    ("m_cnxt", "b6_f0_convnext_s1_mild.probs.csv"),
    ("m_serx", "b6_f0_seresnext50_mild.probs.csv"),
    ("m_dn", "b6_f0_densenet121_mild.probs.csv"),
]


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def load_test_logits(fname: str):
    df = pd.read_csv(SUB_DIR / fname)
    ids = df["image_id"].tolist()
    if "logit" in df.columns:
        z = df["logit"].to_numpy(dtype=np.float64)
    else:
        z = to_logit(df["prob"].to_numpy(dtype=np.float64))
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
    lines = ["# Batch 6 Phase 1 Summary (Wave 6A + Wave 6B)", ""]
    summary = {"wave6a_r50_full": {}, "oof_25model": {}, "wave6b_fold0": {}, "corr_9fam": {}, "deepreal_stats": {}}

    # 1. Wave 6A: ResNet50-Full 5-fold + 25-model OOF
    lines.append("## 1. Wave 6A: 5-Fold Global-RF `resnet50_npr` & 25-Model OOF")
    lines.append("")
    lines.append("| Fold | Best Ep | Clean Acc | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal | Sec |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    r50_full_f0 = FAMILIES_5[3][2]
    r50_full_dirs = [r50_full_f0] + [OUT_DIR / f"fold{f}" / "resnet50_npr" for f in (1, 2, 3, 4)]
    r50_full_records = []
    for f_idx, d in enumerate(r50_full_dirs):
        es = json.loads((d / "eval_summary.json").read_text(encoding="utf-8"))
        r50_full_records.append(es)
        lines.append(
            f"| F{f_idx} | {es['best_epoch']} | {es['results']['clean']['acc']:.4f} | "
            f"{es['results']['clean']['bal_acc']:.4f} | {es['results']['clean']['auroc']:.4f} | "
            f"{es['results']['jpeg60']['bal_acc']:.4f} | {es['results']['resize75_q60']['bal_acc']:.4f} | {es['total_sec']:.0f} |"
        )
    summary["wave6a_r50_full"]["folds"] = r50_full_records

    # Mean ± Std across 5 families
    lines.append("")
    lines.append("### 5-Fold Mean ± Std (All 5 Spatial Families)")
    lines.append("")
    lines.append("| Family | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal |")
    lines.append("| --- | :---: | :---: | :---: | :---: |")
    oof_dfs = {}
    for key, label, f0_dir, b_root in FAMILIES_5:
        fold_dirs = [f0_dir] + [b_root / f"fold{f}" / key for f in (1, 2, 3, 4)]
        vals = {c: {"bal": [], "auc": []} for c in CONDS}
        parts = []
        for f_idx, d in enumerate(fold_dirs):
            es = json.loads((d / "eval_summary.json").read_text(encoding="utf-8"))
            for c in CONDS:
                vals[c]["bal"].append(es["results"][c]["bal_acc"])
                vals[c]["auc"].append(es["results"][c]["auroc"])
            vp = pd.read_csv(d / "val_preds.csv")
            vp["fold"] = f_idx
            parts.append(vp)
        oof_dfs[key] = pd.concat(parts, ignore_index=True)

        def ms(a):
            return f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"

        lines.append(f"| {label} | {ms(vals['clean']['bal'])} | {ms(vals['clean']['auc'])} | {ms(vals['jpeg60']['bal'])} | {ms(vals['resize75_q60']['bal'])} |")

    # 8,000-image OOF table
    lines.append("")
    lines.append("### 8,000-Image Out-Of-Fold (OOF) Ensemble Comparison")
    lines.append("")
    lines.append("| Model / Ensemble | Condition | Acc | Bal | AUROC | Fake Recall | Real Spec |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for key, label, _, _ in FAMILIES_5:
        if key == "resnet50_npr":
            for c in CONDS:
                sub = oof_dfs[key][oof_dfs[key]["condition"] == c].sort_values("image_id").reset_index(drop=True)
                assert len(sub) == 8000 and sub["image_id"].nunique() == 8000
                m = metrics_from_probs(sub["label"].to_numpy(), sub["prob"].to_numpy())
                summary["oof_25model"][f"r50_full_{c}"] = m
                lines.append(f"| {label} (5F OOF) | {c} | {m['acc']:.4f} | {m['bal_acc']:.4f} | {m['auroc']:.4f} | {m['fake_recall']:.4f} | {m['real_spec']:.4f} |")

    for ens_name, weights in [
        ("25-Model OOF (Eq-5)", {"patch16_r18_npr_srm": 0.2, "resnet50_l2_npr_srm": 0.2, "resnet50_l3_npr_srm": 0.2, "resnet50_npr": 0.2, "densenet121_npr_srm": 0.2}),
        ("25-Model OOF (3-Fam: 1/3 DN+PT+MS)", {"patch16_r18_npr_srm": 1/3, "resnet50_l2_npr_srm": 1/9, "resnet50_l3_npr_srm": 1/9, "resnet50_npr": 1/9, "densenet121_npr_srm": 1/3}),
    ]:
        summary["oof_25model"][ens_name] = {}
        for c in CONDS:
            ref = oof_dfs["patch16_r18_npr_srm"]
            ref = ref[ref["condition"] == c].sort_values("image_id").reset_index(drop=True)
            ids = ref["image_id"].to_numpy()
            labels = ref["label"].to_numpy()
            z_ens = np.zeros(len(ref), dtype=np.float64)
            for k, w in weights.items():
                sub = oof_dfs[k][oof_dfs[k]["condition"] == c].sort_values("image_id").reset_index(drop=True)
                assert np.array_equal(ids, sub["image_id"].to_numpy())
                z_ens += w * to_logit(sub["prob"].to_numpy())
            p_ens = 1.0 / (1.0 + np.exp(-np.clip(z_ens, -40.0, 40.0)))
            m = metrics_from_probs(labels, p_ens)
            summary["oof_25model"][ens_name][c] = m
            lines.append(f"| **{ens_name}** | {c} | **{m['acc']:.4f}** | **{m['bal_acc']:.4f}** | **{m['auroc']:.4f}** | {m['fake_recall']:.4f} | {m['real_spec']:.4f} |")

    # 2. Wave 6B: 4 Orthogonal native_mild Families on fold0
    lines.append("")
    lines.append("## 2. Wave 6B: `native_mild` Orthogonal Families (`fold0`)")
    lines.append("")
    lines.append("| Exp | Model | Best Ep | Params | Clean Bal | Clean AUC | Q60 Bal | Res75+Q60 Bal | Sec |")
    lines.append("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    dn_b4 = json.loads((ROOT / "outputs" / "batch4" / "fold0" / "densenet121_npr_srm_ae3" / "eval_summary.json").read_text(encoding="utf-8"))
    lines.append(
        f"| *Ref: B4 dn121 (`native_jpeg`)* | densenet121_npr_srm | {dn_b4['best_epoch']} | {dn_b4['params_m']:.2f}M | "
        f"{dn_b4['results']['clean']['bal_acc']:.4f} | {dn_b4['results']['clean']['auroc']:.4f} | "
        f"{dn_b4['results']['jpeg60']['bal_acc']:.4f} | {dn_b4['results']['resize75_q60']['bal_acc']:.4f} | {dn_b4['total_sec']:.0f} |"
    )

    for exp_name, label in WAVE6B:
        es = json.loads((OUT_DIR / "fold0" / exp_name / "eval_summary.json").read_text(encoding="utf-8"))
        summary["wave6b_fold0"][exp_name] = es
        lines.append(
            f"| {exp_name} | {es['model']} | {es['best_epoch']} | {es['params_m']:.2f}M | "
            f"{es['results']['clean']['bal_acc']:.4f} | {es['results']['clean']['auroc']:.4f} | "
            f"{es['results']['jpeg60']['bal_acc']:.4f} | {es['results']['resize75_q60']['bal_acc']:.4f} | {es['total_sec']:.0f} |"
        )

    # Per-cluster breakdown for Wave 6B
    lines.append("")
    lines.append("### Wave 6B Fold 0 Per-Cluster Clean Acc / Fake Recall")
    lines.append("")
    lines.append("| Exp | C0 | C1 | C2 | C3 | C4 | C5 |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for exp_name, label in WAVE6B:
        pc = summary["wave6b_fold0"][exp_name]["results"]["clean"]["per_cluster"]
        cells = " | ".join(f"{pc[f'C{i}']['acc']:.3f} / {pc[f'C{i}']['fake_recall']:.3f}" for i in range(6))
        lines.append(f"| {label} | {cells} |")

    # 3. 9-Family Pairwise Test-Logit Correlation Matrix & DeepReal Zone Stats
    ref_ids = None
    z_dict = {}
    p_dict = {}
    for short, fname in TEST_MODELS_9:
        ids, z, p = load_test_logits(fname)
        if ref_ids is None:
            ref_ids = ids
        else:
            assert ids == ref_ids, f"ID mismatch in {fname}"
        z_dict[short] = z
        p_dict[short] = p

    names = [s for s, _ in TEST_MODELS_9]
    mat = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            mat[i, j] = float(np.corrcoef(z_dict[a], z_dict[b])[0, 1])
    summary["corr_9fam"] = {"names": names, "matrix": np.round(mat, 4).tolist()}

    lines.append("")
    lines.append("## 3. 9-Family Pairwise Test-Logit Correlation (`ltta2`)")
    lines.append("")
    lines.append("| | " + " | ".join(names) + " |")
    lines.append("| --- | " + " | ".join([":---:"] * len(names)) + " |")
    for i, a in enumerate(names):
        row = " | ".join(f"{mat[i, j]:.3f}" for j in range(len(names)))
        lines.append(f"| **{a}** | {row} |")

    # Define B5/6A DeepReal zone: 25-model eq5 logit < -2.6
    z25 = (z_dict["b5_pt16"] + z_dict["b5_l2"] + z_dict["b5_l3"] + z_dict["b6_l4"] + z_dict["b5_dn"]) / 5.0
    deep_mask = z25 < -2.6
    hi_mask = z25 >= 0.0
    lines.append("")
    lines.append(f"## 4. Test Quantiles & Activation Inside 25-Model DeepReal Zone (`z25 < -2.6`, n={int(deep_mask.sum())})")
    lines.append("")
    lines.append("| Model | fake@0.5 | q10 | q25 | q50 | q75 | q90 | DeepReal mean z | DeepReal > -1.5 | StrongFake mean z |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for short in names:
        z = z_dict[short]
        p = p_dict[short]
        q = np.quantile(p, [0.1, 0.25, 0.5, 0.75, 0.9])
        dr_mean = float(z[deep_mask].mean())
        dr_cnt = int((z[deep_mask] > -1.5).sum())
        hi_mean = float(z[hi_mask].mean())
        summary["deepreal_stats"][short] = {
            "fake_050": int((p >= 0.5).sum()),
            "dr_mean_z": round(dr_mean, 4),
            "dr_gt_m15": dr_cnt,
            "hi_mean_z": round(hi_mean, 4),
        }
        lines.append(
            f"| {short} | {int((p >= 0.5).sum())} | {q[0]:.3f} | {q[1]:.3f} | {q[2]:.3f} | {q[3]:.3f} | {q[4]:.3f} | "
            f"{dr_mean:+.3f} | {dr_cnt} | {hi_mean:+.3f} |"
        )

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "batch6_summary.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "batch6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)
    print(f"Saved {OUT_DIR / 'batch6_summary.md'} and {OUT_DIR / 'batch6_summary.json'}")


if __name__ == "__main__":
    main()
