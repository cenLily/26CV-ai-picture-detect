"""Summarize Batch 5 (5-Fold CV for 4 winning spatial architectures = 20 models) and compute 8,000-image OOF ensemble."""

import os
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[2]))
OUT_DIR = ROOT / "outputs" / "batch5"

FAMILIES = [
    ("patch16_r18_npr_srm", "Patch16-R18 (NPR+SRM)", ROOT / "outputs" / "batch4" / "fold0" / "patch16_r18_npr_srm_ae3"),
    ("resnet50_l2_npr_srm", "ResNet50-L2 (NPR+SRM)", ROOT / "outputs" / "batch3" / "fold0" / "r50_l2_npr_srm_ae3"),
    ("resnet50_l3_npr_srm", "ResNet50-L3 (NPR+SRM)", ROOT / "outputs" / "batch4" / "fold0" / "r50_l3_npr_srm_ae3"),
    ("densenet121_npr_srm", "DenseNet121 (NPR+SRM)", ROOT / "outputs" / "batch4" / "fold0" / "densenet121_npr_srm_ae3"),
]
CONDS = ("clean", "jpeg60", "resize75_q60")


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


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
    summary_json = {"families": {}, "oof_families": {}, "oof_ensemble": {}}
    lines = [
        "# Batch 5 Summary: Full 5-Fold Cross-Validation (4 Winning Spatial Architectures = 20 Models)",
        "",
        "All folds trained from scratch (`weights=None`) with `native_jpeg`, EMA `0.995`, 45 epochs, and **leakage-free** 3-AE hard-negative pools (each fold strictly excludes AE reconstructions of its own validation Real images).",
        "",
        "## 1. 5-Fold Mean ± Std (Validation Metrics)",
        "",
        "| Family | Clean Acc | Clean Bal | Clean AUROC | JPEG Q60 Bal | Res75+Q60 Bal |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ]

    per_fold_lines = [
        "",
        "## 2. Per-Fold Breakdown",
        "",
        "| Family | Fold | Best Ep | Clean Acc | Clean Bal | Clean AUROC | Q60 Bal | Res75+Q60 Bal | Sec |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    oof_dfs = {}
    for key, label, f0_dir in FAMILIES:
        fold_dirs = [f0_dir] + [OUT_DIR / f"fold{f}" / key for f in (1, 2, 3, 4)]
        vals = {c: {"acc": [], "bal": [], "auc": []} for c in CONDS}
        pred_parts = []
        fold_records = []

        for f_idx, d in enumerate(fold_dirs):
            es = json.loads((d / "eval_summary.json").read_text(encoding="utf-8"))
            for c in CONDS:
                r = es["results"][c]
                vals[c]["acc"].append(r["acc"])
                vals[c]["bal"].append(r["bal_acc"])
                vals[c]["auc"].append(r["auroc"])
            per_fold_lines.append(
                f"| {label} | F{f_idx} | {es['best_epoch']} | "
                f"{es['results']['clean']['acc']:.4f} | {es['results']['clean']['bal_acc']:.4f} | "
                f"{es['results']['clean']['auroc']:.4f} | {es['results']['jpeg60']['bal_acc']:.4f} | "
                f"{es['results']['resize75_q60']['bal_acc']:.4f} | {es['total_sec']:.0f} |"
            )
            fold_records.append(es)
            vp = pd.read_csv(d / "val_preds.csv")
            vp["fold"] = f_idx
            pred_parts.append(vp)

        def ms(arr):
            return f"{np.mean(arr):.4f} ± {np.std(arr, ddof=1):.4f}"

        lines.append(
            f"| {label} | {ms(vals['clean']['acc'])} | {ms(vals['clean']['bal'])} | "
            f"{ms(vals['clean']['auc'])} | {ms(vals['jpeg60']['bal'])} | {ms(vals['resize75_q60']['bal'])} |"
        )
        summary_json["families"][key] = {
            "label": label,
            "mean_std": {
                c: {
                    m: {"mean": round(float(np.mean(vals[c][m])), 4), "std": round(float(np.std(vals[c][m], ddof=1)), 4)}
                    for m in ("acc", "bal", "auc")
                }
                for c in CONDS
            },
            "folds": fold_records,
        }

        full_vp = pd.concat(pred_parts, ignore_index=True)
        oof_dfs[key] = full_vp

    lines.append("")
    lines.append("## 3. 8,000-Image Out-Of-Fold (OOF) Metrics & 4-Family Ensemble")
    lines.append("")
    lines.append("| Model / Ensemble | Condition | N | Acc | Bal Acc | AUROC | Fake Recall | Real Spec |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for key, label, _ in FAMILIES:
        summary_json["oof_families"][key] = {}
        df_k = oof_dfs[key]
        for c in CONDS:
            sub = df_k[df_k["condition"] == c].sort_values("image_id").reset_index(drop=True)
            assert len(sub) == 8000 and sub["image_id"].nunique() == 8000, f"Bad OOF count for {key}/{c}: {len(sub)}"
            m = metrics_from_probs(sub["label"].to_numpy(), sub["prob"].to_numpy())
            summary_json["oof_families"][key][c] = m
            lines.append(
                f"| {label} | {c} | {m['n']} | {m['acc']:.4f} | {m['bal_acc']:.4f} | "
                f"{m['auroc']:.4f} | {m['fake_recall']:.4f} | {m['real_spec']:.4f} |"
            )

    # 4-family equal-weight logit-mean OOF ensemble
    for c in CONDS:
        ref = oof_dfs[FAMILIES[0][0]]
        ref = ref[ref["condition"] == c].sort_values("image_id").reset_index(drop=True)
        ids = ref["image_id"].to_numpy()
        labels = ref["label"].to_numpy()
        z_sum = np.zeros(len(ref), dtype=np.float64)
        for key, _, _ in FAMILIES:
            sub = oof_dfs[key]
            sub = sub[sub["condition"] == c].sort_values("image_id").reset_index(drop=True)
            assert np.array_equal(ids, sub["image_id"].to_numpy()), f"ID mismatch {key}/{c}"
            assert np.array_equal(labels, sub["label"].to_numpy()), f"Label mismatch {key}/{c}"
            z_sum += to_logit(sub["prob"].to_numpy())
        z_mean = z_sum / len(FAMILIES)
        probs_ens = 1.0 / (1.0 + np.exp(-z_mean))
        m = metrics_from_probs(labels, probs_ens)
        summary_json["oof_ensemble"][c] = m
        lines.append(
            f"| **4-Family OOF Logit-Mean** | {c} | {m['n']} | **{m['acc']:.4f}** | **{m['bal_acc']:.4f}** | "
            f"**{m['auroc']:.4f}** | {m['fake_recall']:.4f} | {m['real_spec']:.4f} |"
        )

    lines.extend(per_fold_lines)
    md_text = "\n".join(lines) + "\n"
    (OUT_DIR / "batch5_summary.md").write_text(md_text, encoding="utf-8")
    (OUT_DIR / "batch5_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(md_text)
    print(f"Saved {OUT_DIR / 'batch5_summary.md'} and {OUT_DIR / 'batch5_summary.json'}")


if __name__ == "__main__":
    main()
