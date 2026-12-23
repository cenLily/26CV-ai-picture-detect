"""Generate training curves, ablation/LB progression, and grand ensemble calibration plots."""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/datadrive1/v-xyan/CV-final")
OUT_FIG = ROOT / "outputs" / "figures"
SUB_DIR = ROOT / "outputs" / "submissions"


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


def plot_training_curves():
    runs = [
        ("r34_clean (B1)", ROOT / "outputs/batch1/fold0/r34_clean/history.csv", "#7f7f7f", "--"),
        ("r34_npr_antishortcut (B1)", ROOT / "outputs/batch1/fold0/r34_npr_antishortcut/history.csv", "#bcbd22", "-."),
        ("r34_npr_natjpeg_ae (B2)", ROOT / "outputs/batch2_native/fold0/r34_npr_natjpeg_ae/history.csv", "#1f77b4", "-"),
        ("r50_l2_npr_srm_ae3 (B3)", ROOT / "outputs/batch3/fold0/r50_l2_npr_srm_ae3/history.csv", "#ff7f0e", "-"),
        ("r50_l3_npr_srm_ae3 (B4)", ROOT / "outputs/batch4/fold0/r50_l3_npr_srm_ae3/history.csv", "#2ca02c", "-"),
        ("densenet121_npr_srm_ae3 (B4)", ROOT / "outputs/batch4/fold0/densenet121_npr_srm_ae3/history.csv", "#d62728", "-"),
        ("patch16_r18_npr_srm_ae3 (B4)", ROOT / "outputs/batch4/fold0/patch16_r18_npr_srm_ae3/history.csv", "#9467bd", "-"),
        ("freq_ycbcr_ae3 (B4)", ROOT / "outputs/batch4/fold0/freq_ycbcr_ae3/history.csv", "#17becf", ":"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), facecolor="white")
    for label, path, color, ls in runs:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        ep = df["epoch"].to_numpy()
        axes[0].plot(ep, df["train_loss"], label=label, color=color, ls=ls, lw=1.7)
        axes[1].plot(ep, df["val_bal_acc"] * 100.0, label=label, color=color, ls=ls, lw=1.7)
        axes[2].plot(ep, df["val_auroc"], label=label, color=color, ls=ls, lw=1.7)

    axes[0].set_title("Training Loss (fold0)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BCE Loss (smooth=0.05)")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Balanced Accuracy (%)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Balanced Accuracy (%)")
    axes[1].set_ylim(75, 100); axes[1].grid(alpha=0.3)

    axes[2].set_title("Validation AUROC", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("AUROC")
    axes[2].set_ylim(0.92, 1.001); axes[2].grid(alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Training Dynamics Across From-Scratch Architectures (Fold 0, 4× A100 bf16)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    out = OUT_FIG / "training_curves.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size/1024:.1f} KB)")


def plot_ablation_progression():
    items = [
        ("R34\nclean", ROOT / "outputs/batch1/fold0/r34_clean/eval_summary.json"),
        ("R34+NPR\nheavy aug", ROOT / "outputs/batch1/fold0/r34_npr_antishortcut/eval_summary.json"),
        ("R34\nnatjpeg", ROOT / "outputs/batch2_native/fold0/r34_natjpeg/eval_summary.json"),
        ("R34+NPR\nnatjpeg", ROOT / "outputs/batch2_native/fold0/r34_npr_natjpeg/eval_summary.json"),
        ("R34+NPR\n+2AE", ROOT / "outputs/batch2_native/fold0/r34_npr_natjpeg_ae/eval_summary.json"),
        ("R50-L2\n+SRM+3AE", ROOT / "outputs/batch3/fold0/r50_l2_npr_srm_ae3/eval_summary.json"),
        ("R50-L3\n+SRM+3AE", ROOT / "outputs/batch4/fold0/r50_l3_npr_srm_ae3/eval_summary.json"),
        ("Dense121\n+SRM+3AE", ROOT / "outputs/batch4/fold0/densenet121_npr_srm_ae3/eval_summary.json"),
        ("Patch16\nR18+3AE", ROOT / "outputs/batch4/fold0/patch16_r18_npr_srm_ae3/eval_summary.json"),
        ("Freq\nYCbCr", ROOT / "outputs/batch4/fold0/freq_ycbcr_ae3/eval_summary.json"),
    ]
    labels, clean, q60, res = [], [], [], []
    for name, p in items:
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        labels.append(name)
        clean.append(d["results"]["clean"]["bal_acc"] * 100.0)
        q60.append(d["results"]["jpeg60"]["bal_acc"] * 100.0)
        res.append(d["results"]["resize75_q60"]["bal_acc"] * 100.0)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]}, facecolor="white")
    x = np.arange(len(labels))
    w = 0.26
    axes[0].bar(x - w, clean, w, label="Clean", color="#1f77b4")
    axes[0].bar(x, q60, w, label="JPEG Q60", color="#ff7f0e")
    axes[0].bar(x + w, res, w, label="Resize 75% + Q60", color="#2ca02c")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8.0)
    axes[0].set_ylim(55, 102); axes[0].set_ylabel("Balanced Accuracy (%)")
    axes[0].set_title("Fold 0 Clean & Robustness Ablation Progression", fontsize=11.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=9)

    lb = [
        ("Old V4", 59.6, "#9e9e9e"),
        ("Old V5", 59.8, "#9e9e9e"),
        ("B1 NPR\nheavy", 65.0, "#bcbd22"),
        ("B2 R34\n+2AE", 66.3, "#6baed6"),
        ("B3 Ens\nt=0.50", 68.9, "#fd8d3c"),
        ("B2 R50\n+2AE", 70.3, "#2171b5"),
        ("B3 Top500\nprior", 73.8, "#74c476"),
        ("Old V3\n(3-seed)", 74.1, "#555555"),
        ("B3 Otsu\n(fold0)", 75.9, "#d62728"),
    ]
    bx = np.arange(len(lb))
    bars = axes[1].bar(bx, [v[1] for v in lb], color=[v[2] for v in lb], width=0.68)
    for rect, (_, val, _) in zip(bars, lb):
        axes[1].text(rect.get_x() + rect.get_width() / 2, val + 0.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[1].set_xticks(bx); axes[1].set_xticklabels([v[0] for v in lb], fontsize=7.8)
    axes[1].set_ylim(54, 81); axes[1].set_ylabel("Kaggle Public LB (%)")
    axes[1].set_title("Kaggle Public Leaderboard Progression", fontsize=11.5, fontweight="bold")
    axes[1].axhline(74.1, color="#555555", ls="--", lw=1, alpha=0.6)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = OUT_FIG / "ablation_progression.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size/1024:.1f} KB)")


def plot_grand_calibration():
    def load_p(fn):
        return pd.read_csv(SUB_DIR / fn)["prob"].to_numpy(dtype=np.float64)

    req = [
        "b4_densenet121.probs.csv",
        "b4_freq_ycbcr.probs.csv",
        "b4_patch16_r18.probs.csv",
        "b4_r50_l3_srm.probs.csv",
        "b3_r50_l2_srm_ae3.probs.csv",
        "b3_r50_full_npr_ae3.probs.csv",
    ]
    if not all((SUB_DIR / f).exists() for f in req):
        print("Skipping grand_ensemble_calibration.png (missing probs CSVs)")
        return

    z_dn = to_logit(load_p("b4_densenet121.probs.csv"))
    z_fq = to_logit(load_p("b4_freq_ycbcr.probs.csv"))
    z_pt = to_logit(load_p("b4_patch16_r18.probs.csv"))
    z_r50 = (to_logit(load_p("b3_r50_l2_srm_ae3.probs.csv")) + to_logit(load_p("b4_r50_l3_srm.probs.csv")) + to_logit(load_p("b3_r50_full_npr_ae3.probs.csv"))) / 3.0

    names = ["DenseNet121", "Freq-YCbCr", "Patch16-R18", "ResNet50-MS"]
    corr = np.corrcoef(np.stack([z_dn, z_fq, z_pt, z_r50], axis=0))
    z_grand4 = (z_dn + z_fq + z_pt + z_r50) / 4.0
    thr = otsu_threshold(z_grand4)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), facecolor="white")
    im = axes[0].imshow(corr, cmap="YlGnBu", vmin=0.5, vmax=1.0)
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(names, rotation=15, fontsize=9)
    axes[0].set_yticks(range(4)); axes[0].set_yticklabels(names, fontsize=9)
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f"{corr[i, j]:.3f}", ha="center", va="center",
                         color=("white" if corr[i, j] > 0.8 else "black"), fontsize=10, fontweight="bold")
    axes[0].set_title("4-Family Pairwise Logit Correlation (test.zip)", fontsize=11.5, fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    bins = np.linspace(-5.0, 5.0, 26)
    axes[1].hist(z_grand4, bins=bins, color="#3b6ea5", alpha=0.82, edgecolor="white")
    axes[1].axvline(0.0, color="#555555", ls="--", lw=1.6, label=f"Default thr=0.0 (p=0.50, fake={(z_grand4>=0).sum()})")
    axes[1].axvline(thr, color="#d62728", ls="-", lw=2.2, label=f"Otsu thr={thr:.2f} (p={1/(1+math.exp(-thr)):.3f}, fake={(z_grand4>=thr).sum()})")
    axes[1].set_title("Grand 4-Family Mean-Logit Distribution (n=1,000)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Ensemble Mean Logit"); axes[1].set_ylabel("Image Count")
    axes[1].legend(fontsize=9); axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = OUT_FIG / "grand_ensemble_calibration.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size/1024:.1f} KB)")


def main():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plot_training_curves()
    plot_ablation_progression()
    plot_grand_calibration()


if __name__ == "__main__":
    main()
