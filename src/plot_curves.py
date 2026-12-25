"""Generate final publication-grade training curves, LB/RGB-ratio ablations, and 11-family calibration plots."""

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_FIG = ROOT / "outputs" / "figures"
SUB_DIR = ROOT / "outputs" / "submissions"


def find_sub_file(filename: str) -> Path:
    """Resolve submission file in flat remote layout or batch-grouped local layout."""
    p = SUB_DIR / filename
    if p.exists():
        return p
    for sub in sorted(SUB_DIR.glob("batch*")):
        cand = sub / filename
        if cand.exists():
            return cand
    return p


def load_logits(filename: str) -> np.ndarray:
    df = pd.read_csv(find_sub_file(filename))
    if "logit" in df.columns:
        return df["logit"].to_numpy(dtype=np.float64)
    p = np.clip(df["prob"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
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


def fit_gmm_1d(values: np.ndarray, n_iter: int = 300, var_floor: float = 1e-4):
    """Fit 2-component 1D heteroscedastic GMM with EM (matching calibration_utils.py)."""
    x = np.asarray(values, dtype=np.float64)
    mu0, mu1 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
    v0 = v1 = max(float(np.var(x)) * 0.5, var_floor)
    pi0 = pi1 = 0.5
    for _ in range(n_iter):
        lp0 = np.log(max(pi0, 1e-12)) - 0.5 * (np.log(2.0 * np.pi * v0) + ((x - mu0) ** 2) / v0)
        lp1 = np.log(max(pi1, 1e-12)) - 0.5 * (np.log(2.0 * np.pi * v1) + ((x - mu1) ** 2) / v1)
        m = np.maximum(lp0, lp1)
        r0 = np.exp(lp0 - m)
        r1 = np.exp(lp1 - m)
        denom = r0 + r1
        g0 = r0 / denom
        g1 = r1 / denom
        n0 = float(g0.sum())
        n1 = float(g1.sum())
        new_mu0 = float((g0 * x).sum() / max(n0, 1e-12))
        new_mu1 = float((g1 * x).sum() / max(n1, 1e-12))
        new_v0 = max(float((g0 * (x - new_mu0) ** 2).sum() / max(n0, 1e-12)), var_floor)
        new_v1 = max(float((g1 * (x - new_mu1) ** 2).sum() / max(n1, 1e-12)), var_floor)
        new_pi0 = n0 / len(x)
        new_pi1 = n1 / len(x)
        if abs(new_mu0 - mu0) + abs(new_mu1 - mu1) < 1e-7:
            mu0, mu1, v0, v1, pi0, pi1 = new_mu0, new_mu1, new_v0, new_v1, new_pi0, new_pi1
            break
        mu0, mu1, v0, v1, pi0, pi1 = new_mu0, new_mu1, new_v0, new_v1, new_pi0, new_pi1
    if mu0 > mu1:
        mu0, mu1 = mu1, mu0
        v0, v1 = v1, v0
        pi0, pi1 = pi1, pi0
    return dict(mu0=mu0, s0=math.sqrt(v0), v0=v0, pi0=pi0, mu1=mu1, s1=math.sqrt(v1), v1=v1, pi1=pi1)


def gmm_posterior_fake(x: np.ndarray, g: dict) -> np.ndarray:
    lp0 = np.log(g["pi0"]) - 0.5 * (np.log(2.0 * np.pi * g["v0"]) + ((x - g["mu0"]) ** 2) / g["v0"])
    lp1 = np.log(g["pi1"]) - 0.5 * (np.log(2.0 * np.pi * g["v1"]) + ((x - g["mu1"]) ** 2) / g["v1"])
    m = np.maximum(lp0, lp1)
    r1 = np.exp(lp1 - m)
    return r1 / (np.exp(lp0 - m) + r1)


def plot_training_curves():
    runs = [
        ("R34 clean (B1)", ROOT / "outputs/batch1/fold0/r34_clean/history.csv", "#64748b", "--", 1.5),
        ("ConvNeXt patchify stem (B1, 57.3%)", ROOT / "outputs/batch1/fold0/convnext_antishortcut/history.csv", "#dc2626", ":", 1.9),
        ("ConvNeXt stride-1 fix (B6, 95.8%)", ROOT / "outputs/batch6/fold0/convnext_s1_npr_srm_mild_ae3/history.csv", "#ea580c", "-.", 1.9),
        ("ResNet50-L2 NPR+SRM (B3, 1.53M)", ROOT / "outputs/batch3/fold0/r50_l2_npr_srm_ae3/history.csv", "#eab308", "-", 1.6),
        ("DenseNet121 NPR+SRM (B4)", ROOT / "outputs/batch4/fold0/densenet121_npr_srm_ae3/history.csv", "#0284c7", "-", 1.7),
        ("SEResNeXt50 mild (B6)", ROOT / "outputs/batch6/fold0/seresnext50_npr_srm_mild_ae3/history.csv", "#059669", "-", 1.8),
        ("SEResNeXt50 Pure-RGB (B7)", ROOT / "outputs/batch7/fold0/seresnext50_rgb_mild_ae3/history.csv", "#9333ea", "-", 1.6),
        ("ResNet50-L3 mild (B7)", ROOT / "outputs/batch7/fold0/r50_l3_mild_ae3/history.csv", "#0f766e", "-", 1.6),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), facecolor="white")
    for label, path, color, ls, lw in runs:
        if not path.exists():
            print(f"  [warn] missing history: {path}")
            continue
        df = pd.read_csv(path)
        ep = df["epoch"].to_numpy()
        axes[0].plot(ep, df["train_loss"], label=label, color=color, ls=ls, lw=lw)
        axes[1].plot(ep, df["val_bal_acc"] * 100.0, label=label, color=color, ls=ls, lw=lw)
        axes[2].plot(ep, df["val_auroc"], label=label, color=color, ls=ls, lw=lw)

    axes[0].set_title("Training Loss (Fold 0)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=10); axes[0].set_ylabel("BCE Loss (smooth=0.05)", fontsize=10)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Balanced Accuracy (%)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=10); axes[1].set_ylabel("Balanced Accuracy (%)", fontsize=10)
    axes[1].set_ylim(45, 100.5); axes[1].grid(alpha=0.3)
    axes[1].annotate("Stride-1 fix\n+38.5 pt!", xy=(40, 95.8), xytext=(22, 74.0),
                     arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.3),
                     fontsize=8.2, fontweight="bold", color="#c2410c",
                     bbox=dict(boxstyle="round,pad=0.2", fc="#fff7ed", ec="#fdba74", lw=0.8))

    axes[2].set_title("Validation AUROC", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("Epoch", fontsize=10); axes[2].set_ylabel("AUROC", fontsize=10)
    axes[2].set_ylim(0.50, 1.01); axes[2].grid(alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.6, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Training Dynamics Across From-Scratch Milestones (Batches 1–7, Fold 0, 4× A100 bf16)",
                 fontsize=13.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    out = OUT_FIG / "training_curves.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def plot_ablation_progression():
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}, facecolor="white")

    # Left panel: Overall Kaggle Public LB progression (Batches 1-6)
    lb = [
        ("Old V4", 59.6, "#94a3b8"),
        ("B4 Freq\nYCbCr", 59.9, "#a855f7"),
        ("B1 NPR\nheavy", 65.0, "#ca8a04"),
        ("B2 R50\n+2AE", 70.3, "#3b82f6"),
        ("Old V3\n(3-seed)", 74.1, "#475569"),
        ("B3 Otsu\n(fold0)", 75.9, "#0ea5e9"),
        ("B4 Sp3\nOtsu", 77.9, "#0284c7"),
        ("B6 35M\nNPR+Mild", 78.9, "#14b8a6"),
        ("B6 15M\nMild", 79.3, "#10b981"),
        ("B6 40M\nGrand★", 79.6, "#dc2626"),
    ]
    bx = np.arange(len(lb))
    bars = axes[0].bar(bx, [v[1] for v in lb], color=[v[2] for v in lb], width=0.68, edgecolor="white", lw=0.6)
    for rect, (_, val, _) in zip(bars, lb):
        axes[0].text(rect.get_x() + rect.get_width() / 2, val + 0.35, f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")
    axes[0].axhline(74.1, color="#475569", ls="--", lw=1.1, alpha=0.7, label="Old V3 Baseline (74.1%)")
    axes[0].set_xticks(bx); axes[0].set_xticklabels([v[0] for v in lb], fontsize=8.0)
    axes[0].set_ylim(54, 83.2); axes[0].set_ylabel("Kaggle Public LB Accuracy (%)", fontsize=10)
    axes[0].set_title("(a) End-to-End Kaggle Public LB Progression (+5.50 pt vs V3)", fontsize=11.3, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(loc="upper left", fontsize=8.6)

    # Right panel: Pure-RGB Ratio U-Curve & Otsu vs Heteroscedastic GMM
    cats = ["0%\nB6 35M", "20%\nB6 40M★", "50%\nB7 30M", "50%\nB7 45M", "100%\nB7 15M"]
    otsu_vals = [78.9, 79.6, 78.4, 78.3, 76.8]
    gmm_vals = [78.6, 76.6, 74.8, 73.0, np.nan]  # B7 15M GMM not submitted

    x = np.arange(len(cats))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, otsu_vals, w, label="1D Otsu (equal-var)", color="#0284c7", edgecolor="white")
    gmm_plot = [v if not np.isnan(v) else 0 for v in gmm_vals]
    b2 = axes[1].bar(x + w / 2, gmm_plot, w, label="1D GMM (heteroscedastic)", color="#f97316", edgecolor="white")
    # Hide missing bar for 100% GMM
    b2[-1].set_alpha(0.0)
    b2[-1].set_edgecolor("none")

    # Smooth visual guide for U-curve over Otsu peaks
    axes[1].plot(x - w / 2, otsu_vals, color="#0f172a", marker="o", ms=4.5, lw=1.3, ls="--", zorder=5)

    for rect, val in zip(b1, otsu_vals):
        axes[1].text(rect.get_x() + rect.get_width() / 2, val + 0.28, f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#075985")
    for i, (rect, val) in enumerate(zip(b2, gmm_vals)):
        if np.isnan(val):
            continue
        lbl = f"{val:.1f}%" + ("\n(P75)" if i >= 2 else "")
        axes[1].text(rect.get_x() + rect.get_width() / 2, val + 0.28, lbl,
                     ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#9a3412")

    axes[1].axhline(74.1, color="#475569", ls="--", lw=1.0, alpha=0.65)
    axes[1].set_xticks(x); axes[1].set_xticklabels(cats, fontsize=8.3)
    axes[1].set_ylim(70.5, 82.6); axes[1].set_ylabel("Kaggle Public LB Accuracy (%)", fontsize=10)
    axes[1].set_xlabel("Pure-RGB Share in Ensemble", fontsize=9.8)
    axes[1].set_title("(b) Pure-RGB Ratio U-Curve & Otsu vs GMM (B6–B7)", fontsize=11.3, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(loc="upper right", fontsize=8.3)

    fig.tight_layout(w_pad=2.4)
    out = OUT_FIG / "ablation_progression.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def plot_grand_calibration():
    fam_files = [
        ("pt16_nj", "b6_5fold_patch16_ltta2.probs.csv"),
        ("l2_nj", "b6_5fold_r50_l2_ltta2.probs.csv"),
        ("l3_nj", "b6_5fold_r50_l3_ltta2.probs.csv"),
        ("l4_nj", "b6_5fold_r50_full_ltta2.probs.csv"),
        ("dn_nj", "b6_5fold_densenet121_ltta2.probs.csv"),
        ("dn_m", "b6_5fold_densenet121_mild_ltta2.probs.csv"),
        ("serx_m", "b6_5fold_seresnext50_mild_ltta2.probs.csv"),
        ("l3_m", "b7_5fold_r50_l3_mild_ltta2.probs.csv"),
        ("r50_rgb", "b6_5fold_r50_rgb_mild_ltta2.probs.csv"),
        ("serx_rgb", "b7_5fold_seresnext50_rgb_mild_ltta2.probs.csv"),
        ("dn_rgb", "b7_5fold_densenet121_rgb_mild_ltta2.probs.csv"),
    ]
    missing = [fn for _, fn in fam_files if not find_sub_file(fn).exists()]
    if missing:
        print(f"Skipping grand_ensemble_calibration.png (missing: {missing})")
        return

    zs = {k: load_logits(fn) for k, fn in fam_files}
    names = [k for k, _ in fam_files]
    mat = np.stack([zs[k] for k in names], axis=0)
    corr = np.corrcoef(mat)

    # Exact B6 40-model Grand Heterogeneous ensemble logit
    z_40 = (
        0.20 * (0.5 * zs["dn_nj"] + 0.5 * zs["dn_m"])
        + 0.20 * zs["pt16_nj"]
        + 0.20 * ((zs["l2_nj"] + zs["l3_nj"] + zs["l4_nj"]) / 3.0)
        + 0.20 * zs["serx_m"]
        + 0.20 * zs["r50_rgb"]
    )
    t_otsu = otsu_threshold(z_40)
    g = fit_gmm_1d(z_40)
    grid = np.linspace(-5.2, 4.8, 500)
    post = gmm_posterior_fake(grid, g)
    idx_50 = int(np.argmin(np.abs(post[(grid >= g["mu0"]) & (grid <= g["mu1"])] - 0.50)))
    sub_grid = grid[(grid >= g["mu0"]) & (grid <= g["mu1"])]
    z_gmm50 = float(sub_grid[idx_50])

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]}, facecolor="white")

    # Left: 11x11 correlation heatmap
    im = axes[0].imshow(corr, cmap="YlGnBu", vmin=0.84, vmax=1.00)
    axes[0].set_xticks(range(len(names))); axes[0].set_xticklabels(names, rotation=32, ha="right", fontsize=8.3)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names, fontsize=8.3)
    for i in range(len(names)):
        for j in range(len(names)):
            val = corr[i, j]
            axes[0].text(j, i, f"{val:.2f}", ha="center", va="center",
                         color=("white" if val > 0.935 else "#0f172a"), fontsize=6.7, fontweight="bold")
    # Divider between 8 NPR+SRM families and 3 Pure-RGB families
    axes[0].axhline(7.5, color="#dc2626", lw=1.6, ls="--")
    axes[0].axvline(7.5, color="#dc2626", lw=1.6, ls="--")
    axes[0].text(3.5, -0.78, "NPR+SRM (8×5F)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#075985")
    axes[0].text(9.0, -0.78, "Pure-RGB (3×5F)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#9a3412")
    axes[0].set_title("(a) 11-Family Test-Logit Correlation (ltta2, 55 Models)", fontsize=11.0, fontweight="bold", pad=16)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.044, pad=0.03)
    cbar.ax.tick_params(labelsize=8)

    # Right: B6 40-model mean-logit histogram + GMM densities + Otsu vs GMM cutoffs
    bins = np.linspace(-5.0, 4.5, 39)
    bw = bins[1] - bins[0]
    axes[1].hist(z_40, bins=bins, color="#3b82f6", alpha=0.55, edgecolor="white", label="test.zip histogram (n=1,000)")
    scale = len(z_40) * bw
    pdf0 = scale * g["pi0"] * (1.0 / (g["s0"] * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((grid - g["mu0"]) / g["s0"]) ** 2)
    pdf1 = scale * g["pi1"] * (1.0 / (g["s1"] * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((grid - g["mu1"]) / g["s1"]) ** 2)
    axes[1].plot(grid, pdf0, color="#1d4ed8", lw=2.0, label=f"GMM Real: μ={g['mu0']:.2f}, σ={g['s0']:.2f}")
    axes[1].plot(grid, pdf1, color="#ea580c", lw=2.0, label=f"GMM Fake: μ={g['mu1']:.2f}, σ={g['s1']:.2f}")

    n_000 = int((z_40 >= 0.0).sum())
    n_otsu = int((z_40 >= t_otsu).sum())
    n_gmm = int((gmm_posterior_fake(z_40, g) >= 0.50).sum())
    axes[1].axvline(0.0, color="#475569", ls=":", lw=1.7, label=f"Default z=0.0 ({n_000} Fake)")
    axes[1].axvline(t_otsu, color="#dc2626", ls="-", lw=2.3, label=f"Otsu z={t_otsu:.2f} ({n_otsu} Fake → LB 79.6%)")
    axes[1].axvline(z_gmm50, color="#9333ea", ls="--", lw=2.0, label=f"GMM P≥0.5 z={z_gmm50:.2f} ({n_gmm} Fake → LB 76.6%)")

    axes[1].set_xlim(-5.0, 4.5)
    axes[1].set_ylim(0, max(pdf0.max() * 0.72, 165))
    axes[1].set_xlabel("Ensemble Mean Logit z (B6 40-Model Grand Heterogeneous)", fontsize=9.8)
    axes[1].set_ylabel("Image Count", fontsize=10)
    axes[1].set_title("(b) Unsupervised Calibration: 1D Otsu vs GMM Over-Cut", fontsize=11.0, fontweight="bold")
    axes[1].legend(fontsize=7.7, loc="upper right", framealpha=0.92)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout(w_pad=2.2)
    out = OUT_FIG / "grand_ensemble_calibration.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")
    print(f"  Stats: t_otsu={t_otsu:.4f} (n={n_otsu}), z_gmm50={z_gmm50:.4f} (n={n_gmm}), n_000={n_000}, mu0={g['mu0']:.3f}, s0={g['s0']:.3f}, mu1={g['mu1']:.3f}, s1={g['s1']:.3f}")


def main():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plot_training_curves()
    plot_ablation_progression()
    plot_grand_calibration()


if __name__ == "__main__":
    main()
