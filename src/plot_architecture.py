"""Render publication-grade architecture and module diagrams for TECHNICAL_REPORT.md."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path("/datadrive1/v-xyan/CV-final/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rbox(ax, x, y, w, h, title, sub="", fc="#ffffff", ec="#334155", tc="#0f172a",
         sc="#475569", lw=1.4, fs=9.5, sfs=7.6, r=0.14, bold=True, align="center"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if sub:
        ax.text(
            cx, y + h * 0.64, title, ha=align, va="center",
            fontsize=fs, fontweight=("bold" if bold else "normal"), color=tc, zorder=4,
        )
        ax.text(
            cx, y + h * 0.30, sub, ha=align, va="center",
            fontsize=sfs, color=sc, linespacing=1.22, zorder=4,
        )
    else:
        ax.text(
            cx, y + h / 2.0, title, ha=align, va="center",
            fontsize=fs, fontweight=("bold" if bold else "normal"), color=tc, linespacing=1.2, zorder=4,
        )


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.35, ls="-", rad=0.0, label="", lx=None, ly=None, lcolor="#334155", lfs=7.3):
    patch = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=2,
    )
    ax.add_patch(patch)
    if label:
        tx = (x1 + x2) / 2.0 if lx is None else lx
        ty = (y1 + y2) / 2.0 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=lfs, color=lcolor,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=5)


def draw_overall_framework():
    fig, ax = plt.subplots(figsize=(15.4, 7.6), facecolor="white")
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 7.8)
    ax.axis("off")

    # Title banner
    ax.text(7.8, 7.38, "Overall From-Scratch AI-Generated Image Detection Framework",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#0f172a")
    ax.text(7.8, 7.00, "Zero Pretrained Weights  |  Native 512x512 Resolution  |  4 Orthogonal Model Families  |  Unsupervised Logit Calibration",
            ha="center", va="center", fontsize=9.3, color="#475569")

    # Stage headers
    headers = [
        (1.30, "1. Data & Augmentation"),
        (4.35, "2. Forensic Front-End"),
        (8.15, "3. Four Orthogonal Families (From Scratch)"),
        (12.05, "4. Fusion & Calibration"),
        (14.45, "Output"),
    ]
    for hx, ht in headers:
        ax.text(hx, 6.45, ht, ha="center", va="center", fontsize=9.2, fontweight="bold",
                color="#1e3a5f",
                bbox=dict(boxstyle="round,pad=0.25", fc="#eef2f6", ec="#cbd5e1", lw=0.9))

    # --- Column 1: Data & Augmentation ---
    rbox(ax, 0.25, 4.35, 2.10, 1.40, "Input Image",
         "512 x 512 RGB PNG\n(No downsampling!)", fc="#f8fafc", ec="#334155")

    rbox(ax, 0.25, 2.55, 2.10, 1.28, "native_jpeg (Train)",
         "H-Flip (0.5) + Rot90 (0.25)\nJPEG Q45-95 (p=0.50)\nZero resize / zero blur",
         fc="#eff6ff", ec="#2563eb", tc="#1e3a8a")

    rbox(ax, 0.25, 0.65, 2.10, 1.45, "3-Decoder Real-AE",
         "Trained on 3,200 Real only\nDeconv (31.8 dB)\nBilinear (30.9 dB)\nPixelShuffle (32.0 dB)",
         fc="#fff7ed", ec="#ea580c", tc="#9a3412")

    arrow(ax, 1.30, 4.35, 1.30, 3.85, color="#2563eb")
    arrow(ax, 1.30, 2.12, 1.30, 2.53, color="#ea580c", ls="--", label="Hard Fake\n(p=0.25-0.40)", lx=1.30, ly=2.32, lcolor="#9a3412", lfs=6.5)

    # Dashed group box for train-only
    grp = FancyBboxPatch((0.12, 0.45), 2.36, 3.55, boxstyle="round,pad=0.04,rounding_size=0.16",
                         fc="none", ec="#94a3b8", lw=1.0, ls=":", zorder=1)
    ax.add_patch(grp)
    ax.text(1.30, 0.25, "Training Only (Zero test leakage)", ha="center", va="center",
            fontsize=7.3, style="italic", color="#64748b")

    # --- Column 2: Forensic Front-End ---
    rbox(ax, 3.05, 3.55, 2.60, 2.15, "Spatial Residual Stack",
         "RGB (3 ch, normalized)\n+ NPR 2x2 residual (3 ch)\n+ 3x SRM 5x5 kernels (9 ch)\n\nTotal: 15 channels @ 512x512\nFirst layer stride = 1",
         fc="#ecfdf5", ec="#059669", tc="#065f46", sfs=7.6)

    rbox(ax, 3.05, 0.90, 2.60, 2.00, "Spectral + Chroma Map",
         "RGB -> YCbCr -> 3x3 high-pass\n16 x 128x128 Hann + 2D FFT\nMean / Std / Texture-contrast\nRadial-relative + (fy, fx, r)\n\n15-ch 128x65 + 12-d corr stats",
         fc="#fdf4ff", ec="#9333ea", tc="#581c87", sfs=7.4)

    arrow(ax, 2.37, 3.20, 3.03, 4.45, color="#059669", lw=1.5)
    arrow(ax, 2.37, 3.20, 3.03, 1.95, color="#9333ea", lw=1.5)

    # --- Column 3: 4 Orthogonal Families ---
    # Family container
    fam_bg = FancyBboxPatch((6.10, 0.50), 4.10, 5.60, boxstyle="round,pad=0.04,rounding_size=0.18",
                            fc="#f8fafc", ec="#cbd5e1", lw=1.1, zorder=1)
    ax.add_patch(fam_bg)

    rbox(ax, 6.32, 4.82, 3.66, 1.08, "Family 1: Multi-Scale ResNet-50 (Restricted RF)",
         "L2 (1.53M, AUC 0.9981) | L3 (8.66M, AUC 0.9980) | L4 (23.6M)\nHybrid Pool: 0.4 Mean + 0.3 Attn + 0.3 Top-25% (+0.15 Patch BCE)",
         fc="#ffffff", ec="#0d9488", tc="#115e59", fs=8.8, sfs=7.1)

    rbox(ax, 6.32, 3.47, 3.66, 1.08, "Family 2: DenseNet-121 [RGB, NPR, SRM]",
         "7.01M params | Dense feature reuse passes shallow traces to head\nFold 0 Best Single Model: Bal 98.31% | AUROC 0.9985",
         fc="#ffffff", ec="#0284c7", tc="#075985", fs=8.8, sfs=7.1)

    rbox(ax, 6.32, 2.12, 3.66, 1.08, "Family 3: Patch16-MIL ResNet-18",
         "11.26M params | 4x4 native 128x128 tiles (8 train / 16 eval)\nFold 0: Bal 98.19% | AUROC 0.9981 | Res75+Q60 92.69%",
         fc="#ffffff", ec="#4f46e5", tc="#3730a3", fs=8.8, sfs=7.1)

    rbox(ax, 6.32, 0.72, 3.66, 1.12, "Family 4: Freq-YCbCr 2D-FFT CNN",
         "1.99M params | 4-stage Spectral CNN + 12-d chroma corr MLP\nOrthogonal to spatial CNNs: r = 0.497 - 0.521 | AUROC 0.9938",
         fc="#faf5ff", ec="#9333ea", tc="#581c87", fs=8.8, sfs=7.1)

    # Orthogonal annotation pill between Family 3 and 4
    ax.text(8.15, 1.98, "Spatial-vs-Frequency Orthogonality:  logit corr r ~ 0.50",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color="#7e22ce",
            bbox=dict(boxstyle="round,pad=0.14", fc="#f3e8ff", ec="#c084fc", lw=0.7), zorder=6)

    # Arrows front-end -> families
    arrow(ax, 5.67, 4.90, 6.30, 5.36, color="#0d9488", lw=1.4)
    arrow(ax, 5.67, 4.62, 6.30, 4.01, color="#0284c7", lw=1.4)
    arrow(ax, 5.67, 4.30, 6.30, 2.66, color="#4f46e5", lw=1.4)
    arrow(ax, 5.67, 1.85, 6.30, 1.28, color="#9333ea", lw=1.5)

    # --- Column 4: Fusion & Calibration ---
    rbox(ax, 10.75, 3.80, 2.55, 1.48, "Logit-Space Fusion",
         "H-Flip TTA per model\np -> z = log(p / (1-p))\nEqual mean across families",
         fc="#eff6ff", ec="#1d4ed8", tc="#1e3a8a", fs=9.2, sfs=7.5)

    rbox(ax, 10.75, 1.65, 2.55, 1.60, "Unsupervised Otsu",
         "1D max between-class variance\non test mean-logit distribution\nFixes cross-generator shift\nZero test labels used!",
         fc="#fef2f2", ec="#dc2626", tc="#991b1b", fs=9.2, sfs=7.4)

    arrow(ax, 10.00, 5.36, 10.73, 4.82, color="#0d9488", lw=1.35)
    arrow(ax, 10.00, 4.01, 10.73, 4.58, color="#0284c7", lw=1.35)
    arrow(ax, 10.00, 2.66, 10.73, 4.34, color="#4f46e5", lw=1.35)
    arrow(ax, 10.00, 1.28, 10.73, 4.05, color="#9333ea", lw=1.35, label="z_freq", lx=10.37, ly=2.12, lcolor="#7e22ce", lfs=6.8)
    arrow(ax, 12.02, 3.78, 12.02, 3.27, color="#dc2626", lw=1.6)

    # --- Column 5: Output ---
    rbox(ax, 13.70, 2.85, 1.58, 1.20, "Real / Fake",
         "B3 Otsu: 75.9%\n(+7.0 pt vs t=0.5)",
         fc="#ecfdf5", ec="#15803d", tc="#14532d", fs=9.8, sfs=7.5)
    arrow(ax, 13.32, 2.45, 13.68, 3.45, color="#15803d", lw=1.6)

    # Footer note
    ax.text(7.8, 0.08,
            "All 4 families trained from random init on 6,400 fold0 images (4x A100 bf16, AdamW + Cosine + EMA 0.995, label smoothing 0.05).  Inference uses native 512x512 + H-Flip TTA only.",
            ha="center", va="center", fontsize=7.6, color="#64748b")

    fig.tight_layout(pad=0.35)
    out = OUT_DIR / "overall_framework.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def draw_module_details():
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.5), facecolor="white")
    for ax in axes:
        ax.set_xlim(0, 5.4)
        ax.set_ylim(0, 5.6)
        ax.axis("off")

    # ---- Panel A: Anti-Aliasing Stem + NPR + SRM ----
    ax = axes[0]
    bg = FancyBboxPatch((0.1, 0.15), 5.2, 5.25, boxstyle="round,pad=0.04,rounding_size=0.18",
                        fc="#f8fafc", ec="#cbd5e1", lw=1.0, zorder=0)
    ax.add_patch(bg)
    ax.text(2.7, 5.05, "(a) Stride-1 Stem + NPR + SRM", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color="#0f172a")

    # Bad baseline row
    rbox(ax, 0.35, 3.85, 4.70, 0.82, "Standard ResNet Stem (BAD for Forensics)",
         "Conv 7x7 (stride=2) + MaxPool (stride=2)  ->  Destroys pixel phase!",
         fc="#fef2f2", ec="#ef4444", tc="#991b1b", fs=8.3, sfs=7.2)

    # Good input stack
    rbox(ax, 0.35, 2.50, 1.42, 0.95, "RGB", "3 ch\nnormalized", fc="#eff6ff", ec="#2563eb", fs=8.8, sfs=7.1)
    rbox(ax, 1.99, 2.50, 1.42, 0.95, "NPR (2x2)", "4*(x - Up(Down(x)))\n3 ch", fc="#ecfdf5", ec="#059669", fs=8.5, sfs=6.8)
    rbox(ax, 3.63, 2.50, 1.42, 0.95, "3x SRM (5x5)", "Lap / Square / Diag\n9 ch (depthwise)", fc="#fff7ed", ec="#ea580c", fs=8.2, sfs=6.8)

    rbox(ax, 0.70, 1.38, 4.00, 0.70, "Concat -> 15 Channels @ 512 x 512",
         "", fc="#ffffff", ec="#334155", fs=8.8)
    arrow(ax, 1.06, 2.48, 1.65, 2.10, color="#2563eb", lw=1.2)
    arrow(ax, 2.70, 2.48, 2.70, 2.10, color="#059669", lw=1.2)
    arrow(ax, 4.34, 2.48, 3.75, 2.10, color="#ea580c", lw=1.2)

    rbox(ax, 0.45, 0.40, 4.50, 0.72, "Forensic Stem: 3x3 (s=1) -> 3x3 (s=2) -> 3x3 (s=2)",
         "Extracts pixel correlations BEFORE any downsampling",
         fc="#ecfdf5", ec="#059669", tc="#065f46", fs=8.2, sfs=7.1)
    arrow(ax, 2.70, 1.36, 2.70, 1.14, color="#059669", lw=1.4)

    # ---- Panel B: 3-Decoder Real-Only AE ----
    ax = axes[1]
    bg = FancyBboxPatch((0.1, 0.15), 5.2, 5.25, boxstyle="round,pad=0.04,rounding_size=0.18",
                        fc="#f8fafc", ec="#cbd5e1", lw=1.0, zorder=0)
    ax.add_patch(bg)
    ax.text(2.7, 5.05, "(b) From-Scratch Real-Only AE Bank", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color="#0f172a")

    rbox(ax, 0.45, 3.90, 4.50, 0.76, "3,200 Real Training Photos ONLY",
         "Zero Fake images, zero external data, zero pretraining",
         fc="#eff6ff", ec="#2563eb", tc="#1e3a8a", fs=8.8, sfs=7.2)

    rbox(ax, 0.35, 2.75, 1.44, 0.94, "Deconv AE", "ConvTranspose\n31.8 dB  [OK]", fc="#ecfdf5", ec="#059669", tc="#065f46", fs=8.4, sfs=6.9)
    rbox(ax, 1.98, 2.75, 1.44, 0.94, "Bilinear AE", "Interp + noise\n30.9 dB  [OK]", fc="#ecfdf5", ec="#059669", tc="#065f46", fs=8.4, sfs=6.9)
    rbox(ax, 3.61, 2.75, 1.44, 0.94, "PixelShuffle", "Sub-pixel 2x\n32.0 dB  [OK]", fc="#ecfdf5", ec="#059669", tc="#065f46", fs=8.4, sfs=6.9)

    arrow(ax, 1.70, 3.88, 1.07, 3.71, color="#2563eb", lw=1.2)
    arrow(ax, 2.70, 3.88, 2.70, 3.71, color="#2563eb", lw=1.2)
    arrow(ax, 3.70, 3.88, 4.33, 3.71, color="#2563eb", lw=1.2)

    rbox(ax, 0.38, 1.28, 4.64, 0.96, "Semantically Identical Hard Negatives",
         "Same photo (Real = 0) vs AE(photo) (Fake = 1)\nRes75+Q60 jumps 89.9% -> 93.9% with ZERO resize aug!",
         fc="#fff7ed", ec="#ea580c", tc="#9a3412", fs=8.5, sfs=7.1)
    arrow(ax, 1.07, 2.73, 1.50, 2.26, color="#059669", lw=1.35)
    arrow(ax, 2.70, 2.73, 2.70, 2.26, color="#059669", lw=1.35)
    arrow(ax, 4.33, 2.73, 3.90, 2.26, color="#059669", lw=1.35)

    rbox(ax, 0.65, 0.36, 4.10, 0.60, "QC Excluded: Latent8x AE (25.8 dB, NOT used)",
         "Green -> brown tint shift caught visually (no color shortcut!)",
         fc="#fef2f2", ec="#ef4444", tc="#991b1b", fs=7.5, sfs=6.6, lw=1.0)

    # ---- Panel C: Restricted-RF Truncation + Hybrid Pool ----
    ax = axes[2]
    bg = FancyBboxPatch((0.1, 0.15), 5.2, 5.25, boxstyle="round,pad=0.04,rounding_size=0.18",
                        fc="#f8fafc", ec="#cbd5e1", lw=1.0, zorder=0)
    ax.add_patch(bg)
    ax.text(2.7, 5.05, "(c) Restricted-RF & Hybrid Pooling", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color="#0f172a")

    rbox(ax, 0.45, 3.92, 4.50, 0.72, "Stem + Layer1 + Layer2  (1.53M params)",
         "Output feature map: 512 x 64 x 64  (local micro-texture RF)",
         fc="#ecfdf5", ec="#0d9488", tc="#115e59", fs=8.5, sfs=7.1)

    rbox(ax, 0.85, 3.12, 3.70, 0.50, "Layer3 / Layer4 truncated (stops content memorization)",
         "", fc="#f1f5f9", ec="#94a3b8", tc="#64748b", fs=7.4, bold=False)

    rbox(ax, 0.45, 2.15, 4.50, 0.68, "1x1 Conv -> Patch Logit Map L  (64 x 64 = 4,096 logits)",
         "Weak local supervision: +0.15 * BCE(L, y)",
         fc="#eff6ff", ec="#2563eb", tc="#1e3a8a", fs=8.1, sfs=7.0)
    arrow(ax, 2.70, 3.90, 2.70, 2.85, color="#0d9488", lw=1.35)

    rbox(ax, 0.30, 1.08, 1.48, 0.72, "0.4 x Mean(L)", "Global baseline", fc="#ffffff", ec="#334155", fs=7.9, sfs=6.8)
    rbox(ax, 1.96, 1.08, 1.48, 0.72, "0.3 x Attn(L)", "Learned weights", fc="#ffffff", ec="#4f46e5", fs=7.9, sfs=6.8)
    rbox(ax, 3.62, 1.08, 1.48, 0.72, "0.3 x Top-25%", "Sparse cues", fc="#ffffff", ec="#ea580c", fs=7.9, sfs=6.8)

    arrow(ax, 1.50, 2.13, 1.04, 1.82, color="#334155", lw=1.15)
    arrow(ax, 2.70, 2.13, 2.70, 1.82, color="#4f46e5", lw=1.15)
    arrow(ax, 3.90, 2.13, 4.36, 1.82, color="#ea580c", lw=1.15)

    rbox(ax, 0.75, 0.32, 3.90, 0.56, "Final Logit z  ->  0.9981 AUROC (only 1.53M!)",
         "", fc="#ecfdf5", ec="#15803d", tc="#14532d", fs=8.6)
    arrow(ax, 1.04, 1.06, 1.80, 0.90, color="#15803d", lw=1.2)
    arrow(ax, 2.70, 1.06, 2.70, 0.90, color="#15803d", lw=1.2)
    arrow(ax, 4.36, 1.06, 3.60, 0.90, color="#15803d", lw=1.2)

    fig.suptitle("Core Architectural Innovations (Designed from Forensic EDA Findings)",
                 fontsize=13.5, fontweight="bold", y=0.985, color="#0f172a")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUT_DIR / "module_details.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    draw_overall_framework()
    draw_module_details()
