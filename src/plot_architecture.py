"""Render publication-grade architecture and module diagrams for the final 40-model (0.79600) system."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rbox(ax, x, y, w, h, title, sub="", fc="#ffffff", ec="#334155", tc="#0f172a",
         sc="#475569", lw=1.4, fs=9.2, sfs=7.3, r=0.14, bold=True, align="center"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if sub:
        ax.text(
            cx, y + h * 0.66, title, ha=align, va="center",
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


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.35, ls="-", rad=0.0,
          label="", lx=None, ly=None, lcolor="#334155", lfs=7.0):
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
    fig, ax = plt.subplots(figsize=(16.0, 7.8), facecolor="white")
    ax.set_xlim(0, 16.2)
    ax.set_ylim(0, 8.0)
    ax.axis("off")

    # Title banner
    ax.text(8.1, 7.56, "Final 40-Model From-Scratch AI-Generated Image Detection Framework",
            ha="center", va="center", fontsize=15.0, fontweight="bold", color="#0f172a")
    ax.text(8.1, 7.16,
            "Zero Pretrained Weights  |  Native 512×512  |  Leak-Free 3-AE Hard Negatives  |  8 Full 5-Fold Families (5 Super-Families)  |  Unsupervised 1D Otsu",
            ha="center", va="center", fontsize=9.1, color="#475569")

    # Stage headers
    headers = [
        (1.38, "1. Data & Augmentation"),
        (4.45, "2. Dual Forensic Front-End"),
        (8.48, "3. Five Equal-Weight Super-Families (40 Models)"),
        (12.55, "4. Fusion & Calibration"),
        (15.05, "Output"),
    ]
    for hx, ht in headers:
        ax.text(hx, 6.60, ht, ha="center", va="center", fontsize=8.9, fontweight="bold",
                color="#1e3a5f",
                bbox=dict(boxstyle="round,pad=0.25", fc="#eef2f6", ec="#cbd5e1", lw=0.9))

    # --- Column 1: Data & Augmentation ---
    rbox(ax, 0.24, 4.78, 2.28, 1.18, "Input Image",
         "512 × 512 RGB PNG\nNative resolution preserved", fc="#f8fafc", ec="#334155")

    rbox(ax, 0.24, 2.86, 2.28, 1.50, "native_jpeg / native_mild",
         "H-Flip (0.5) + Rot90 (0.25)\nnative_jpeg: JPEG Q45–95 (0.50)\nnative_mild: p=0.40 roundtrip\n(0.75–0.95→512) + Q50–95",
         fc="#eff6ff", ec="#2563eb", tc="#1e3a8a", sfs=7.0)

    rbox(ax, 0.24, 0.72, 2.28, 1.56, "Leak-Free 3-AE Bank",
         "From-scratch Real-only AEs\nDeconv (31.8 dB) · Bilinear (30.9)\nPixelShuffle (32.0 dB)\nPer-fold filtered (3,200 Real/fold)",
         fc="#fff7ed", ec="#ea580c", tc="#9a3412", sfs=6.9)

    arrow(ax, 1.38, 4.76, 1.38, 4.38, color="#2563eb")
    arrow(ax, 1.38, 2.30, 1.38, 2.84, color="#ea580c", ls="--",
          label="Hard Fake (p=0.40)", lx=1.38, ly=2.57, lcolor="#9a3412", lfs=6.5)

    grp = FancyBboxPatch((0.10, 0.52), 2.56, 4.02, boxstyle="round,pad=0.04,rounding_size=0.16",
                         fc="none", ec="#94a3b8", lw=1.0, ls=":", zorder=1)
    ax.add_patch(grp)
    ax.text(1.38, 0.31, "Training Only (Zero val/test leakage)", ha="center", va="center",
            fontsize=7.2, style="italic", color="#64748b")

    # --- Column 2: Dual Representation Front-Ends ---
    rbox(ax, 3.12, 3.50, 2.66, 2.26, "High-Pass Residual Stack",
         "RGB (3 ch, normalized)\n+ NPR 2×2 residual (3 ch)\n+ 3× SRM 5×5 kernels (9 ch)\n\n15 ch @ 512×512 (s=1 stem)\nUsed by 7 of 8 families (35M)",
         fc="#ecfdf5", ec="#059669", tc="#065f46", sfs=7.3)

    rbox(ax, 3.12, 1.05, 2.66, 1.92, "Pure RGB Stride-1 Front-End",
         "RGB only (3 ch, normalized)\nNo high-pass NPR/SRM filters\n\nAvoids weak-NPR blind spot\n(+0.70 pt LB boost over 35M!)\nUsed by ResNet-50-RGB (5M)",
         fc="#fef3c7", ec="#d97706", tc="#92400e", sfs=7.2)

    arrow(ax, 2.54, 3.60, 3.10, 4.62, color="#059669", lw=1.5)
    arrow(ax, 2.54, 3.45, 3.10, 2.02, color="#d97706", lw=1.5)

    # --- Column 3: Five Super-Families (40 Models) ---
    fam_bg = FancyBboxPatch((6.16, 0.56), 4.64, 5.66, boxstyle="round,pad=0.04,rounding_size=0.18",
                            fc="#f8fafc", ec="#cbd5e1", lw=1.1, zorder=1)
    ax.add_patch(fam_bg)

    rbox(ax, 6.38, 5.06, 4.20, 0.96, "SF1 (w=0.20): DenseNet-121 [nj + mild, 10M]",
         "7.01M/model | 5F native_jpeg (0.9816) + 5F native_mild (0.9835)\nDense cross-layer reuse keeps shallow traces to head",
         fc="#ffffff", ec="#0284c7", tc="#075985", fs=8.3, sfs=6.8)

    rbox(ax, 6.38, 3.96, 4.20, 0.96, "SF2 (w=0.20): Patch16-MIL ResNet-18 [nj, 5M]",
         "11.26M/model | 4×4 native 128×128 tiles (8 train / 16 eval)\n5F Clean: 0.9808 ± 0.0025 | Res75+Q60: 0.9185",
         fc="#ffffff", ec="#4f46e5", tc="#3730a3", fs=8.3, sfs=6.8)

    rbox(ax, 6.38, 2.86, 4.20, 0.96, "SF3 (w=0.20): Multi-Scale ResNet-50 L2/L3/L4 [nj, 15M]",
         "L2 (1.53M, AUC 0.9978) + L3 (8.66M, 0.9824) + L4 (23.6M, 0.9749)\nHybrid Pool: 0.4 Mean + 0.3 Attn + 0.3 Top-25% (+0.15 Patch BCE)",
         fc="#ffffff", ec="#0d9488", tc="#115e59", fs=8.1, sfs=6.7)

    rbox(ax, 6.38, 1.76, 4.20, 0.96, "SF4 (w=0.20): SEResNeXt-50 [mild, 5M]",
         "25.56M/model | Grouped conv + SE channel attention (19.8σ sep)\n5F Clean: 0.9841 ± 0.0023 (F4 record: 0.9875 / AUC 0.9993)",
         fc="#ffffff", ec="#059669", tc="#065f46", fs=8.3, sfs=6.8)

    rbox(ax, 6.38, 0.68, 4.20, 0.94, "SF5 (w=0.20): Pure-RGB ResNet-50 [mild, 5M]",
         "23.56M/model | Pure RGB stride-1 stem (no NPR/SRM filters)\n5F Clean: 0.9710 | Cross-domain logit r ≈ 0.87–0.89 vs NPR+SRM",
         fc="#fffbeb", ec="#d97706", tc="#92400e", fs=8.3, sfs=6.8)

    # Arrows front-end -> super-families
    arrow(ax, 5.80, 4.95, 6.36, 5.54, color="#0284c7", lw=1.35)
    arrow(ax, 5.80, 4.72, 6.36, 4.44, color="#4f46e5", lw=1.35)
    arrow(ax, 5.80, 4.45, 6.36, 3.34, color="#0d9488", lw=1.35)
    arrow(ax, 5.80, 4.18, 6.36, 2.24, color="#059669", lw=1.35)
    arrow(ax, 5.80, 1.98, 6.36, 1.15, color="#d97706", lw=1.55)

    # --- Column 4: Fusion & Calibration ---
    rbox(ax, 11.24, 3.85, 2.62, 1.60, "Logit-Space ltta2 Fusion",
         "2× H-Flip TTA per checkpoint\nAverage folds & views in logit z\n5 Super-Families × 0.20 each\n(Zero prob-space distortion)",
         fc="#eff6ff", ec="#1d4ed8", tc="#1e3a8a", fs=8.9, sfs=7.1)

    rbox(ax, 11.24, 1.56, 2.62, 1.72, "Unsupervised 1D Otsu",
         "Max between-class variance\non test mean-logit histogram\nz* = −1.9285 (p ≈ 0.127)\n340/1000 Fake (zero labels!)",
         fc="#fef2f2", ec="#dc2626", tc="#991b1b", fs=8.9, sfs=7.1)

    arrow(ax, 10.60, 5.54, 11.22, 4.98, color="#0284c7", lw=1.25)
    arrow(ax, 10.60, 4.44, 11.22, 4.78, color="#4f46e5", lw=1.25)
    arrow(ax, 10.60, 3.34, 11.22, 4.55, color="#0d9488", lw=1.25)
    arrow(ax, 10.60, 2.24, 11.22, 4.30, color="#059669", lw=1.25)
    arrow(ax, 10.60, 1.15, 11.22, 4.02, color="#d97706", lw=1.35)
    arrow(ax, 12.55, 3.83, 12.55, 3.30, color="#dc2626", lw=1.6)

    # --- Column 5: Output ---
    rbox(ax, 14.24, 2.75, 1.66, 1.54, "Final Score",
         "LB: 79.60%\n(+5.50 pt vs V3)\n\nOOF: 98.50%\nAUC: 0.9985",
         fc="#ecfdf5", ec="#15803d", tc="#14532d", fs=9.5, sfs=7.5)
    arrow(ax, 13.88, 2.42, 14.22, 3.52, color="#15803d", lw=1.6)

    # Footer note
    ax.text(8.1, 0.08,
            "All 40 checkpoints trained from random init on 4× A100 bf16 (AdamW + Cosine + EMA 0.995, 45 ep, smooth=0.05).  Controlled ablations excluded from final ensemble: Freq-YCbCr (LB 59.9%), ConvNeXt-S1 (95.8% F0, +38.5 pt vs patchify stem), 50%/100% Pure-RGB (B7).",
            ha="center", va="center", fontsize=7.2, color="#64748b")

    fig.tight_layout(pad=0.35)
    out = OUT_DIR / "overall_framework.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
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

    rbox(ax, 0.35, 3.85, 4.70, 0.82, "Patchify / Stride-2 Stem (BAD for Forensics)",
         "ConvNeXt 4×4 (s=4): 57.3%  →  Stride-1 fix: 95.8% (+38.5 pt!)",
         fc="#fef2f2", ec="#ef4444", tc="#991b1b", fs=8.0, sfs=7.0)

    rbox(ax, 0.35, 2.50, 1.42, 0.95, "RGB", "3 ch\nnormalized", fc="#eff6ff", ec="#2563eb", fs=8.8, sfs=7.1)
    rbox(ax, 1.99, 2.50, 1.42, 0.95, "NPR (2×2)", "4·(x−Up(Down(x)))\n3 ch", fc="#ecfdf5", ec="#059669", fs=8.4, sfs=6.6)
    rbox(ax, 3.63, 2.50, 1.42, 0.95, "3× SRM (5×5)", "Lap / Square / Diag\n9 ch (depthwise)", fc="#fff7ed", ec="#ea580c", fs=8.2, sfs=6.7)

    rbox(ax, 0.70, 1.38, 4.00, 0.70, "Concat → 15 Channels @ 512 × 512",
         "", fc="#ffffff", ec="#334155", fs=8.8)
    arrow(ax, 1.06, 2.48, 1.65, 2.10, color="#2563eb", lw=1.2)
    arrow(ax, 2.70, 2.48, 2.70, 2.10, color="#059669", lw=1.2)
    arrow(ax, 4.34, 2.48, 3.75, 2.10, color="#ea580c", lw=1.2)

    rbox(ax, 0.45, 0.40, 4.50, 0.72, "Forensic Stem: 3×3 (s=1) → 3×3 (s=2) → 3×3 (s=2)",
         "Extracts pixel correlations BEFORE any downsampling",
         fc="#ecfdf5", ec="#059669", tc="#065f46", fs=8.1, sfs=7.0)
    arrow(ax, 2.70, 1.36, 2.70, 1.14, color="#059669", lw=1.4)

    # ---- Panel B: 3-Decoder Real-Only AE ----
    ax = axes[1]
    bg = FancyBboxPatch((0.1, 0.15), 5.2, 5.25, boxstyle="round,pad=0.04,rounding_size=0.18",
                        fc="#f8fafc", ec="#cbd5e1", lw=1.0, zorder=0)
    ax.add_patch(bg)
    ax.text(2.7, 5.05, "(b) Leak-Free Real-Only AE Bank", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color="#0f172a")

    rbox(ax, 0.45, 3.90, 4.50, 0.76, "3,200 fold0-Train Real Photos ONLY",
         "Zero Fake, zero external data; val Real IDs filtered per fold",
         fc="#eff6ff", ec="#2563eb", tc="#1e3a8a", fs=8.4, sfs=6.9)

    rbox(ax, 0.35, 2.75, 1.44, 0.94, "Deconv AE", "ConvTranspose\n31.8 dB  [OK]", fc="#ecfdf5", ec="#059669", tc="#065f46", fs=8.4, sfs=6.9)
    rbox(ax, 1.98, 2.75, 1.44, 0.94, "Bilinear AE", "Interp + noise\n30.9 dB  [OK]", fc="#ecfdf5", ec="#059669", tc="#065f46", fs=8.4, sfs=6.9)
    rbox(ax, 3.61, 2.75, 1.44, 0.94, "PixelShuffle", "Sub-pixel 2×\n32.0 dB  [OK]", fc="#ecfdf5", ec="#059669", tc="#065f46", fs=8.4, sfs=6.9)

    arrow(ax, 1.70, 3.88, 1.07, 3.71, color="#2563eb", lw=1.2)
    arrow(ax, 2.70, 3.88, 2.70, 3.71, color="#2563eb", lw=1.2)
    arrow(ax, 3.70, 3.88, 4.33, 3.71, color="#2563eb", lw=1.2)

    rbox(ax, 0.38, 1.28, 4.64, 0.96, "Semantically Identical Hard Negatives",
         "Same photo (Real = 0) vs AE(photo) (Fake = 1)\nRes75+Q60 jumps 89.9% → 93.9% (+3.9 pt, zero resize aug!)",
         fc="#fff7ed", ec="#ea580c", tc="#9a3412", fs=8.3, sfs=6.9)
    arrow(ax, 1.07, 2.73, 1.50, 2.26, color="#059669", lw=1.35)
    arrow(ax, 2.70, 2.73, 2.70, 2.26, color="#059669", lw=1.35)
    arrow(ax, 4.33, 2.73, 3.90, 2.26, color="#059669", lw=1.35)

    rbox(ax, 0.52, 0.36, 4.36, 0.60, "QC Excluded: Latent8x AE (25.8 dB, NOT used)",
         "Green → brown tint shift caught visually (prevents color shortcut)",
         fc="#fef2f2", ec="#ef4444", tc="#991b1b", fs=7.4, sfs=6.5, lw=1.0)

    # ---- Panel C: Restricted-RF Truncation + Hybrid Pool ----
    ax = axes[2]
    bg = FancyBboxPatch((0.1, 0.15), 5.2, 5.25, boxstyle="round,pad=0.04,rounding_size=0.18",
                        fc="#f8fafc", ec="#cbd5e1", lw=1.0, zorder=0)
    ax.add_patch(bg)
    ax.text(2.7, 5.05, "(c) Restricted-RF & Hybrid Pooling", ha="center", va="center",
            fontsize=11.0, fontweight="bold", color="#0f172a")

    rbox(ax, 0.45, 3.92, 4.50, 0.72, "Stem + Layer1 + Layer2  (1.53M params)",
         "Output feature map: 512 × 64 × 64  (local micro-texture RF)",
         fc="#ecfdf5", ec="#0d9488", tc="#115e59", fs=8.4, sfs=7.0)

    rbox(ax, 0.78, 3.12, 3.84, 0.50, "Layer3 / Layer4 truncated (curbs content memorization)",
         "", fc="#f1f5f9", ec="#94a3b8", tc="#64748b", fs=7.2, bold=False)

    rbox(ax, 0.45, 2.15, 4.50, 0.68, "1×1 Conv → Patch Logit Map L  (64 × 64 = 4,096 logits)",
         "Weak local supervision: +0.15 · BCE(L, y)",
         fc="#eff6ff", ec="#2563eb", tc="#1e3a8a", fs=8.0, sfs=7.0)
    arrow(ax, 2.70, 3.90, 2.70, 2.85, color="#0d9488", lw=1.35)

    rbox(ax, 0.30, 1.08, 1.48, 0.72, "0.4 × Mean(L)", "Global baseline", fc="#ffffff", ec="#334155", fs=7.9, sfs=6.8)
    rbox(ax, 1.96, 1.08, 1.48, 0.72, "0.3 × Attn(L)", "Learned weights", fc="#ffffff", ec="#4f46e5", fs=7.9, sfs=6.8)
    rbox(ax, 3.62, 1.08, 1.48, 0.72, "0.3 × Top-25%", "Sparse cues", fc="#ffffff", ec="#ea580c", fs=7.9, sfs=6.8)

    arrow(ax, 1.50, 2.13, 1.04, 1.82, color="#334155", lw=1.15)
    arrow(ax, 2.70, 2.13, 2.70, 1.82, color="#4f46e5", lw=1.15)
    arrow(ax, 3.90, 2.13, 4.36, 1.82, color="#ea580c", lw=1.15)

    rbox(ax, 0.65, 0.32, 4.10, 0.56, "Final Logit z  →  0.9981 AUROC (only 1.53M!)",
         "", fc="#ecfdf5", ec="#15803d", tc="#14532d", fs=8.5)
    arrow(ax, 1.04, 1.06, 1.80, 0.90, color="#15803d", lw=1.2)
    arrow(ax, 2.70, 1.06, 2.70, 0.90, color="#15803d", lw=1.2)
    arrow(ax, 4.36, 1.06, 3.60, 0.90, color="#15803d", lw=1.2)

    fig.suptitle("Core Architectural & Data Innovations (Grounded in Forensic EDA)",
                 fontsize=13.5, fontweight="bold", y=0.985, color="#0f172a")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUT_DIR / "module_details.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    draw_overall_framework()
    draw_module_details()
