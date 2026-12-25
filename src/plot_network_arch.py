"""Render a minimal-text, visually intuitive 6-panel neural network architecture diagram.

Covers every neural architecture in our winning 40-model system + the Real-Only 3-decoder AE,
using proportional feature-map slabs (height = spatial resolution), crisp (C x H x W) tags,
and clear skip / dense / attention / pooling paths.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent minimal color palette (matching legend strip)
C_BG     = "#f8fafc"
C_BORDER = "#cbd5e1"
C_IN     = ("#dbeafe", "#2563eb", "#1e3a8a")   # Input / RGB
C_HP     = ("#d1fae5", "#059669", "#065f46")   # High-pass / Stem / Local Conv
C_BACK   = ("#e0e7ff", "#4f46e5", "#312e81")   # Backbone stages
C_ATTN   = ("#fef3c7", "#d97706", "#92400e")   # SE / Attention / Hybrid Pool
C_HEAD   = ("#fee2e2", "#dc2626", "#991b1b")   # Head / Output logit z
C_LAT    = ("#f3e8ff", "#9333ea", "#581c87")   # AE Latent / Decoder
C_DARK   = "#0f172a"
C_MUTED  = "#475569"


def panel_bg(ax, title):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.10, 0.10), 9.80, 5.95,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        fc=C_BG, ec=C_BORDER, lw=1.1, zorder=0,
    ))
    ax.text(0.42, 5.66, title, ha="left", va="center",
            fontsize=11.0, fontweight="bold", color=C_DARK, zorder=4)
    # Subtle underline
    ax.plot([0.36, 9.64], [5.34, 5.34], color="#e2e8f0", lw=1.0, zorder=1)


def slab(ax, cx, cy, w, h, top="", bot="", color_t=C_BACK, depth=0.10, fs=7.6, sfs=6.6, lw=1.25):
    """Draw a subtle 3D-extruded feature-map slab centered at (cx, cy)."""
    fc, ec, tc = color_t
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    # Slight isometric side/top bevel for visual tensor feel
    if depth > 0:
        d = depth
        top_poly = Polygon([
            (x0, y0 + h), (x0 + d, y0 + h + d),
            (x0 + w + d, y0 + h + d), (x0 + w, y0 + h),
        ], closed=True, fc=fc, ec=ec, lw=lw * 0.75, alpha=0.72, zorder=2)
        side_poly = Polygon([
            (x0 + w, y0), (x0 + w + d, y0 + d),
            (x0 + w + d, y0 + h + d), (x0 + w, y0 + h),
        ], closed=True, fc=ec, ec=ec, lw=lw * 0.75, alpha=0.22, zorder=2)
        ax.add_patch(top_poly)
        ax.add_patch(side_poly)
    ax.add_patch(Rectangle((x0, y0), w, h, fc=fc, ec=ec, lw=lw, zorder=3))
    if top and bot:
        ax.text(cx, cy + h * 0.14, top, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=tc, zorder=5)
        ax.text(cx, cy - h * 0.22, bot, ha="center", va="center",
                fontsize=sfs, color=tc, alpha=0.90, zorder=5)
    elif top:
        ax.text(cx, cy, top, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=tc, zorder=5)


def pill(ax, cx, cy, w, h, text, color_t=C_HP, fs=7.5, lw=1.2, ls="-", r=0.14, bold=True):
    fc, ec, tc = color_t
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0), w, h,
        boxstyle=f"round,pad=0.01,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=3,
    ))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"), color=tc, zorder=5, linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.25, ls="-", rad=0.0, head=4.8, hw=2.9):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={head},head_width={hw}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, lw=lw, ls=ls, zorder=4,
    ))


def node_op(ax, cx, cy, r, sym, fc="#ffffff", ec="#334155", tc="#0f172a", fs=10):
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=1.25, zorder=4))
    ax.text(cx, cy - 0.01, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=5)


def draw_panel_a_stem(ax):
    """(a) Dual Forensic Front-End & Stride-1 Stem."""
    panel_bg(ax, "(a) Dual Front-End & Stride-1 Stem")

    cy = 3.10
    # Input image slab
    slab(ax, 0.95, cy, 0.72, 2.55, "RGB", "3×512²", C_IN, depth=0.10, fs=8.0, sfs=6.8)

    # 3 parallel filters
    pill(ax, 2.75, cy + 1.15, 1.48, 0.72, "Norm RGB\n3 ch", C_IN, fs=7.2)
    pill(ax, 2.75, cy + 0.00, 1.48, 0.72, "NPR 2×2\n3 ch", C_HP, fs=7.2)
    pill(ax, 2.75, cy - 1.15, 1.48, 0.72, "3×SRM 5×5\n9 ch", C_HP, fs=7.2)
    arrow(ax, 1.42, cy + 0.45, 2.00, cy + 1.15, C_IN[1])
    arrow(ax, 1.42, cy + 0.00, 2.00, cy + 0.00, C_HP[1])
    arrow(ax, 1.42, cy - 0.45, 2.00, cy - 1.15, C_HP[1])

    # Concat slab
    slab(ax, 4.42, cy, 0.78, 2.55, "Concat", "15×512²", C_HP, depth=0.11, fs=7.4, sfs=6.6)
    arrow(ax, 3.50, cy + 1.15, 4.02, cy + 0.55, C_IN[1])
    arrow(ax, 3.50, cy + 0.00, 4.02, cy + 0.00, C_HP[1])
    arrow(ax, 3.50, cy - 1.15, 4.02, cy - 0.55, C_HP[1])

    # Stride-1 shrinking stem slabs
    slab(ax, 5.95, cy, 0.94, 2.50, "3×3 s=1", "32×512²", C_HP, depth=0.10, fs=6.4, sfs=6.0)
    slab(ax, 7.45, cy, 0.94, 1.88, "3×3 s=2", "64×256²", C_BACK, depth=0.10, fs=6.4, sfs=6.0)
    slab(ax, 8.95, cy, 0.94, 1.38, "3×3 s=2", "64×128²", C_BACK, depth=0.10, fs=6.4, sfs=6.0)
    arrow(ax, 4.93, cy, 5.47, cy, C_HP[1], lw=1.45)
    arrow(ax, 6.53, cy, 6.97, cy, C_BACK[1], lw=1.45)
    arrow(ax, 8.03, cy, 8.47, cy, C_BACK[1], lw=1.45)

    # Pure-RGB dashed bypass at bottom
    arrow(ax, 0.95, cy - 1.30, 5.95, cy - 1.30, C_ATTN[1], lw=1.3, ls="--", rad=0.22)
    pill(ax, 3.45, 0.72, 3.10, 0.46, "Pure-RGB bypass  (3×512²)", C_ATTN, fs=6.8, ls="--", r=0.10)

    # Compact ConvNeXt contrast badge at top-right
    pill(ax, 6.92, 4.82, 5.20, 0.48, "s=1 replaces 4×4 patchify  (57.3% → 95.8%)", C_HEAD, fs=6.9, r=0.10)

    # Little BN+SiLU tag
    ax.text(7.45, 1.72, "each: Conv → BN → SiLU", ha="center", va="center",
            fontsize=6.9, style="italic", color=C_MUTED)


def draw_panel_b_resnet(ax):
    """(b) Multi-Scale Truncated ResNet-50 (covers L2, L3, L4 & Pure-RGB)."""
    panel_bg(ax, "(b) Multi-Scale ResNet-50  (L2 / L3 / L4 / RGB)")

    cy = 3.72
    xs = [0.95, 2.45, 3.95, 5.45, 6.90]
    specs = [
        ("Stem", "64×128²", 0.76, 1.85, C_HP),
        ("S1", "256×128²", 0.84, 1.85, C_BACK),
        ("S2", "512×64²", 0.84, 1.44, C_BACK),
        ("S3", "1024×32²", 0.86, 1.12, C_BACK),
        ("S4", "2048×16²", 0.86, 0.84, C_BACK),
    ]
    for x, (t, b, w, h, ct) in zip(xs, specs):
        slab(ax, x, cy, w, h, t, b, ct, depth=0.09, fs=7.4, sfs=5.7)
    for i in range(4):
        arrow(ax, xs[i] + specs[i][2] / 2 + 0.11, cy, xs[i + 1] - specs[i + 1][2] / 2 - 0.02, cy, C_BACK[1], lw=1.35)

    # L4 / Pure-RGB Global Head
    pill(ax, 8.20, cy, 0.90, 0.62, "GAP\n2048", C_ATTN, fs=6.9)
    pill(ax, 9.28, cy, 0.68, 0.62, "FC\nz_L4", C_HEAD, fs=7.0)
    arrow(ax, 7.42, cy, 7.74, cy, C_ATTN[1])
    arrow(ax, 8.66, cy, 8.93, cy, C_HEAD[1])
    ax.text(8.88, cy - 0.56, "23.6M", ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_MUTED)

    # Truncated L2 branch from S2
    arrow(ax, xs[2], cy - 0.74, xs[2], 2.28, C_ATTN[1], lw=1.45)
    pill(ax, xs[2], 1.98, 1.32, 0.56, "1×1 Conv\n64×64 map", C_HP, fs=6.8)
    arrow(ax, xs[2], 1.69, xs[2], 1.32, C_ATTN[1])
    pill(ax, xs[2], 1.02, 1.32, 0.56, "Hybrid Pool", C_ATTN, fs=7.1)
    arrow(ax, xs[2] + 0.67, 1.02, 4.92, 1.02, C_HEAD[1])
    pill(ax, 5.26, 1.02, 0.68, 0.48, "z_L2", C_HEAD, fs=7.3)
    ax.text(xs[2] - 0.92, 1.98, "1.53M", ha="right", va="center", fontsize=7.0, fontweight="bold", color=C_HP[2])

    # Truncated L3 branch from S3
    arrow(ax, xs[3], cy - 0.58, xs[3] + 1.15, 2.28, C_ATTN[1], lw=1.45, rad=-0.12)
    pill(ax, 6.72, 1.98, 1.32, 0.56, "1×1 Conv\n32×32 map", C_HP, fs=6.8)
    arrow(ax, 6.72, 1.69, 6.72, 1.32, C_ATTN[1])
    pill(ax, 6.72, 1.02, 1.32, 0.56, "Hybrid Pool", C_ATTN, fs=7.1)
    arrow(ax, 7.39, 1.02, 7.72, 1.02, C_HEAD[1])
    pill(ax, 8.06, 1.02, 0.68, 0.48, "z_L3", C_HEAD, fs=7.3)
    ax.text(7.60, 1.98, "8.66M", ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_HP[2])

    # Compact 1-line bottom pill matching panels (c), (d), (f)
    pill(ax, 5.00, 0.42, 7.60, 0.40, "Hybrid Pool = 0.4·Mean + 0.3·Attn + 0.3·Top25%    (+0.15 weak patch BCE)", C_ATTN, fs=6.5, r=0.10)

    # Dashed label marking truncated stages
    ax.text(5.45, 4.92, "L2 stops after S2   ·   L3 stops after S3   ·   L4 & Pure-RGB run S1→S4",
            ha="center", va="center", fontsize=7.0, color=C_MUTED, fontweight="bold")


def draw_panel_c_densenet(ax):
    """(c) DenseNet-121 (7.01M)."""
    panel_bg(ax, "(c) DenseNet-121  (nj + mild, 7.01M)")

    cy = 2.65
    xs = [0.88, 2.08, 3.00, 3.98, 4.90, 5.90, 6.82, 7.76]
    specs = [
        ("Stem", "64×128²", 0.64, 1.95, C_HP),
        ("DB1", "256×128²", 0.78, 1.95, C_BACK),
        ("T1", "128", 0.46, 1.48, C_IN),
        ("DB2", "512×64²", 0.78, 1.48, C_BACK),
        ("T2", "256", 0.46, 1.15, C_IN),
        ("DB3", "1024×32²", 0.80, 1.15, C_BACK),
        ("T3", "512", 0.46, 0.88, C_IN),
        ("DB4", "1024×16²", 0.80, 0.88, C_BACK),
    ]
    for x, (t, b, w, h, ct) in zip(xs, specs):
        slab(ax, x, cy, w, h, t, b, ct, depth=0.08, fs=7.0, sfs=5.9)
    for i in range(len(xs) - 1):
        arrow(ax, xs[i] + specs[i][2] / 2 + 0.09, cy, xs[i + 1] - specs[i + 1][2] / 2 - 0.02, cy, C_BACK[1], lw=1.2)

    # GAP + FC head
    pill(ax, 8.76, cy, 0.64, 0.62, "GAP\n1024", C_ATTN, fs=6.5)
    pill(ax, 9.48, cy, 0.54, 0.58, "FC\nz", C_HEAD, fs=7.0)
    arrow(ax, 8.26, cy, 8.43, cy, C_ATTN[1])
    arrow(ax, 9.09, cy, 9.20, cy, C_HEAD[1])

    # Clear curved dense skip arcs ABOVE each DenseBlock
    for x_blk, h_blk, rad in [(2.08, 1.95, -0.55), (3.98, 1.48, -0.55), (5.90, 1.15, -0.55), (7.76, 0.88, -0.55)]:
        y_top = cy + h_blk / 2 + 0.10
        arrow(ax, x_blk - 0.34, y_top, x_blk + 0.34, y_top, C_HP[1], lw=1.3, rad=rad, head=4.2, hw=2.5)
    # Long schematic dense reuse arc hinting shallow->deep flow
    arrow(ax, 2.08, cy + 1.38, 7.76, cy + 0.90, C_HP[1], lw=1.1, ls="--", rad=-0.22)
    pill(ax, 4.95, 4.68, 5.45, 0.46, "Dense Concat:  shallow high-pass → deep layers", C_HP, fs=7.0, r=0.10)

    # Compact T block legend at bottom
    pill(ax, 4.95, 0.78, 8.60, 0.48, "T = 1×1 Conv (÷2 ch) + AvgPool 2×2    ·    DB = [6, 12, 24, 16] dense layers", C_IN, fs=6.7, r=0.10)


def draw_panel_d_patch16(ax):
    """(d) Patch16-MIL ResNet-18 (11.26M)."""
    panel_bg(ax, "(d) Patch16-MIL ResNet-18  (11.26M)")

    cy = 3.05
    # Draw literal 4x4 grid image representing Unfold into 16 tiles
    gx, gy, gs = 0.52, cy - 0.98, 1.96
    ax.add_patch(Rectangle((gx, gy), gs, gs, fc=C_IN[0], ec=C_IN[1], lw=1.4, zorder=3))
    step = gs / 4.0
    for k in range(1, 4):
        ax.plot([gx + k * step, gx + k * step], [gy, gy + gs], color=C_IN[1], lw=0.9, zorder=4)
        ax.plot([gx, gx + gs], [gy + k * step, gy + k * step], color=C_IN[1], lw=0.9, zorder=4)
    # Highlight 2 sample tiles
    ax.add_patch(Rectangle((gx + step, gy + 2 * step), step, step, fc="#93c5fd", ec="#1d4ed8", lw=1.2, zorder=4))
    ax.add_patch(Rectangle((gx + 2 * step, gy + step), step, step, fc="#6ee7b7", ec="#047857", lw=1.2, zorder=4))
    ax.text(gx + gs / 2, gy - 0.28, "4×4 tiles (128² each)", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_IN[2])
    ax.text(gx + gs / 2, gy + gs + 0.24, "512×512  (8 train / 16 eval)", ha="center", va="center", fontsize=6.7, color=C_MUTED)

    arrow(ax, gx + gs + 0.04, cy, 3.02, cy, C_IN[1], lw=1.4)

    # Stacked tile batch slab
    for off in [0.18, 0.09, 0.0]:
        slab(ax, 3.45 + off, cy + off * 0.8, 0.82, 1.48,
             ("NPR+SRM" if off == 0 else ""), ("15×128²" if off == 0 else ""),
             C_HP, depth=0.0, fs=5.7, sfs=5.5, lw=1.05)
    ax.text(3.55, cy - 1.00, "K tiles", ha="center", va="center", fontsize=6.8, color=C_MUTED, fontweight="bold")
    arrow(ax, 4.10, cy, 4.38, cy, C_HP[1], lw=1.4)

    # Shared Stem + ResNet-18 body
    pill(ax, 5.18, cy, 1.56, 1.38, "Shared\nStride-1 Stem\n+\nResNet-18", C_BACK, fs=7.4)
    arrow(ax, 5.97, cy, 6.32, cy, C_BACK[1], lw=1.4)

    # K x 512 feature bag
    slab(ax, 6.66, cy, 0.62, 1.60, "Bag", "K×512", C_BACK, depth=0.08, fs=6.7, sfs=5.7)

    # Split into Patch head and Attn head
    arrow(ax, 7.06, cy + 0.32, 7.40, cy + 0.82, C_HP[1], lw=1.35)
    arrow(ax, 7.06, cy - 0.32, 7.40, cy - 0.82, C_ATTN[1], lw=1.35)
    pill(ax, 7.98, cy + 0.82, 1.12, 0.64, "Patch FC\nL₁..Lₖ", C_HP, fs=7.0)
    pill(ax, 7.98, cy - 0.82, 1.12, 0.64, "Attn MLP\nα₁..αₖ", C_ATTN, fs=7.0)

    # Hybrid MIL pool -> z
    arrow(ax, 8.55, cy + 0.82, 8.95, cy + 0.34, C_HP[1], lw=1.3)
    arrow(ax, 8.55, cy - 0.82, 8.95, cy - 0.34, C_ATTN[1], lw=1.3)
    pill(ax, 9.18, cy, 1.00, 0.84, "MIL Pool\n→ z", C_HEAD, fs=7.1)

    pill(ax, 5.00, 0.78, 5.30, 0.44, "z = 0.4·Mean(L) + 0.3·Σ(α·L) + 0.3·Top25%(L)", C_ATTN, fs=6.9, r=0.10)


def draw_panel_e_seresnext(ax):
    """(e) SE-ResNeXt-50 (32x4d, 25.56M) + zoomed block."""
    panel_bg(ax, "(e) SE-ResNeXt-50  (32×4d, 25.56M)")

    # Top row: clean compact backbone
    cy = 4.22
    xs = [0.95, 2.28, 3.62, 4.98, 6.32]
    specs = [
        ("Stem", "64×128²", 0.72, 1.24, C_HP),
        ("S1", "256×128²", 0.78, 1.24, C_BACK),
        ("S2", "512×64²", 0.78, 1.04, C_BACK),
        ("S3", "1024×32²", 0.82, 0.86, C_BACK),
        ("S4", "2048×16²", 0.82, 0.70, C_BACK),
    ]
    for x, (t, b, w, h, ct) in zip(xs, specs):
        slab(ax, x, cy, w, h, t, b, ct, depth=0.07, fs=7.1, sfs=5.9)
    for i in range(4):
        arrow(ax, xs[i] + specs[i][2] / 2 + 0.09, cy, xs[i + 1] - specs[i + 1][2] / 2 - 0.02, cy, C_BACK[1], lw=1.2)

    pill(ax, 7.66, cy, 0.86, 0.60, "GAP\n2048", C_ATTN, fs=6.8)
    pill(ax, 8.95, cy, 0.76, 0.60, "FC\nz", C_HEAD, fs=7.1)
    arrow(ax, 6.82, cy, 7.22, cy, C_ATTN[1])
    arrow(ax, 8.10, cy, 8.56, cy, C_HEAD[1])

    # Bottom zoomed card: SE-ResNeXt Bottleneck Block
    ax.add_patch(FancyBboxPatch(
        (0.55, 0.42), 8.90, 2.75,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        fc="#ffffff", ec="#94a3b8", lw=1.1, ls="--", zorder=1,
    ))
    ax.text(0.82, 2.94, "Inside each SE-ResNeXt Block  (×[3, 4, 6, 3])",
            ha="left", va="center", fontsize=7.6, fontweight="bold", color=C_MUTED, zorder=4)

    by = 1.98
    pill(ax, 1.15, by, 0.74, 0.60, "x", C_IN, fs=8.0)
    pill(ax, 2.38, by, 1.00, 0.68, "1×1\nConv", C_BACK, fs=7.1)
    pill(ax, 3.92, by, 1.38, 0.78, "3×3 Group\n(32 × 4d)", C_HP, fs=7.2)
    pill(ax, 5.48, by, 1.00, 0.68, "1×1\nConv", C_BACK, fs=7.1)
    node_op(ax, 6.95, by, 0.24, "×", fc=C_ATTN[0], ec=C_ATTN[1], tc=C_ATTN[2], fs=11)
    node_op(ax, 8.05, by, 0.24, "+", fc="#ffffff", ec=C_DARK, tc=C_DARK, fs=11)
    pill(ax, 8.98, by, 0.66, 0.56, "out", C_IN, fs=7.6)

    arrow(ax, 1.53, by, 1.87, by, C_BACK[1])
    arrow(ax, 2.89, by, 3.22, by, C_HP[1])
    arrow(ax, 4.62, by, 4.97, by, C_BACK[1])
    arrow(ax, 5.99, by, 6.70, by, C_ATTN[1])
    arrow(ax, 7.20, by, 7.80, by, C_DARK)
    arrow(ax, 8.30, by, 8.64, by, C_IN[1])

    # SE side branch under main path (clean non-overlapping arrows)
    sy = 1.04
    ax.plot([6.26, 6.26, 5.82], [by - 0.02, sy, sy], color=C_ATTN[1], lw=1.25, zorder=3)
    pill(ax, 5.20, sy, 1.08, 0.50, "GAP", C_ATTN, fs=7.0)
    pill(ax, 3.66, sy, 1.32, 0.50, "FC→SiLU→FC", C_ATTN, fs=6.3)
    pill(ax, 2.24, sy, 0.90, 0.50, "σ (0..1)", C_HEAD, fs=6.9)
    arrow(ax, 4.65, sy, 4.33, sy, C_ATTN[1], lw=1.25)
    arrow(ax, 2.99, sy, 2.70, sy, C_HEAD[1], lw=1.25)
    # Feed σ back to ×
    ax.plot([2.24, 2.24, 6.95, 6.95], [sy - 0.26, 0.50, 0.50, by - 0.25], color=C_HEAD[1], lw=1.25, zorder=3)
    arrow(ax, 6.95, 1.30, 6.95, by - 0.25, C_HEAD[1], lw=1.25)
    ax.text(4.60, 0.65, "SE channel weights", ha="center", va="center", fontsize=6.4, color=C_HEAD[2], fontweight="bold")

    # Residual skip arc on top
    arrow(ax, 1.15, by + 0.31, 8.05, by + 0.26, C_DARK, lw=1.25, rad=-0.16)
    ax.text(4.60, 2.66, "Residual skip", ha="center", va="center", fontsize=6.5, color=C_DARK)


def draw_panel_f_ae(ax):
    """(f) Real-Only 3-Decoder Autoencoder Bank (Train Only)."""
    panel_bg(ax, "(f) Real-Only 3-Decoder AE  (Train Only)")

    cy = 3.00
    # Encoder hourglass (shrinking)
    slab(ax, 0.92, cy, 0.66, 2.55, "Real", "3×512²", C_IN, depth=0.09, fs=7.4, sfs=6.4)
    slab(ax, 2.08, cy, 0.68, 1.92, "Enc1", "32×256²", C_BACK, depth=0.09, fs=7.0, sfs=6.2)
    slab(ax, 3.24, cy, 0.68, 1.38, "Enc2", "64×128²", C_BACK, depth=0.09, fs=7.0, sfs=6.2)
    slab(ax, 4.46, cy, 0.72, 1.18, "Latent", "16×128²", C_LAT, depth=0.10, fs=6.9, sfs=6.1)

    arrow(ax, 1.36, cy, 1.73, cy, C_BACK[1], lw=1.35)
    arrow(ax, 2.53, cy, 2.89, cy, C_BACK[1], lw=1.35)
    arrow(ax, 3.69, cy, 4.09, cy, C_LAT[1], lw=1.35)

    # 3 parallel decoders expanding back to 512x512
    dec_rows = [
        (cy + 1.35, "Deconv (ConvT 4×4)", "31.8 dB", C_HP),
        (cy + 0.00, "Bilinear + noise", "30.9 dB", C_HP),
        (cy - 1.35, "PixelShuffle (2×)", "32.0 dB", C_HP),
    ]
    for ry, dname, psnr, ct in dec_rows:
        arrow(ax, 4.92, cy + (0.28 if ry > cy else (-0.28 if ry < cy else 0.0)), 5.38, ry, C_LAT[1], lw=1.3)
        pill(ax, 6.66, ry, 2.52, 0.78, f"{dname}\n{psnr}", ct, fs=7.1)
        arrow(ax, 7.93, ry, 8.48, cy + (0.48 if ry > cy else (-0.48 if ry < cy else 0.0)), ct[1], lw=1.3)

    # Reconstructed hard-fake output slab
    slab(ax, 9.02, cy, 0.76, 2.55, "Hard\nFake", "3×512²", C_HEAD, depth=0.09, fs=7.0, sfs=6.2)

    # Subtle bottom QC note
    pill(ax, 5.00, 0.68, 8.60, 0.46, "L1 + 0.5·Grad loss   ·   3,200 Real/fold (val IDs filtered)   ·   latent8x excluded", C_LAT, fs=6.6, r=0.10)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6), facecolor="white")
    plt.subplots_adjust(left=0.012, right=0.988, top=0.875, bottom=0.02, wspace=0.025, hspace=0.04)

    draw_panel_a_stem(axes[0, 0])
    draw_panel_b_resnet(axes[0, 1])
    draw_panel_c_densenet(axes[0, 2])
    draw_panel_d_patch16(axes[1, 0])
    draw_panel_e_seresnext(axes[1, 1])
    draw_panel_f_ae(axes[1, 2])

    # Title + compact 1-line color legend
    fig.text(0.5, 0.962, "Neural Network Architectures  (All Trained 100% From Scratch, Zero Pretrained Weights)",
             ha="center", va="center", fontsize=14.8, fontweight="bold", color=C_DARK)

    legend_items = [
        ("Input / Trans.", C_IN),
        ("High-Pass / Stem / Conv", C_HP),
        ("Backbone Stage", C_BACK),
        ("SE / Attn / Pool", C_ATTN),
        ("AE Latent", C_LAT),
        ("Output Logit z", C_HEAD),
    ]
    lx_start = 0.085
    step = 0.145
    for i, (lbl, (fc, ec, tc)) in enumerate(legend_items):
        lx = lx_start + i * step
        fig.patches.append(FancyBboxPatch(
            (lx, 0.903), 0.016, 0.022,
            boxstyle="round,pad=0.001,rounding_size=0.004",
            fc=fc, ec=ec, lw=1.2, transform=fig.transFigure,
        ))
        fig.text(lx + 0.021, 0.914, lbl, ha="left", va="center",
                 fontsize=8.2, color=C_DARK, fontweight="bold")

    out = OUT_DIR / "network_architectures.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
