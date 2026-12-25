"""Generate qualitative spatial anomaly localization & error analysis figure on fold0 validation images.

Strictly uses ONLY fold0 validation images from data/train/dataset/train/ (ZERO test.zip access).
Visualizes:
  Row 1: Native 512x512 RGB image
  Row 2: Amplified NPR (2x2 upsampling residual) magnitude
  Row 3: ResNet50-L2 (64x64) local patch-logit heatmap overlay
  Row 4: ResNet50-L3 mild (32x32) local patch-logit heatmap overlay
Across 6 informative validation cases:
  1. True Real (high confidence)
  2. True Fake C2 (blurry / heavy JPEG blockiness)
  3. True Fake C3 (sharp high-frequency)
  4. Hard True Fake (borderline correct, 0.55 < p < 0.90)
  5. False Positive (real photo misclassified as Fake)
  6. False Negative (synthetic image misclassified as Real)
"""

from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from models import build_model, compute_npr

ROOT = SCRIPT_DIR.parent
TRAIN_DIR = ROOT / "data" / "train" / "dataset" / "train"
OUT_FIG = ROOT / "outputs" / "figures" / "qualitative_heatmaps.png"

L2_CKPT = ROOT / "outputs" / "batch3" / "fold0" / "r50_l2_npr_srm_ae3" / "best.pt"
L2_PREDS = ROOT / "outputs" / "batch3" / "fold0" / "r50_l2_npr_srm_ae3" / "val_preds.csv"
L3_CKPT = ROOT / "outputs" / "batch7" / "fold0" / "r50_l3_mild_ae3" / "best.pt"
L3_PREDS = ROOT / "outputs" / "batch7" / "fold0" / "r50_l3_mild_ae3" / "val_preds.csv"


def load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["args"]["model"]
    model = build_model(model_name).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, model_name, ckpt.get("epoch", -1)


def select_cases(df_l2: pd.DataFrame, df_l3: pd.DataFrame):
    m2 = df_l2[df_l2["condition"] == "clean"][["image_id", "label", "cluster", "prob"]].rename(columns={"prob": "p_l2"})
    m3 = df_l3[df_l3["condition"] == "clean"][["image_id", "prob"]].rename(columns={"prob": "p_l3"})
    df = m2.merge(m3, on="image_id", how="inner")
    df["p_avg"] = 0.5 * (df["p_l2"] + df["p_l3"])

    chosen = []
    used = set()

    def pick(sub: pd.DataFrame, title: str, sort_col: str, ascending: bool):
        sub = sub[~sub["image_id"].isin(used)].sort_values(sort_col, ascending=ascending)
        if len(sub) == 0:
            raise RuntimeError(f"No candidate found for {title}")
        row = sub.iloc[0]
        used.add(row["image_id"])
        chosen.append((title, row))

    # 1. True Real (confident, cluster 5 typical camera photo)
    real_c5 = df[(df["label"] == 0) & (df["cluster"] == 5) & (df["p_avg"] < 0.03)]
    pick(real_c5 if len(real_c5) else df[df["label"] == 0], "True Real\n(Confident)", "p_avg", True)

    # 2. True Fake C2 (blurry / JPEG-blocked cluster)
    pick(df[(df["label"] == 1) & (df["cluster"] == 2) & (df["p_avg"] > 0.96)], "True Fake (C2)\nBlurry / Blocked", "p_avg", False)

    # 3. True Fake C3 (sharp high-freq cluster)
    pick(df[(df["label"] == 1) & (df["cluster"] == 3) & (df["p_avg"] > 0.96)], "True Fake (C3)\nSharp / High-Freq", "p_avg", False)

    # 4. Hard True Fake (borderline correct in L3/avg)
    hard_f = df[(df["label"] == 1) & (df["p_l3"] >= 0.55) & (df["p_l3"] <= 0.88)]
    if len(hard_f) == 0:
        hard_f = df[(df["label"] == 1) & (df["p_avg"] >= 0.50) & (df["p_avg"] <= 0.92)]
    pick(hard_f, "Hard True Fake\n(Borderline)", "p_avg", True)

    # 5. False Positive (real photo with highest avg Fake prob)
    pick(df[(df["label"] == 0) & (df["p_avg"] >= 0.50)], "False Positive\n(Real→Fake)", "p_avg", False)

    # 6. False Negative (fake photo with lowest avg Fake prob)
    pick(df[(df["label"] == 1) & (df["p_avg"] < 0.50)], "False Negative\n(Fake→Real)", "p_avg", True)

    return chosen


@torch.no_grad()
def infer_spatial(model, img_rgb_u8: np.ndarray, side: int, device: torch.device):
    x = torch.from_numpy(img_rgb_u8).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
    npr = compute_npr(x)[0].abs().mean(dim=0).cpu().numpy()  # (512, 512)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pooled, patch_logits = model(x, return_patch_logits=True)
    prob = float(torch.sigmoid(pooled.float()).item())
    pmap = patch_logits.float().view(1, 1, side, side)
    pmap_up = F.interpolate(pmap, size=(512, 512), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return prob, pmap_up, npr


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_l2 = pd.read_csv(L2_PREDS)
    df_l3 = pd.read_csv(L3_PREDS)
    cases = select_cases(df_l2, df_l3)

    m_l2, name_l2, ep_l2 = load_model(L2_CKPT, device)
    m_l3, name_l3, ep_l3 = load_model(L3_CKPT, device)
    print(f"Loaded L2: {name_l2} (ep={ep_l2}) | L3: {name_l3} (ep={ep_l3})")

    n_cols = len(cases)
    fig, axes = plt.subplots(4, n_cols, figsize=(16.8, 10.6), facecolor="white")
    row_labels = [
        "Input Image\n(512×512 RGB)",
        "NPR Residual\n(2×2 |x−Up(Dn)|)",
        "R50-L2 Map\n(64×64 logit)",
        "R50-L3 Mild\n(32×32 logit)",
    ]

    cmap = plt.get_cmap("coolwarm")
    vmin, vmax = -4.5, 4.5

    print("=== SELECTED QUALITATIVE CASES (fold0 clean val) ===")
    for col, (title, row) in enumerate(cases):
        iid = row["image_id"]
        img_path = TRAIN_DIR / iid
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        p2, map2, npr = infer_spatial(m_l2, rgb, side=64, device=device)
        p3, map3, _ = infer_spatial(m_l3, rgb, side=32, device=device)

        print(
            f"  [{col+1}] {iid} | GT={int(row['label'])} | C{int(row['cluster'])} | "
            f"L2_prob={p2:.4f} (csv {row['p_l2']:.4f}) | L3_prob={p3:.4f} (csv {row['p_l3']:.4f}) | "
            f"L2_map=[{map2.min():.2f}, {map2.max():.2f}] | L3_map=[{map3.min():.2f}, {map3.max():.2f}]"
        )

        # Row 0: RGB
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"{title}\n{iid} (C{int(row['cluster'])}, y={int(row['label'])})",
                               fontsize=8.3, fontweight="bold", pad=5)

        # Row 1: NPR magnitude (contrast-stretched identically at 0..0.35 for fair comparison)
        axes[1, col].imshow(np.clip(npr / 0.35, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
        axes[1, col].set_xlabel(f"mean |NPR|={npr.mean():.4f}", fontsize=7.5, labelpad=2)

        # Row 2: L2 overlay
        axes[2, col].imshow(rgb)
        axes[2, col].imshow(map2, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.52)
        axes[2, col].set_xlabel(f"L2 p={p2:.3f}", fontsize=7.8, fontweight="bold",
                                color=("#b91c1c" if (p2 >= 0.5) != (int(row["label"]) == 1) else "#0f172a"), labelpad=2)

        # Row 3: L3 overlay
        im_last = axes[3, col].imshow(rgb)
        axes[3, col].imshow(map3, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.52)
        im_cb = axes[3, col].imshow(map3, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.0)
        axes[3, col].set_xlabel(f"L3 p={p3:.3f}", fontsize=7.8, fontweight="bold",
                                color=("#b91c1c" if (p3 >= 0.5) != (int(row["label"]) == 1) else "#0f172a"), labelpad=2)

        for r in range(4):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            for sp in axes[r, col].spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)

    for r, rl in enumerate(row_labels):
        axes[r, 0].set_ylabel(rl, fontsize=9.2, fontweight="bold", labelpad=8, color="#0f172a")

    # Shared colorbar on the right for logit heatmaps
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.925, 0.11, 0.014, 0.42])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Patch Logit  (Blue: Real ← 0 → Fake: Red)", fontsize=8.5, fontweight="bold")
    cbar.ax.tick_params(labelsize=7.8)

    fig.suptitle("Spatial Anomaly Localization & Error Analysis on Fold 0 Validation Set (Zero Test Images Used)",
                 fontsize=13.0, fontweight="bold", y=0.985, color="#0f172a")
    fig.subplots_adjust(left=0.065, right=0.912, top=0.905, bottom=0.055, wspace=0.09, hspace=0.20)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_FIG} ({OUT_FIG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
