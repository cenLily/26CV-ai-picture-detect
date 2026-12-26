import csv
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1]))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache" / "numba"))

import cv2
cv2.setNumThreads(0)
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import kurtosis as scipy_kurtosis
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import umap

DATA_TRAIN = ROOT / "data" / "train"
LABELS_CSV = ROOT / "data" / "raw" / "train_labels.csv"
OUT = ROOT / "outputs" / "eda"
OUT.mkdir(parents=True, exist_ok=True)

CROP = 256
WIN_1D = np.hanning(CROP).astype(np.float32)
WIN_2D = np.outer(WIN_1D, WIN_1D).astype(np.float32)

FY = np.fft.fftshift(np.fft.fftfreq(CROP)).astype(np.float32)
FX = np.fft.rfftfreq(CROP).astype(np.float32)
FYY, FXX = np.meshgrid(FY, FX, indexing="ij")
RAD = np.hypot(FYY, FXX)
ANG = np.arctan2(FYY, FXX)  # [-pi/2, pi/2]

N_RAD = 24
RAD_EDGES = np.linspace(0.0, 0.7072, N_RAD + 1)
RAD_CENTERS = 0.5 * (RAD_EDGES[:-1] + RAD_EDGES[1:])
RAD_MASKS = [(RAD >= RAD_EDGES[i]) & (RAD < RAD_EDGES[i + 1]) for i in range(N_RAD)]

N_ANG = 12
ANG_RING = (RAD >= 0.15) & (RAD <= 0.48)
ANG_EDGES = np.linspace(-np.pi / 2, np.pi / 2, N_ANG + 1)
ANG_MASKS = [ANG_RING & (ANG >= ANG_EDGES[i]) & (ANG < ANG_EDGES[i + 1]) for i in range(N_ANG)]

PEAK_COORDS = [
    (0.50, 0.00),
    (0.00, 0.50),
    (0.50, 0.50),
    (0.25, 0.00),
    (0.00, 0.25),
    (0.25, 0.25),
    (0.125, 0.00),
    (0.00, 0.125),
]
PEAK_MASKS = [(np.abs(FYY - py) <= 0.012) & (np.abs(FXX - px) <= 0.012) for py, px in PEAK_COORDS]
MID_HIGH_REF = (RAD >= 0.12) & (RAD <= 0.55)


def blockiness_8x8(gray):
    dy = np.abs(np.diff(gray, axis=0))
    dx = np.abs(np.diff(gray, axis=1))
    by = np.arange(dy.shape[0]) % 8 == 7
    bx = np.arange(dx.shape[1]) % 8 == 7
    bh = float(dy[by].mean() / (dy[~by].mean() + 1e-6)) if by.any() else 1.0
    bv = float(dx[:, bx].mean() / (dx[:, ~bx].mean() + 1e-6)) if bx.any() else 1.0
    return bh, bv


def safe_corr(a, b):
    sa, sb = a.std(), b.std()
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def center_crop(arr, size):
    h, w = arr.shape[:2]
    if h < size or w < size:
        scale = size / min(h, w)
        arr = cv2.resize(arr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
        h, w = arr.shape[:2]
    y0 = (h - size) // 2
    x0 = (w - size) // 2
    return arr[y0:y0 + size, x0:x0 + size]


def compute_spectrum(rgb_u8):
    crop_u8 = center_crop(rgb_u8, CROP)
    med = cv2.medianBlur(crop_u8, 3)
    res = crop_u8.astype(np.float32) - med.astype(np.float32)
    res_y = 0.299 * res[:, :, 0] + 0.587 * res[:, :, 1] + 0.114 * res[:, :, 2]
    spec = np.fft.rfft2((res_y - res_y.mean()) * WIN_2D, norm="ortho")
    power = np.abs(spec) ** 2
    log_p = np.fft.fftshift(np.log1p(power), axes=0).astype(np.float32)
    return res, log_p


def process_one(args):
    idx, image_id, label, path_str = args
    p = Path(path_str)
    size_kb = p.stat().st_size / 1024.0
    with Image.open(p) as im:
        fmt = im.format or "UNKNOWN"
        mode = im.mode
        w, h = im.size
        rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)

    rgb_f = rgb_u8.astype(np.float32)
    gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    bh, bv = blockiness_8x8(gray)

    res, log_p = compute_spectrum(rgb_u8)

    rad_raw = np.array([float(log_p[m].mean()) for m in RAD_MASKS], dtype=np.float32)
    rad_norm = (rad_raw - float(rad_raw.mean())) / (float(rad_raw.std()) + 1e-6)
    hf_ratio = float(rad_raw[14:].mean() - rad_raw[2:10].mean())

    ang_raw = np.array([float(log_p[m].mean()) for m in ANG_MASKS], dtype=np.float32)
    ang_norm = (ang_raw - ang_raw.mean()) / (ang_raw.std() + 1e-6)

    ref_med = float(np.median(log_p[MID_HIGH_REF]))
    peaks = np.array([float(log_p[m].mean() - ref_med) for m in PEAK_MASKS], dtype=np.float32)

    c_rg = safe_corr(res[:, :, 0], res[:, :, 1])
    c_rb = safe_corr(res[:, :, 0], res[:, :, 2])
    c_gb = safe_corr(res[:, :, 1], res[:, :, 2])
    r_stds = np.log(res.reshape(-1, 3).std(axis=0) + 1e-5).astype(np.float32)
    r_kurt = np.array([
        float(np.clip(scipy_kurtosis(res[:, :, c].ravel(), fisher=True), -5, 100))
        if res[:, :, c].std() > 1e-6 else 0.0
        for c in range(3)
    ], dtype=np.float32)
    r_kurt = np.log1p(np.maximum(r_kurt + 5.0, 0.0)).astype(np.float32)

    fp_shape = np.concatenate([
        rad_norm,
        ang_norm,
        peaks,
        np.array([bh, bv, c_rg, c_rb, c_gb], dtype=np.float32),
        r_kurt,
    ])
    fp_raw = np.concatenate([rad_raw, r_stds])

    return {
        "idx": idx,
        "image_id": image_id,
        "label": label,
        "path": path_str,
        "format": fmt,
        "mode": mode,
        "width": w,
        "height": h,
        "size_kb": size_kb,
        "r_mean": float(rgb_f[:, :, 0].mean()),
        "g_mean": float(rgb_f[:, :, 1].mean()),
        "b_mean": float(rgb_f[:, :, 2].mean()),
        "r_std": float(rgb_f[:, :, 0].std()),
        "g_std": float(rgb_f[:, :, 1].std()),
        "b_std": float(rgb_f[:, :, 2].std()),
        "sharpness": lap_var,
        "block_h": bh,
        "block_v": bv,
        "block_max": max(bh, bv),
        "hf_ratio": hf_ratio,
        "corr_rg": c_rg,
        "corr_rb": c_rb,
        "corr_gb": c_gb,
        "rad_raw": rad_raw,
        "fp_shape": fp_shape,
        "fp_raw": fp_raw,
        "spec_sum": log_p,
    }


def spec_only_worker(args):
    cluster_id, path_str = args
    with Image.open(path_str) as im:
        rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    _, log_p = compute_spectrum(rgb_u8)
    return cluster_id, log_p


def dist_stats(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "median": round(float(np.median(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def quick_cv_probe(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, aucs = [], []
    for tr, va in skf.split(X, y):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xva = scaler.transform(X[va])
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(Xtr, y[tr])
        prob = clf.predict_proba(Xva)[:, 1]
        accs.append(accuracy_score(y[va], prob >= 0.5))
        aucs.append(roc_auc_score(y[va], prob))
    return {"acc": round(float(np.mean(accs)), 4), "auroc": round(float(np.mean(aucs)), 4)}


def make_contact_sheet(rows, title, out_path, rng, n=36, tile=192):
    chosen = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    fig, axes = plt.subplots(6, 6, figsize=(13, 13.5), facecolor="white")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, ci in zip(axes.ravel(), chosen):
        r = rows[ci]
        with Image.open(r["path"]) as im:
            im = im.convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR)
            ax.imshow(im)
        ax.set_title(f"{r['image_id'].replace('.png','')} ({r['size_kb']:.0f}KB)", fontsize=7.5, pad=2)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0 = time.time()
    with open(LABELS_CSV, newline="", encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))
    tasks = []
    missing = 0
    for i, r in enumerate(csv_rows):
        p = DATA_TRAIN / r["image_path"]
        if not p.exists():
            p = DATA_TRAIN / "dataset" / "train" / r["image_id"]
        if not p.exists():
            missing += 1
            continue
        tasks.append((i, r["image_id"], int(r["label"]), str(p)))
    print(f"Loaded {len(tasks)} labeled rows (missing={missing})", flush=True)

    spec_sum = {
        0: np.zeros((CROP, CROP // 2 + 1), dtype=np.float64),
        1: np.zeros((CROP, CROP // 2 + 1), dtype=np.float64),
    }
    spec_cnt = {0: 0, 1: 0}
    records = []
    rad_all = []
    fp_shape_all = []
    fp_raw_all = []

    with ProcessPoolExecutor(max_workers=16) as pool:
        for k, res in enumerate(pool.map(process_one, tasks, chunksize=32), 1):
            lbl = res["label"]
            spec_sum[lbl] += res.pop("spec_sum")
            spec_cnt[lbl] += 1
            rad_all.append(res.pop("rad_raw"))
            fp_shape_all.append(res.pop("fp_shape"))
            fp_raw_all.append(res.pop("fp_raw"))
            records.append(res)
            if k % 2000 == 0 or k == len(tasks):
                print(f"  Processed {k}/{len(tasks)} in {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(records)
    rad_all = np.stack(rad_all)
    fp_shape_all = np.stack(fp_shape_all)
    fp_raw_all = np.stack(fp_raw_all)
    fp_full_all = np.concatenate([fp_shape_all, fp_raw_all], axis=1)
    y = df["label"].to_numpy()

    mean_spec_0 = (spec_sum[0] / spec_cnt[0]).astype(np.float32)
    mean_spec_1 = (spec_sum[1] / spec_cnt[1]).astype(np.float32)
    diff_spec = mean_spec_1 - mean_spec_0

    metrics_cols = ["size_kb", "block_max", "block_h", "block_v", "sharpness", "hf_ratio", "corr_rg", "corr_rb", "corr_gb"]
    distributions = {
        col: {
            "real": dist_stats(df.loc[df.label == 0, col]),
            "fake": dist_stats(df.loc[df.label == 1, col]),
        }
        for col in metrics_cols
    }
    probes = {
        "file_size_only": quick_cv_probe(df[["size_kb"]].to_numpy(), y),
        "blockiness_8x8_only": quick_cv_probe(df[["block_h", "block_v"]].to_numpy(), y),
        "sharpness_only": quick_cv_probe(df[["sharpness"]].to_numpy(), y),
        "rgb_corr_only": quick_cv_probe(df[["corr_rg", "corr_rb", "corr_gb"]].to_numpy(), y),
        "noise_fp_shape_only": quick_cv_probe(fp_shape_all, y),
        "noise_fp_full": quick_cv_probe(fp_full_all, y),
    }

    peak_names = [f"({py},{px})" for py, px in PEAK_COORDS]
    peak_start = N_RAD + N_ANG
    peak_summary = {}
    for j, pname in enumerate(peak_names):
        vals = fp_shape_all[:, peak_start + j]
        peak_summary[pname] = {
            "real_mean": round(float(vals[y == 0].mean()), 4),
            "fake_mean": round(float(vals[y == 1].mean()), 4),
            "diff": round(float(vals[y == 1].mean() - vals[y == 0].mean()), 4),
        }

    # 1. Contact sheets
    rng = np.random.default_rng(42)
    real_rows = [r for r in records if r["label"] == 0]
    fake_rows = [r for r in records if r["label"] == 1]
    make_contact_sheet(real_rows, "Random REAL Training Samples (n=36, seed=42)", OUT / "samples_real_grid.png", rng)
    make_contact_sheet(fake_rows, "Random FAKE Training Samples (n=36, seed=42)", OUT / "samples_fake_grid.png", rng)
    print("Saved contact sheets.", flush=True)

    # 2. Forensic spectra figure (2x3)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), facecolor="white")
    vmin = float(np.percentile(np.concatenate([mean_spec_0.ravel(), mean_spec_1.ravel()]), 1))
    vmax = float(np.percentile(np.concatenate([mean_spec_0.ravel(), mean_spec_1.ravel()]), 99))

    im0 = axes[0, 0].imshow(mean_spec_0, cmap="magma", vmin=vmin, vmax=vmax, origin="lower", aspect="auto",
                            extent=[0, 0.5, -0.5, 0.5])
    axes[0, 0].set_title(f"Avg 2D Residual Log-Power: REAL (n={spec_cnt[0]})", fontsize=11)
    axes[0, 0].set_xlabel("fx (cycles/px)")
    axes[0, 0].set_ylabel("fy (cycles/px)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(mean_spec_1, cmap="magma", vmin=vmin, vmax=vmax, origin="lower", aspect="auto",
                            extent=[0, 0.5, -0.5, 0.5])
    axes[0, 1].set_title(f"Avg 2D Residual Log-Power: FAKE (n={spec_cnt[1]})", fontsize=11)
    axes[0, 1].set_xlabel("fx (cycles/px)")
    axes[0, 1].set_ylabel("fy (cycles/px)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    dlim = float(max(0.05, np.percentile(np.abs(diff_spec), 99.5)))
    im2 = axes[0, 2].imshow(diff_spec, cmap="RdBu_r", vmin=-dlim, vmax=dlim, origin="lower", aspect="auto",
                            extent=[0, 0.5, -0.5, 0.5])
    axes[0, 2].set_title("Spectrum Diff: FAKE - REAL (RdBu_r)", fontsize=11)
    axes[0, 2].set_xlabel("fx (cycles/px)")
    axes[0, 2].set_ylabel("fy (cycles/px)")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    ax = axes[1, 0]
    for lbl, name, color in [(0, "Real", "#1f77b4"), (1, "Fake", "#d62728")]:
        sub = rad_all[y == lbl]
        med = np.median(sub, axis=0)
        q25 = np.percentile(sub, 25, axis=0)
        q75 = np.percentile(sub, 75, axis=0)
        ax.plot(RAD_CENTERS, med, label=f"{name} (median)", color=color, lw=2)
        ax.fill_between(RAD_CENTERS, q25, q75, color=color, alpha=0.2, label=f"{name} IQR")
    ax.set_title("1D Radial Residual Log-Power", fontsize=11)
    ax.set_xlabel("Spatial frequency radius (cycles/px)")
    ax.set_ylabel("Mean log(1 + |FFT|^2)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    bins = np.linspace(0, min(1000, float(np.percentile(df["size_kb"], 99.5))), 50)
    ax.hist(df.loc[df.label == 0, "size_kb"], bins=bins, alpha=0.55, color="#1f77b4",
            label=f"Real (med {df.loc[df.label == 0, 'size_kb'].median():.0f} KB)", density=True)
    ax.hist(df.loc[df.label == 1, "size_kb"], bins=bins, alpha=0.55, color="#d62728",
            label=f"Fake (med {df.loc[df.label == 1, 'size_kb'].median():.0f} KB)", density=True)
    ax.set_title(f"PNG File Size (5-fold LR AUC={probes['file_size_only']['auroc']:.3f})", fontsize=11)
    ax.set_xlabel("File size (KB)")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 2]
    bmax = df["block_max"].clip(0.8, float(np.percentile(df["block_max"], 99.0)))
    bbins = np.linspace(float(bmax.min()), float(bmax.max()), 50)
    ax.hist(bmax[y == 0], bins=bbins, alpha=0.55, color="#1f77b4",
            label=f"Real (med {df.loc[df.label == 0, 'block_max'].median():.3f})", density=True)
    ax.hist(bmax[y == 1], bins=bbins, alpha=0.55, color="#d62728",
            label=f"Fake (med {df.loc[df.label == 1, 'block_max'].median():.3f})", density=True)
    ax.axvline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    ax.set_title(f"8x8 Blockiness Ratio (5-fold LR AUC={probes['blockiness_8x8_only']['auroc']:.3f})", fontsize=11)
    ax.set_xlabel("max(block_h, block_v) boundary/interior")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("Forensic Signatures of Training Set (8,000 images, median-3 high-pass residual)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "forensic_spectra.png", dpi=140)
    plt.close(fig)
    print("Saved forensic_spectra.png.", flush=True)

    # 3. Noise-fingerprint UMAP & KMeans(6) on 4,000 stratified images
    rng_u = np.random.default_rng(42)
    idx0 = rng_u.choice(np.flatnonzero(y == 0), size=2000, replace=False)
    idx1 = rng_u.choice(np.flatnonzero(y == 1), size=2000, replace=False)
    sub_idx = np.concatenate([idx0, idx1])
    rng_u.shuffle(sub_idx)

    scaler = StandardScaler()
    X_sub = scaler.fit_transform(fp_shape_all[sub_idx])
    X_all = scaler.transform(fp_shape_all)

    km = KMeans(n_clusters=6, random_state=42, n_init=20)
    km.fit(X_sub)
    sub_clusters = km.labels_
    all_clusters = km.predict(X_all)
    dists_all = km.transform(X_all)
    df["cluster"] = all_clusters
    df["dist_to_centroid"] = dists_all[np.arange(len(df)), all_clusters]
    df[[
        "image_id", "label", "size_kb", "block_max", "sharpness",
        "hf_ratio", "corr_rg", "corr_rb", "corr_gb", "cluster", "dist_to_centroid",
    ]].to_csv(OUT / "noise_clusters.csv", index=False)

    print("Running UMAP on 4,000 stratified samples...", flush=True)
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=42)
    emb = reducer.fit_transform(X_sub)

    cluster_stats = []
    for cid in range(6):
        m = (df["cluster"] == cid).to_numpy()
        n_c = int(m.sum())
        n_fake = int((y[m] == 1).sum())
        n_real = n_c - n_fake
        cluster_stats.append({
            "cluster": cid,
            "count": n_c,
            "real": n_real,
            "fake": n_fake,
            "fake_pct": round(100.0 * n_fake / max(n_c, 1), 1),
            "size_kb_med": round(float(df.loc[m, "size_kb"].median()), 1),
            "block_max_med": round(float(df.loc[m, "block_max"].median()), 3),
            "hf_ratio_med": round(float(df.loc[m, "hf_ratio"].median()), 3),
        })

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), facecolor="white")
    y_sub = y[sub_idx]
    axes[0].scatter(emb[y_sub == 0, 0], emb[y_sub == 0, 1], s=7, alpha=0.55, c="#1f77b4", label="Real (n=2000)")
    axes[0].scatter(emb[y_sub == 1, 0], emb[y_sub == 1, 1], s=7, alpha=0.55, c="#d62728", label="Fake (n=2000)")
    axes[0].set_title("UMAP of Content-Free Noise Fingerprint (by True Label)", fontsize=11.5)
    axes[0].set_xlabel("UMAP-1")
    axes[0].set_ylabel("UMAP-2")
    axes[0].legend(markerscale=2.5, fontsize=9.5)
    axes[0].grid(alpha=0.2)

    cmap = plt.get_cmap("tab10")
    for cid in range(6):
        m = sub_clusters == cid
        cs = cluster_stats[cid]
        axes[1].scatter(emb[m, 0], emb[m, 1], s=7, alpha=0.6, color=cmap(cid),
                        label=f"C{cid}: n={cs['count']} (Fake {cs['fake_pct']:.1f}%)")
    axes[1].set_title("UMAP Colored by KMeans(6) Noise Cluster", fontsize=11.5)
    axes[1].set_xlabel("UMAP-1")
    axes[1].set_ylabel("UMAP-2")
    axes[1].legend(markerscale=2.5, fontsize=9)
    axes[1].grid(alpha=0.2)

    fig.suptitle("Noise-Fingerprint Manifold & Sub-Source Discovery (4,000 stratified train samples)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "noise_umap_clusters.png", dpi=140)
    plt.close(fig)
    print("Saved noise_umap_clusters.png.", flush=True)

    # 4. Exact cluster avg 2D residual spectra & representative contact sheet
    spec_tasks = []
    for cid in range(6):
        c_df = df[df["cluster"] == cid]
        if len(c_df) > 300:
            c_df = c_df.sample(n=300, random_state=42)
        for p_str in c_df["path"]:
            spec_tasks.append((cid, p_str))

    c_spec_sum = {cid: np.zeros((CROP, CROP // 2 + 1), dtype=np.float64) for cid in range(6)}
    c_spec_cnt = {cid: 0 for cid in range(6)}
    with ProcessPoolExecutor(max_workers=16) as pool:
        for cid, lp in pool.map(spec_only_worker, spec_tasks, chunksize=32):
            c_spec_sum[cid] += lp
            c_spec_cnt[cid] += 1

    fig, axes = plt.subplots(6, 7, figsize=(15.5, 13.5), facecolor="white")
    global_avg = (mean_spec_0 + mean_spec_1) * 0.5
    for cid in range(6):
        cs = cluster_stats[cid]
        c_mean = (c_spec_sum[cid] / max(c_spec_cnt[cid], 1)).astype(np.float32)
        c_diff = c_mean - global_avg
        dlim_c = float(max(0.05, np.percentile(np.abs(c_diff), 99.0)))
        ax = axes[cid, 0]
        ax.imshow(c_diff, cmap="RdBu_r", vmin=-dlim_c, vmax=dlim_c, origin="lower", aspect="auto",
                  extent=[0, 0.5, -0.5, 0.5])
        ax.set_title(
            f"C{cid} spec-diff\nn={cs['count']} | F:{cs['fake_pct']:.0f}%\n{cs['size_kb_med']:.0f}KB | blk:{cs['block_max_med']:.2f}",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])

        closest = df[df["cluster"] == cid].sort_values("dist_to_centroid").head(6)
        for j, (_, row) in enumerate(closest.iterrows(), 1):
            ax = axes[cid, j]
            with Image.open(row["path"]) as im:
                ax.imshow(im.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR))
            tag = "F" if row["label"] == 1 else "R"
            color = "#d62728" if row["label"] == 1 else "#1f77b4"
            ax.set_title(f"{tag} | {row['image_id'].replace('.png','')}\n({row['size_kb']:.0f}KB)", fontsize=7.5, color=color, pad=2)
            ax.axis("off")

    fig.suptitle("KMeans(6) Noise Clusters: Residual Spectrum Anomaly (vs global avg) & 6 Closest Representatives",
                 fontsize=13, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(OUT / "cluster_representatives.png", dpi=140)
    plt.close(fig)
    print("Saved cluster_representatives.png.", flush=True)

    summary = {
        "n_images": len(df),
        "formats": dict(Counter(df["format"])),
        "modes": dict(Counter(df["mode"])),
        "dimensions": {f"{w}x{h}": c for (w, h), c in Counter(zip(df["width"], df["height"])).items()},
        "label_counts": {str(k): int(v) for k, v in Counter(df["label"]).items()},
        "distributions": distributions,
        "shortcut_probes_5fold_lr": probes,
        "periodic_peaks": peak_summary,
        "noise_clusters": cluster_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== SUMMARY JSON ===")
    print(json.dumps(summary, indent=2))
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
