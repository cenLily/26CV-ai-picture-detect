import os
import argparse
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1]))
SPLITS_CSV = ROOT / "outputs" / "splits.csv"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        return F.silu(x + self.net(x), inplace=True)


class ConvAE(nn.Module):
    """Lightweight 4x spatial bottleneck AE (512->256->128, latent 16x128x128)."""

    def __init__(self, decoder_type: str = "deconv"):
        super().__init__()
        self.decoder_type = decoder_type
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1, bias=False),  # 256
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            ResBlock(32),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),  # 128
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            ResBlock(64),
            nn.Conv2d(64, 16, 3, stride=1, padding=1),
        )

        if decoder_type == "deconv":
            self.decoder = nn.Sequential(
                nn.Conv2d(16, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                ResBlock(64),
                nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),  # 256
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                ResBlock(32),
                nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1, bias=False),  # 512
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 3, 3, padding=1),
                nn.Sigmoid(),
            )
        elif decoder_type == "bilinear":
            self.decoder = nn.Sequential(
                nn.Conv2d(16, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                ResBlock(64),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 256
                nn.Conv2d(64, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                ResBlock(32),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 512
                nn.Conv2d(32, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 3, 3, padding=1),
                nn.Sigmoid(),
            )
        elif decoder_type == "latent8x":
            # 8x spatial bottleneck (512->256->128->64), nearest-upsample decoder like SD/Flux VAE
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 32, 3, stride=2, padding=1, bias=False),  # 256
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                ResBlock(32),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),  # 128
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                ResBlock(64),
                nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),  # 64
                nn.BatchNorm2d(96),
                nn.SiLU(inplace=True),
                ResBlock(96),
                nn.Conv2d(96, 16, 3, stride=1, padding=1),
            )
            self.decoder = nn.Sequential(
                nn.Conv2d(16, 96, 3, padding=1, bias=False),
                nn.BatchNorm2d(96),
                nn.SiLU(inplace=True),
                ResBlock(96),
                nn.Upsample(scale_factor=2, mode="nearest"),  # 128
                nn.Conv2d(96, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                ResBlock(64),
                nn.Upsample(scale_factor=2, mode="nearest"),  # 256
                nn.Conv2d(64, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                ResBlock(32),
                nn.Upsample(scale_factor=2, mode="nearest"),  # 512
                nn.Conv2d(32, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 3, 3, padding=1),
                nn.Sigmoid(),
            )
        elif decoder_type == "pixelshuffle":
            self.decoder = nn.Sequential(
                nn.Conv2d(16, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(inplace=True),
                ResBlock(64),
                nn.Conv2d(64, 32 * 4, 3, padding=1, bias=False),
                nn.PixelShuffle(2),  # 256
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                ResBlock(32),
                nn.Conv2d(32, 32 * 4, 3, padding=1, bias=False),
                nn.PixelShuffle(2),  # 512
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 3, 3, padding=1),
                nn.Sigmoid(),
            )
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")

    def forward(self, x):
        z = self.encoder(x)
        if self.training and self.decoder_type in ("bilinear", "latent8x"):
            z = z + 0.02 * torch.randn_like(z)
        return self.decoder(z)


class RealOnlyDataset(Dataset):
    def __init__(self, df, train=True):
        self.paths = df["path"].tolist()
        self.image_ids = df["image_id"].tolist()
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read {self.paths[idx]}")
        if self.train and random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        return t, self.image_ids[idx]


def recon_loss(pred, target):
    l1 = F.l1_loss(pred, target)
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad = F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)
    return l1 + 0.5 * grad


@torch.no_grad()
def eval_psnr(model, loader, device):
    model.eval()
    psnr_sum = 0.0
    n = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec = model(x)
        mse = F.mse_loss(rec.float(), x.float(), reduction="none").mean(dim=(1, 2, 3)).clamp_min(1e-8)
        psnr = -10.0 * torch.log10(mse)
        psnr_sum += psnr.sum().item()
        n += x.size(0)
    return psnr_sum / max(1, n)


@torch.no_grad()
def save_reconstructions(model, loader, out_dir: Path, device):
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    for x, iids in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec = model(x)
        rec_u8 = (rec.float().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        for img_rgb, iid in zip(rec_u8, iids):
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_dir / iid), img_bgr)


def make_preview(val_df, deconv_ckpt: Path, bilinear_ckpt: Path, out_jpg: Path, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = {}
    for name, cp in (("deconv", deconv_ckpt), ("bilinear", bilinear_ckpt)):
        m = ConvAE(name).to(device)
        m.load_state_dict(torch.load(cp, map_location=device, weights_only=False)["model"])
        m.eval()
        models[name] = m

    sample_df = val_df.sample(n=4, random_state=42).reset_index(drop=True)
    fig, axes = plt.subplots(4, 5, figsize=(13, 10.5), facecolor="white")
    titles = ["Original Real", "AE-Deconv Recon", "AE-Bilinear Recon", "5x |Deconv - Orig|", "5x |Bilinear - Orig|"]
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=10.5, fontweight="bold")

    with torch.no_grad():
        for i, row in sample_df.iterrows():
            bgr = cv2.imread(row["path"], cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            r_dec = models["deconv"](x)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            r_bil = models["bilinear"](x)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            orig = rgb.astype(np.float32) / 255.0
            d_dec = np.clip(np.abs(r_dec - orig) * 5.0, 0, 1)
            d_bil = np.clip(np.abs(r_bil - orig) * 5.0, 0, 1)

            psnr_d = -10.0 * math.log10(max(1e-8, float(np.mean((r_dec - orig) ** 2))))
            psnr_b = -10.0 * math.log10(max(1e-8, float(np.mean((r_bil - orig) ** 2))))

            for j, im in enumerate((orig, r_dec, r_bil, d_dec, d_bil)):
                axes[i, j].imshow(im)
                axes[i, j].axis("off")
            axes[i, 0].set_ylabel(row["image_id"], fontsize=8.5)
            axes[i, 1].set_xlabel(f"{psnr_d:.1f} dB", fontsize=8.5)
            axes[i, 2].set_xlabel(f"{psnr_b:.1f} dB", fontsize=8.5)

    fig.suptitle("From-Scratch Real-Only Autoencoder Reconstructions (Fold 0 Val Real)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    tmp_png = out_jpg.with_suffix(".png")
    fig.savefig(tmp_png, dpi=120)
    plt.close(fig)
    im = Image.open(tmp_png).convert("RGB")
    im.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    im.save(out_jpg, format="JPEG", quality=82, optimize=True)
    tmp_png.unlink(missing_ok=True)
    print(f"Saved preview {out_jpg} ({out_jpg.stat().st_size / 1024:.1f} KB)", flush=True)


def make_preview4(val_df, ckpt_dir: Path, out_jpg: Path, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("deconv", "bilinear", "latent8x", "pixelshuffle")
    models = {}
    for name in names:
        cp = ckpt_dir / f"ae_{name}_best.pt"
        m = ConvAE(name).to(device)
        m.load_state_dict(torch.load(cp, map_location=device, weights_only=False)["model"])
        m.eval()
        models[name] = m

    sample_df = val_df.sample(n=4, random_state=42).reset_index(drop=True)
    fig, axes = plt.subplots(4, 5, figsize=(13.5, 10.8), facecolor="white")
    titles = ["Original Real", "Deconv (4x)", "Bilinear (4x)", "Latent8x (SD-like)", "PixelShuffle (4x)"]
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=10.5, fontweight="bold")

    with torch.no_grad():
        for i, row in sample_df.iterrows():
            bgr = cv2.imread(row["path"], cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            orig = rgb.astype(np.float32) / 255.0
            axes[i, 0].imshow(orig)
            axes[i, 0].set_ylabel(row["image_id"], fontsize=8.5)
            axes[i, 0].set_xticks([]); axes[i, 0].set_yticks([])
            for j, name in enumerate(names, 1):
                rec = models[name](x)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                psnr = -10.0 * math.log10(max(1e-8, float(np.mean((rec - orig) ** 2))))
                axes[i, j].imshow(rec)
                axes[i, j].set_xlabel(f"{psnr:.1f} dB", fontsize=8.5)
                axes[i, j].set_xticks([]); axes[i, j].set_yticks([])

    fig.suptitle("4-Decoder From-Scratch Real-Only Autoencoder Bank (Fold 0 Val Real)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_jpg.with_suffix(".png")
    fig.savefig(tmp_png, dpi=120)
    plt.close(fig)
    im = Image.open(tmp_png).convert("RGB")
    im.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    im.save(out_jpg, format="JPEG", quality=82, optimize=True)
    tmp_png.unlink(missing_ok=True)
    print(f"Saved preview4 {out_jpg} ({out_jpg.stat().st_size / 1024:.1f} KB)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", choices=["deconv", "bilinear", "latent8x", "pixelshuffle", "preview", "preview4", "recon_val"], required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--out_root", type=str, default=str(ROOT / "outputs" / "batch2"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(SPLITS_CSV)
    tr_df = df[(df["label"] == 0) & (df["fold"] != 0)].reset_index(drop=True)
    va_df = df[(df["label"] == 0) & (df["fold"] == 0)].reset_index(drop=True)
    out_root = Path(args.out_root)

    if args.decoder == "preview":
        make_preview(
            va_df,
            out_root / "ae_ckpts" / "ae_deconv_best.pt",
            out_root / "ae_ckpts" / "ae_bilinear_best.pt",
            out_root / "ae_recon_preview.jpg",
            device,
        )
        return
    if args.decoder == "preview4":
        make_preview4(
            va_df,
            out_root / "ae_ckpts",
            ROOT / "outputs" / "batch3" / "ae4_preview.jpg",
            device,
        )
        return
    if args.decoder == "recon_val":
        va_loader = DataLoader(RealOnlyDataset(va_df, train=False), batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers, pin_memory=True)
        for name in ("deconv", "bilinear", "pixelshuffle"):
            cp = out_root / "ae_ckpts" / f"ae_{name}_best.pt"
            m = ConvAE(name).to(device)
            ckpt = torch.load(cp, map_location=device, weights_only=False)
            m.load_state_dict(ckpt["model"])
            recon_dir = out_root / "ae_recon_fold0" / name
            print(f"[AE-recon_val:{name}] Reconstructing {len(va_df)} fold0-val Real PNGs -> {recon_dir}...", flush=True)
            save_reconstructions(m, va_loader, recon_dir, device)
            n_png = len(list(recon_dir.glob("*.png")))
            print(f"  [{name}] total PNGs in {recon_dir}: {n_png}", flush=True)
        return

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    print(f"[AE-{args.decoder}] Real train={len(tr_df)}, Real val={len(va_df)}, epochs={args.epochs}", flush=True)

    tr_loader = DataLoader(RealOnlyDataset(tr_df, train=True), batch_size=args.batch_size, shuffle=True,
                           num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=True)
    tr_eval_loader = DataLoader(RealOnlyDataset(tr_df, train=False), batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
    va_loader = DataLoader(RealOnlyDataset(va_df, train=False), batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=True)

    model = ConvAE(args.decoder).to(device)
    print(f"  Params: {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    ckpt_dir = out_root / "ae_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = -1.0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        loss_sum = 0.0
        n = 0
        for x, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rec = model(x)
                loss = recon_loss(rec, x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        val_psnr = eval_psnr(model, va_loader, device)
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({"epoch": ep, "psnr": val_psnr, "model": model.state_dict()}, ckpt_dir / f"ae_{args.decoder}_best.pt")
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"  ep {ep:02d}/{args.epochs} | loss={loss_sum/n:.5f} | val_psnr={val_psnr:.2f} dB (best={best_psnr:.2f}) ({time.time()-t_ep:.1f}s)", flush=True)

    ckpt = torch.load(ckpt_dir / f"ae_{args.decoder}_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    recon_dir = out_root / "ae_recon_fold0" / args.decoder
    print(f"  Saving {len(tr_df)} reconstructed Real train PNGs to {recon_dir}...", flush=True)
    save_reconstructions(model, tr_eval_loader, recon_dir, device)
    print(f"DONE [AE-{args.decoder}] best_ep={ckpt['epoch']} val_psnr={best_psnr:.2f} dB total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
