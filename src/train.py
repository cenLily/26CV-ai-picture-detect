import argparse
import copy
import csv
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from dataset import ImageForensicDataset
from models import RealCentricLoss, apply_spectral_band_dropout, build_model

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1]))
SPLITS_CSV = ROOT / "outputs" / "splits.csv"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(labels, probs, clusters):
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    clusters = np.asarray(clusters, dtype=int)
    preds = (probs >= 0.5).astype(int)

    acc = float(accuracy_score(labels, preds))
    bal_acc = float(balanced_accuracy_score(labels, preds))
    auroc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) == 2 else float("nan")

    pos = labels == 1
    neg = labels == 0
    fake_recall = float((preds[pos] == 1).mean()) if pos.any() else float("nan")
    real_spec = float((preds[neg] == 0).mean()) if neg.any() else float("nan")
    pred_fake_rate = float(preds.mean())

    per_cluster = {}
    for cid in sorted(np.unique(clusters)):
        m = clusters == cid
        mc_pos = m & pos
        per_cluster[f"C{int(cid)}"] = {
            "n": int(m.sum()),
            "acc": round(float((preds[m] == labels[m]).mean()), 4),
            "fake_n": int(mc_pos.sum()),
            "fake_recall": round(float((preds[mc_pos] == 1).mean()), 4) if mc_pos.any() else None,
        }

    return {
        "acc": round(acc, 4),
        "bal_acc": round(bal_acc, 4),
        "auroc": round(auroc, 4) if not math.isnan(auroc) else None,
        "fake_recall": round(fake_recall, 4) if not math.isnan(fake_recall) else None,
        "real_spec": round(real_spec, 4) if not math.isnan(real_spec) else None,
        "pred_fake_rate": round(pred_fake_rate, 4),
        "per_cluster": per_cluster,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_labels, all_probs, all_clusters, all_ids = [], [], [], []
    for x, y, c, ids in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            probs = torch.sigmoid(logits)
        all_labels.extend(y.numpy().tolist())
        all_probs.extend(probs.float().cpu().numpy().tolist())
        all_clusters.extend(c.numpy().tolist())
        all_ids.extend(list(ids))
    metrics = compute_metrics(all_labels, all_probs, all_clusters)
    return metrics, all_ids, all_labels, all_probs, all_clusters


def get_split_dfs(split_name: str):
    df = pd.read_csv(SPLITS_CSV)
    if split_name.startswith("fold"):
        fold_idx = int(split_name[4:])
        val_mask = df["fold"] == fold_idx
    elif split_name == "leave_c2":
        val_mask = df["cluster"] == 2
    elif split_name == "leave_c3":
        val_mask = df["cluster"] == 3
    else:
        raise ValueError(f"Unknown split: {split_name}")
    return df[~val_mask].reset_index(drop=True), df[val_mask].reset_index(drop=True)


def lr_lambda(epoch: int, total_epochs: int, warmup_epochs: int = 4, min_ratio: float = 0.01):
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", required=True)
    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "resnet34_nostride",
            "resnet34_npr",
            "resnet50_npr",
            "resnet50_rgb",
            "resnet50_l2_npr",
            "resnet50_l2_npr_srm",
            "resnet50_l3_npr",
            "resnet50_l3_npr_srm",
            "densenet121_npr_srm",
            "densenet121_rgb",
            "freq_ycbcr_cnn",
            "patch16_r18_npr_srm",
            "convnext_tiny",
            "convnext_tiny_s1_npr_srm",
            "seresnext50_npr_srm",
            "seresnext50_rgb",
        ],
    )
    parser.add_argument("--aug", required=True, choices=["clean", "native_jpeg", "native_mild", "antishortcut"])
    parser.add_argument("--split", required=True, choices=["fold0", "fold1", "fold2", "fold3", "fold4", "leave_c2", "leave_c3"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=2e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--real_centric_weight", type=float, default=0.0)
    parser.add_argument("--patch_loss_weight", type=float, default=0.15)
    parser.add_argument("--ae_dirs", type=str, default="")
    parser.add_argument("--ae_prob", type=float, default=0.0)
    parser.add_argument("--ema_decay", type=float, default=0.0)
    parser.add_argument("--out_root", type=str, default=str(ROOT / "outputs" / "batch1"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_root) / args.split / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    train_df, val_df = get_split_dfs(args.split)
    print(f"[{args.split}/{args.exp_name}] model={args.model} aug={args.aug} train={len(train_df)} val={len(val_df)} device={device}", flush=True)

    ae_dirs = [d.strip() for d in args.ae_dirs.split(",") if d.strip()]
    train_ds = ImageForensicDataset(train_df, mode="train", aug=args.aug, ae_dirs=ae_dirs, ae_prob=args.ae_prob)
    val_ds = ImageForensicDataset(val_df, mode="val", condition="clean")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = build_model(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params / 1e6:.2f}M", flush=True)

    ema_model = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        print(f"  Using EMA decay={args.ema_decay}", flush=True)

    feat_dim = 2048 if args.model == "resnet50_npr" else 512
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = 4 if args.epochs >= 8 else 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda ep: lr_lambda(ep, args.epochs, warmup_epochs=warmup, min_ratio=1e-5 / args.lr)
    )
    criterion = nn.BCEWithLogitsLoss()
    rc_loss_fn = (
        RealCentricLoss(dim=feat_dim, margin=0.4, momentum=0.95).to(device)
        if args.real_centric_weight > 0.0
        else None
    )
    if rc_loss_fn is not None:
        print(f"  Using RealCentricLoss dim={feat_dim} weight={args.real_centric_weight}", flush=True)

    best_key = (-1.0, -1.0)
    best_epoch = -1
    history_path = out_dir / "history.csv"
    t_start = time.time()

    with open(history_path, "w", newline="", encoding="utf-8") as hf:
        writer = csv.DictWriter(
            hf,
            fieldnames=["epoch", "lr", "train_loss", "val_acc", "val_bal_acc", "val_auroc", "val_fake_recall", "val_real_spec", "sec"],
        )
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            loss_sum = 0.0
            n_seen = 0
            for step, (x, y, _, _) in enumerate(train_loader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                if args.aug == "antishortcut":
                    x = apply_spectral_band_dropout(x, p=0.40)
                y_smooth = y * 0.95 + 0.025

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if getattr(model, "is_truncated_spatial", False) and args.patch_loss_weight > 0.0:
                        logits, patch_logits = model(x, return_patch_logits=True)
                        bce = criterion(logits, y_smooth)
                        p_target = y_smooth.unsqueeze(1).expand_as(patch_logits)
                        loss = bce + args.patch_loss_weight * criterion(patch_logits, p_target)
                    elif rc_loss_fn is not None:
                        logits, feat = model(x, return_feat=True)
                        bce = criterion(logits, y_smooth)
                        rc = rc_loss_fn(feat, y)
                        loss = bce + args.real_centric_weight * rc
                    else:
                        logits = model(x)
                        loss = criterion(logits, y_smooth)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step}: {loss.item()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                if ema_model is not None:
                    with torch.no_grad():
                        d = args.ema_decay
                        for ep_param, mp in zip(ema_model.parameters(), model.parameters()):
                            ep_param.mul_(d).add_(mp, alpha=1.0 - d)
                        for eb, mb in zip(ema_model.buffers(), model.buffers()):
                            eb.copy_(mb)

                loss_sum += loss.item() * x.size(0)
                n_seen += x.size(0)
                if args.smoke and step >= 1:
                    break

            scheduler.step()
            train_loss = loss_sum / max(1, n_seen)

            if args.smoke:
                print(f"  SMOKE epoch {epoch}: loss={train_loss:.4f} sec={time.time() - t_ep:.2f}s", flush=True)
                return

            eval_target = ema_model if ema_model is not None else model
            metrics, _, _, _, _ = evaluate(eval_target, val_loader, device)
            sec = time.time() - t_ep
            cur_lr = optimizer.param_groups[0]["lr"]
            auroc_val = metrics["auroc"] if metrics["auroc"] is not None else -1.0
            row = {
                "epoch": epoch,
                "lr": f"{cur_lr:.6g}",
                "train_loss": round(train_loss, 5),
                "val_acc": metrics["acc"],
                "val_bal_acc": metrics["bal_acc"],
                "val_auroc": metrics["auroc"],
                "val_fake_recall": metrics["fake_recall"],
                "val_real_spec": metrics["real_spec"],
                "sec": round(sec, 2),
            }
            writer.writerow(row)
            hf.flush()

            key = (metrics["bal_acc"], auroc_val)
            if key > best_key:
                best_key = key
                best_epoch = epoch
                payload = {"epoch": epoch, "model": eval_target.state_dict(), "args": vars(args)}
                if rc_loss_fn is not None:
                    payload["rc_center"] = rc_loss_fn.center.detach().cpu()
                torch.save(payload, out_dir / "best.pt")

            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or epoch == best_epoch:
                print(
                    f"  ep {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
                    f"acc={metrics['acc']:.4f} bal={metrics['bal_acc']:.4f} auc={auroc_val:.4f} "
                    f"tpr={metrics['fake_recall']:.4f} tnr={metrics['real_spec']:.4f} "
                    f"({sec:.1f}s){' *' if epoch == best_epoch else ''}",
                    flush=True,
                )

    # Final evaluation of best checkpoint across clean / jpeg60 / resize75_q60
    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    eval_results = {}
    pred_rows = []
    for cond in ("clean", "jpeg60", "resize75_q60"):
        cond_ds = ImageForensicDataset(val_df, mode="val", condition=cond)
        cond_loader = DataLoader(
            cond_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        m, ids, labels, probs, clusters = evaluate(model, cond_loader, device)
        eval_results[cond] = m
        for iid, lbl, clu, prob in zip(ids, labels, clusters, probs):
            pred_rows.append({"condition": cond, "image_id": iid, "label": int(lbl), "cluster": int(clu), "prob": round(float(prob), 6)})

    pd.DataFrame(pred_rows).to_csv(out_dir / "val_preds.csv", index=False)
    summary = {
        "split": args.split,
        "exp_name": args.exp_name,
        "model": args.model,
        "aug": args.aug,
        "params_m": round(n_params / 1e6, 2),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "total_sec": round(time.time() - t_start, 1),
        "results": eval_results,
    }
    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"DONE [{args.split}/{args.exp_name}] best_ep={best_epoch} | "
        f"clean bal={eval_results['clean']['bal_acc']:.4f} auc={eval_results['clean']['auroc']} | "
        f"q60 bal={eval_results['jpeg60']['bal_acc']:.4f} | "
        f"res75+q60 bal={eval_results['resize75_q60']['bal_acc']:.4f} | "
        f"total={summary['total_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
