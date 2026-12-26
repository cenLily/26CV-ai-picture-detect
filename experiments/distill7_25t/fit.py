"""Three-epoch B6 DenseNet refinement with pruned 25-model teacher (drop Multi-Scale ResNet).

Every hyperparameter, seed, initialization, augmentation/view order, loss, EMA, and calibration
matches experiments/distill7/fit.py identically; ONLY the teacher ensemble changes.
"""
import argparse
import copy
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from targets import HERE, INIT, ROOT, CONDS, WEIGHTS
from views import load, PairedViews
from train import evaluate, get_split_dfs, seed_everything
from dataset import ImageForensicDataset, apply_eval_condition


class OOFViews(Dataset):
    """Rotate through each image's three exact cached views once in three epochs."""
    def __init__(self, epoch, use_teacher=True):
        df = pd.read_csv(ROOT / "outputs/splits.csv")
        assert len(df) == 8000 and df.image_id.is_unique
        self.z = None
        if use_teacher:
            oof = pd.read_csv(HERE / "oof.csv")
            assert df.image_id.equals(oof.image_id) and df.fold.equals(oof.fold)
            self.z = oof[list(CONDS)].to_numpy(dtype=np.float32)
        self.paths = df.path.tolist()
        self.labels = df.label.tolist()
        self.view = (np.random.default_rng(42).permutation(len(df)) + epoch - 1) % 3

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        c = self.view[idx]
        img = apply_eval_condition(cv2.imread(self.paths[idx]), CONDS[c])
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        return x, self.labels[idx], self.z[idx, c] if self.z is not None else np.float32(0)


def read_teacher(epoch, ds):
    path = HERE / f"teacher_{epoch}.npz"
    for _ in range(180):
        if path.is_file():
            break
        time.sleep(3)
    with np.load(path) as cache:
        assert cache["ids"].tolist() == ds.image_ids
        return torch.from_numpy(cache["z"]), torch.from_numpy(cache["pixels"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fold0", "full"])
    parser.add_argument("--name")
    args = parser.parse_args()
    out = HERE / (args.name or args.mode)
    out.mkdir()
    seed_everything(42)
    is_full = args.mode == "full"
    alpha = 0.7
    temp = 2.0
    config = dict(
        model="densenet121_npr_srm",
        mode=args.mode,
        teacher="b6_drop_multiscale_25m",
        teacher_weights=WEIGHTS,
        init=str(INIT),
        seed=42,
        lr=[3e-5, 2e-5, 1e-5],
        batch=64,
        wd=0.02,
        temperature=temp,
        alpha=alpha,
        ema=0.995,
        smoothed=[0.025, 0.975],
        epochs=3,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    net = load(INIT).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    assert sum(p.numel() for p in net.parameters()) == 7005281
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"][0], weight_decay=config["wd"])
    for epoch, lr in enumerate(config["lr"], 1):
        ds = OOFViews(epoch, use_teacher=True) if is_full else PairedViews(epoch)
        if args.mode == "fold0":
            soft, pixels = read_teacher(epoch, ds)
        for g in opt.param_groups:
            g["lr"] = lr
        loader = DataLoader(ds, 64, shuffle=True, num_workers=8, pin_memory=True,
                            generator=torch.Generator().manual_seed(42 + epoch))
        start = time.perf_counter()
        losses = []
        for step, (raw, y, aux) in enumerate(loader):
            if args.mode == "fold0":
                assert torch.equal(raw[:, :, ::32, ::32], pixels[aux])
                aux = soft[aux]
            x = raw.cuda(non_blocking=True).float().div_(255)
            y = y.float().cuda(non_blocking=True) * 0.95 + 0.025
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = net(x).float()
            hard = F.binary_cross_entropy_with_logits(z, y)
            teacher = torch.sigmoid(aux.cuda(non_blocking=True).float() / temp)
            kd = F.binary_cross_entropy_with_logits(z / temp, teacher) * temp**2
            loss = (1 - alpha) * hard + alpha * kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - config["ema"])
                for a, b in zip(ema.buffers(), net.buffers()):
                    a.copy_(b)
            losses.append([loss.item(), hard.item()])
            if step % 40 == 0:
                print(epoch, step, losses[-1], round(time.perf_counter() - start, 2), flush=True)
        record = dict(epoch=epoch, lr=lr, seconds=round(time.perf_counter() - start, 2),
                      loss=np.mean(losses, axis=0).tolist(), seen=len(losses) * 64)
        print(record, flush=True)
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        torch.save(dict(epoch=epoch, model=ema.state_dict(), args=config), out / f"ep{epoch}.pt")

    if not is_full:
        _, val = get_split_dfs("fold0")
        stats = {}
        for cond in CONDS:
            loader = DataLoader(ImageForensicDataset(val, mode="val", condition=cond),
                                64, num_workers=8, pin_memory=True)
            metrics, ids, labels, probs, _ = evaluate(ema, loader, "cuda")
            stats[cond] = metrics
            print(cond, metrics["bal_acc"], metrics["auroc"], flush=True)
            pd.DataFrame(dict(image_id=ids, label=labels, prob=probs)).to_csv(
                out / f"{cond}.csv", index=False)
        (out / "validation.json").write_text(json.dumps(stats, indent=2))
    print("DONE", args.mode, flush=True)


if __name__ == "__main__":
    main()
