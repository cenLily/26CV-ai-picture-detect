"""Generate one independent submission from one 7M checkpoint, with B6 ltta2."""
import argparse
import csv
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE/"src"), str(HERE.parents[1]/"src")])
from calibration_utils import otsu_threshold
from infer_test import ZipTestDataset
from models import build_model


@torch.no_grad()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("--checkpoint", type=Path, default=HERE/"student.pt")
    args.add_argument("--data", type=Path, default=Path("data/raw"))
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--scores", type=Path)
    a = args.parse_args()
    if a.out.exists() or (a.scores and a.scores.exists()):
        raise FileExistsError("Specify new output paths")
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    assert ckpt["args"]["model"] == "densenet121_npr_srm"
    net = build_model(ckpt["args"]["model"])
    net.load_state_dict(ckpt["model"])
    net.cuda().eval()
    n = sum(p.numel() for p in net.parameters())
    assert n == 7005281
    with (a.data/"sample_submission.csv").open(encoding="utf-8-sig") as f:
        ids = [r["image_id"] for r in csv.DictReader(f)]
    assert len(set(ids)) == len(ids) == 1000
    path = a.data/"test.zip"
    with zipfile.ZipFile(path) as zf:
        members = {Path(n).name: n for n in zf.namelist() if "__MACOSX" not in n}
    ds = ZipTestDataset(ids, members, path)
    batches = [x.cuda() for x, _ in torch.utils.data.DataLoader(ds, 64, num_workers=4)]
    def score(x):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return (.5*(net(x)+net(x.flip(-1)))).float()
    score(batches[0])
    torch.cuda.synchronize()
    start = time.perf_counter()
    z = torch.cat([score(x) for x in batches]).cpu().numpy().astype(float)
    elapsed = time.perf_counter()-start
    assert z.shape == (1000,) and np.isfinite(z).all()
    t = otsu_threshold(z.tolist())
    labels = (z >= t).astype(int)
    print(json.dumps(dict(checkpoint=str(a.checkpoint), epoch=ckpt["epoch"], params=n,
                          threshold=t, fake=int(labels.sum()), seconds=round(elapsed, 4))))
    if a.scores:
        with a.scores.open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "logit"])
            w.writerows(zip(ids, z))
    if labels.sum() >= 890 or labels.sum() <= 110:
        raise RuntimeError("Calibration near search boundary. Review scores before submitting.")
    with a.out.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "label"])
        w.writerows(zip(ids, labels))


if __name__ == "__main__":
    main()
