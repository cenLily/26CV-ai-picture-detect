import os
import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from models import build_model

cv2.setNumThreads(0)

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1]))
TEST_ZIP = ROOT / "data" / "raw" / "test.zip"
SAMPLE_CSV = ROOT / "data" / "raw" / "sample_submission.csv"


class ZipTestDataset(Dataset):
    def __init__(self, image_ids, member_map, zip_path, size=512):
        self.image_ids = list(image_ids)
        self.member_map = member_map
        self.zip_path = str(zip_path)
        self.size = size
        self._zf = None

    def _get_zf(self):
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path, "r")
        return self._zf

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        iid = self.image_ids[idx]
        data = self._get_zf().read(self.member_map[iid])
        arr = np.frombuffer(data, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to decode test image: {iid}")
        if img_bgr.shape[0] != self.size or img_bgr.shape[1] != self.size:
            img_bgr = cv2.resize(img_bgr, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div_(255.0)
        return tensor, iid


def np_sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


@torch.no_grad()
def predict_single_ckpt(ckpt_path, loader, device, tta=False, tta4=False):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["args"]["model"]
    model = build_model(model_name).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    logits_all = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = model(x)
            if tta4:
                z_h = model(torch.flip(x, dims=[-1]))
                z_v = model(torch.flip(x, dims=[-2]))
                z_r = model(torch.rot90(x, 1, dims=[-2, -1]))
                z = 0.25 * (z + z_h + z_v + z_r)
            elif tta:
                z = 0.5 * (z + model(torch.flip(x, dims=[-1])))
        logits_all.append(z.float().cpu().numpy())
    return np.concatenate(logits_all), model_name, ckpt.get("epoch", -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta4", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_probs", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub_df = pd.read_csv(SAMPLE_CSV)
    id_col = sub_df.columns[0]
    lbl_col = sub_df.columns[1]
    image_ids = sub_df[id_col].tolist()

    with zipfile.ZipFile(TEST_ZIP, "r") as zf:
        member_map = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if "__MACOSX" in info.filename or name.startswith("."):
                continue
            member_map[name] = info.filename

    missing = [iid for iid in image_ids if iid not in member_map]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} IDs in test.zip, e.g. {missing[:3]}")

    ds = ZipTestDataset(image_ids, member_map, TEST_ZIP, size=512)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    logit_list = []
    tta_mode = "ltta4" if args.tta4 else ("ltta2" if args.tta else "off")
    for cp in args.ckpts:
        logits, mname, ep = predict_single_ckpt(cp, loader, device, tta=args.tta, tta4=args.tta4)
        probs = np_sigmoid(logits)
        q = np.quantile(probs, [0.1, 0.25, 0.5, 0.75, 0.9])
        print(
            f"  [{Path(cp).parent.parent.name}/{Path(cp).parent.name}] model={mname} ep={ep} tta={tta_mode} | "
            f"fake={(probs >= 0.5).sum()}/{len(probs)} ({(probs >= 0.5).mean():.3f}) | "
            f"mean={probs.mean():.3f} q=[{q[0]:.3f},{q[1]:.3f},{q[2]:.3f},{q[3]:.3f},{q[4]:.3f}]",
            flush=True,
        )
        logit_list.append(logits)

    ens_logits = np.mean(logit_list, axis=0)
    ens_probs = np_sigmoid(ens_logits)
    preds = (ens_logits >= 0.0).astype(int)
    q = np.quantile(ens_probs, [0.1, 0.25, 0.5, 0.75, 0.9])

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({id_col: image_ids, lbl_col: preds})
    out_df.to_csv(out_path, index=False)

    if args.save_probs:
        prob_df = pd.DataFrame({
            id_col: image_ids,
            "prob": np.round(ens_probs, 6),
            lbl_col: preds,
            "logit": np.round(ens_logits, 6),
        })
        prob_df.to_csv(out_path.with_suffix(".probs.csv"), index=False)

    print(
        f"SAVED {out_path} ({len(out_df)} rows, mode={tta_mode}) | "
        f"pred_fake={preds.sum()}/{len(preds)} ({preds.mean():.3f}) | "
        f"mean_prob={ens_probs.mean():.3f} q=[{q[0]:.3f},{q[1]:.3f},{q[2]:.3f},{q[3]:.3f},{q[4]:.3f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
