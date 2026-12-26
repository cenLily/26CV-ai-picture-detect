"""Generate fold0-only 25-model (5 surviving fold0 teachers) logits on the exact views used by distill7."""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from targets import HERE, INIT, ROOT, FAMILIES_TEACHER, WEIGHTS
from dataset import ImageForensicDataset
from models import build_model
from train import get_split_dfs, seed_everything


def load(path):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    assert ckpt["args"]["split"] == "fold0"
    model = build_model(ckpt["args"]["model"])
    model.load_state_dict(ckpt["model"])
    return model.cuda().eval()


class PairedViews(ImageForensicDataset):
    """Match native_mild + AE sampling with a stable per-image RNG (identical to distill7)."""
    def __init__(self, epoch):
        conf = json.loads(INIT.with_name("config.json").read_text())
        df, val = get_split_dfs("fold0")
        assert len(df) == 6400 and set(df.image_id).isdisjoint(val.image_id)
        super().__init__(df, mode="train", aug="native_mild",
                         ae_dirs=conf["ae_dirs"].split(","), ae_prob=conf["ae_prob"])
        self.epoch = epoch
        assert [len(p) for p in self.ae_pools] == [3200] * 3

    def __getitem__(self, idx):
        rng = np.random.default_rng([42, self.epoch, idx])
        path = self.paths[idx]
        if self.labels[idx] and rng.random() < self.ae_prob:
            pool = self.ae_pools[int(rng.integers(len(self.ae_pools)))]
            path = pool[int(rng.integers(len(pool)))]
        img = self._augment_native_mild(cv2.imread(path), rng)
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        return x, self.labels[idx], idx


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    seed_everything(42)
    teachers = {k: load(first / "best.pt") for k, _, _, first, *_ in FAMILIES_TEACHER}
    assert set(teachers) == set(WEIGHTS) and len(teachers) == 5
    for epoch in args.epochs:
        out = HERE / f"teacher_{epoch}.npz"
        if out.exists():
            raise FileExistsError(out)
        start = time.perf_counter()
        loader = DataLoader(PairedViews(epoch), batch_size=64, num_workers=8, pin_memory=True)
        scores, pixels = [], []
        for step, (raw, _, idx) in enumerate(loader):
            assert torch.equal(idx, torch.arange(step*64, (step+1)*64))
            pixels.append(raw[:, :, ::32, ::32].numpy())
            x = raw.cuda(non_blocking=True).float().div_(255)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = sum(WEIGHTS[k] * model(x).float() for k, model in teachers.items())
            scores.append(z.cpu().numpy())
            if step % 25 == 0:
                print(epoch, step, "seconds", round(time.perf_counter()-start, 1), flush=True)
        z = np.concatenate(scores)
        px = np.concatenate(pixels)
        assert z.shape == (6400,) and np.isfinite(z).all()

        # Verify 100% pixel-identical views against distill7 reference cache
        ref_path = ROOT / "experiments" / "distill7" / f"teacher_{epoch}.npz"
        if ref_path.is_file():
            with np.load(ref_path) as ref:
                assert ref["ids"].tolist() == list(loader.dataset.image_ids), "ID mismatch vs distill7"
                assert np.array_equal(px, ref["pixels"]), f"Pixel mismatch vs distill7 epoch {epoch}"
                corr = float(np.corrcoef(z, ref["z"])[0, 1])
                print(f"Verified exact pixel match vs distill7 ep{epoch} | teacher logit r={corr:.6f}", flush=True)

        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, z=z, pixels=px, ids=loader.dataset.image_ids)
        tmp.replace(out)
        print("Saved", out, round(time.perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    main()
