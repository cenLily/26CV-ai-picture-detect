"""Run from the server project root. Emit JSON lines to stdout only."""
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = ["src", "src/batch6", "src/batch7"]
from infer_test import SAMPLE_CSV, TEST_ZIP, ZipTestDataset
from models import build_model
from summarize_batch6_final import CONDS, FAMILIES_8, ROOT
from summarize_batch7 import FAMILIES_11, NEW_KEYS

families = ([row for row in FAMILIES_11 if row[0] in NEW_KEYS]
            if "--extra" in sys.argv else FAMILIES_8)


def validation():
    for fold in range(5):
        ref = None
        columns = {}
        for key, _, _, first, other, name, _ in families:
            folder = first if fold == 0 else other / f"fold{fold}" / name
            df = pd.read_csv(folder / "val_preds.csv").set_index(
                ["condition", "image_id"]).sort_index()
            assert df.index.is_unique
            if ref is None:
                ref = df.label
            assert ref.equals(df.label)
            columns[key] = df.prob
        for cond in CONDS:
            block = pd.DataFrame(columns).loc[cond]
            print(json.dumps(dict(fold=fold, condition=cond, ids=block.index.tolist(),
                                  labels=ref.loc[cond].tolist(),
                                  probs=block.to_dict(orient="list"))))


@torch.no_grad()
def main():
    ids = pd.read_csv(SAMPLE_CSV).iloc[:, 0].tolist()
    with zipfile.ZipFile(TEST_ZIP) as zf:
        members = {Path(n).name: n for n in zf.namelist() if "__MACOSX" not in n}
    ds = ZipTestDataset(ids, members, TEST_ZIP, size=512)
    # Cache the same ordered batches as infer_test.py; exclude decoding from timing.
    batches = [x.cuda() for x, _ in torch.utils.data.DataLoader(ds, 64, num_workers=4)]
    print(json.dumps(dict(ids=ids, gpu=torch.cuda.get_device_name(), torch=torch.__version__)), flush=True)
    for fold in range(5):
        for key, _, _, first, other, name, _ in families:
            folder = first if fold == 0 else other / f"fold{fold}" / name
            path = folder / "best.pt"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            model = build_model(ckpt["args"]["model"])
            model.load_state_dict(ckpt["model"], strict=True)
            model.cuda().eval()
            params = sum(p.numel() for p in model.parameters())

            def predict(x):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return (0.5 * (model(x) + model(x.flip(-1)))).float()

            predict(batches[0])
            torch.cuda.synchronize()
            start = time.perf_counter()
            logits = torch.cat([predict(x) for x in batches]).cpu().numpy()
            elapsed = time.perf_counter() - start
            assert logits.shape == (len(ids),) and np.isfinite(logits).all()
            print(json.dumps(dict(key=key, fold=fold, path=str(path.relative_to(ROOT)),
                                  params=params, size=path.stat().st_size, seconds=elapsed,
                                  logits=logits.tolist())), flush=True)
            print(f"{fold} {key} {elapsed:.2f}s", file=sys.stderr, flush=True)
            del model, ckpt


if __name__ == "__main__":
    validation() if "--validation" in sys.argv else main()
