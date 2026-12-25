"""Verify the full-data ablation using the project server's saved inputs and outputs."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from fit import OOFViews
from targets import HERE, ROOT, CONDS
from calibration_utils import otsu_threshold


def check_training():
    configs = [json.loads((HERE / run / "config.json").read_text())
               for run in ("full", "full_control")]
    assert [c["alpha"] for c in configs] == [.7, 0.]
    assert {k for k in configs[0] if configs[0][k] != configs[1][k]} == {"mode", "alpha"}
    assert set(configs[0]) == set(configs[1])
    views = []
    for ep in (1, 2, 3):
        a, b = OOFViews(ep), OOFViews(ep, use_teacher=False)
        assert b.z is None and a.paths == b.paths and a.labels == b.labels
        assert np.array_equal(a.view, b.view)
        views.append(a.view)
        # Reconstruct the sampler's order. Both loaders use the same explicit generator.
        def order(ds):
            loader = torch.utils.data.DataLoader(ds, 64, shuffle=True, num_workers=8,
                generator=torch.Generator().manual_seed(42+ep))
            # DataLoader draws its worker base seed before consuming the sampler.
            torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
            return np.array(list(loader.batch_sampler))
        ix = order(a)
        assert np.array_equal(ix, order(b)) and ix.shape == (125, 64)
        for i in ix[0, :6]:
            assert torch.equal(a[int(i)][0], b[int(i)][0])
        print("epoch", ep, "view counts", np.bincount(a.view).tolist(),
              "order SHA256", hashlib.sha256(ix.tobytes()).hexdigest())
    assert np.all(np.sort(views, axis=0) == np.arange(3)[:, None])
    print("All 8,000 images covered in", list(CONDS))


def check_predictions():
    ids = pd.read_csv(ROOT / "data/raw/sample_submission.csv").image_id
    assert len(ids) == 1000 and ids.is_unique
    pairs = [("control", "fold0"), ("full_control", "full")]
    for control, kd in pairs:
        labels, scores = [], []
        for mode in (control, kd):
            key = "kd7_" + mode
            frame = pd.read_csv(ROOT / "release" / key / (key + ".csv"))
            z = pd.read_csv(HERE / (key + "_scores.csv"))
            assert ids.equals(frame.image_id) and ids.equals(z.image_id)
            assert list(frame.columns) == ["image_id", "label"] and set(frame.label) == {0, 1}
            t = otsu_threshold(z.logit.tolist())
            assert np.array_equal(z.logit >= t, frame.label)
            labels.append(frame.label.to_numpy())
            scores.append(z.logit)
            print(mode, "threshold", t, "positive", int(frame.label.sum()))
        a, b = labels
        print(control, "to", kd, "real to fake", int((a < b).sum()), "fake to real",
              int((a > b).sum()), "rank correlation", round(scores[0].corr(scores[1], method="spearman"), 6))


if __name__ == "__main__":
    check_training()
    check_predictions()
