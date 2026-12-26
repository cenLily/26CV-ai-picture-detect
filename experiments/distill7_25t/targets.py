"""Build one soft logit per (training image, evaluation condition) from pruned 25-model B6 (drop Multi-Scale ResNet)."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/batch6")]
from summarize_batch6_final import FAMILIES_8, CONDS, to_logit

# Pruned B6 (b6_drop_multiscale, Public LB 0.79900): drop l2, l3, l4 (0.20 total), renormalize 4 surviving super-families to 0.25 each.
WEIGHTS = dict(dn=0.125, mdn=0.125, pt16=0.25, serx=0.25, rgb=0.25)
FAMILIES_TEACHER = [r for r in FAMILIES_8 if r[0] in WEIGHTS]
INIT = next(x[3] for x in FAMILIES_8 if x[0] == "mdn") / "best.pt"


def build():
    split = pd.read_csv(ROOT / "outputs/splits.csv").set_index("image_id")
    assert split.index.is_unique and len(split) == 8000 and set(split.fold) == set(range(5))
    assert len(FAMILIES_TEACHER) == 5 and {r[0] for r in FAMILIES_TEACHER} == set(WEIGHTS)
    assert math.isclose(sum(WEIGHTS.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    result = []
    for fold in range(5):
        labels = split.loc[split.fold == fold, "label"].sort_index()
        assert len(labels) == 1600 and labels.sum() == 800
        target = pd.DataFrame(0., index=labels.index, columns=CONDS)
        for key, _, _, first, other, name, _ in FAMILIES_TEACHER:
            folder = first if fold == 0 else other / f"fold{fold}" / name
            df = pd.read_csv(folder / "val_preds.csv")
            assert len(df) == 4800
            for cond in CONDS:
                part = df[df.condition == cond].set_index("image_id").sort_index()
                assert part.index.equals(labels.index) and np.array_equal(part.label, labels)
                assert part.prob.between(0, 1).all()
                target[cond] += WEIGHTS[key] * to_logit(part.prob.to_numpy(dtype=float))
        target["fold"] = fold
        result.append(target)
    targets = pd.concat(result).loc[split.index]
    assert np.array_equal(targets.fold, split.fold)
    print("25-model OOF correct", {c: int(((targets[c] >= 0) == split.label).sum()) for c in CONDS})
    return targets


if __name__ == "__main__":
    build().to_csv(HERE / "oof.csv", mode="x")
