"""Build one soft logit per (training image, evaluation condition) from B6."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/batch6")]
from summarize_batch6_final import FAMILIES_8, CONDS, to_logit

WEIGHTS = dict(dn=.1, mdn=.1, pt16=.2, l2=.2/3, l3=.2/3, l4=.2/3, serx=.2, rgb=.2)
INIT = next(x[3] for x in FAMILIES_8 if x[0] == "mdn") / "best.pt"


def build():
    split = pd.read_csv(ROOT / "outputs/splits.csv").set_index("image_id")
    assert split.index.is_unique and len(split) == 8000 and set(split.fold) == set(range(5))
    assert len(FAMILIES_8) == 8 and {r[0] for r in FAMILIES_8} == set(WEIGHTS)
    result = []
    for fold in range(5):
        labels = split.loc[split.fold == fold, "label"].sort_index()
        assert len(labels) == 1600 and labels.sum() == 800
        target = pd.DataFrame(0., index=labels.index, columns=CONDS)
        for key, _, _, first, other, name, _ in FAMILIES_8:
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
    print("OOF correct", {c: int(((targets[c] >= 0) == split.label).sum()) for c in CONDS})
    return targets


if __name__ == "__main__":
    build().to_csv(HERE / "oof.csv", mode="x")
