"""Report matched results from fold0 only. The full-data refit has no held-out rows."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from targets import CONDS, HERE, INIT
from train import get_split_dfs


def main():
    _, df = get_split_dfs("fold0")
    truth = df.set_index("image_id").label.sort_index()
    assert len(truth) == 1600 and truth.sum() == 800
    init = pd.read_csv(INIT.parent / "val_preds.csv")
    rows = []
    for c in CONDS:
        data = {"initial": init[init.condition == c]}
        for name in ["control", "fold0"]:
            data[name] = pd.read_csv(HERE / name / f"{c}.csv")
        results = {}
        for name, frame in data.items():
            frame = frame.set_index("image_id").sort_index()
            assert truth.index.equals(frame.index) and np.array_equal(truth, frame.label)
            assert frame.prob.between(0, 1).all()
            y = truth.to_numpy()
            p = frame.prob.to_numpy()
            right = (p >= .5) == y
            results[name] = right
            record = dict(condition=c, model=name, n=len(y), correct=int(right.sum()),
                          bal_acc=balanced_accuracy_score(y, p >= .5),
                          auc=round(roc_auc_score(y, p), 6))
            for other in ("initial", "control"):
                if other in results and other != name:
                    record["gained_vs_"+other] = int(np.sum(right & ~results[other]))
                    record["lost_vs_"+other] = int(np.sum(~right & results[other]))
            rows.append(record)
            print(json.dumps(record))
    pd.DataFrame(rows).to_csv(HERE / "paired.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
