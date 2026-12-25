"""Compare single-fold candidates with B6. Inputs are collect.py JSONL files."""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from calibration_utils import otsu_threshold

GRAND = dict(dn=.1, mdn=.1, pt16=.2, l2=.2/3, l3=.2/3, l4=.2/3, serx=.2, rgb=.2)
MILD = dict(rgb=1/3, serx=1/3, mdn=1/3)
CONDS = ("clean", "jpeg60", "resize75_q60")
FOLDS = range(5)
KEYS = [*GRAND, "dn_rgb", "l3_m", "serx_rgb"]
EXPORT = {"mdn": "single7", "mdn+l2+dn_rgb": "slim15", "dn+l2+serx+rgb": "slim58"}


def read_lines(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from map(json.loads, f)


def historical(ids, name):
    path = ROOT / "outputs/submissions/batch6" / f"b6_{name}_otsu.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert ids == [r["image_id"] for r in rows]
    return np.array([int(r["label"]) for r in rows])


def load_validation(path, extra):
    blocks = {(r["condition"], r["fold"]): r for r in read_lines(path)}
    for r in read_lines(extra):
        block = blocks[r["condition"], r["fold"]]
        assert block["ids"] == r["ids"] and block["labels"] == r["labels"]
        block["probs"].update(r["probs"])
    labels = []
    probs = {k: [] for k in KEYS}
    for fold in FOLDS:
        ref = blocks["clean", fold]
        assert len(ref["ids"]) == 1600 and sum(ref["labels"]) == 800
        labels.append(ref["labels"])
        for c in CONDS:
            b = blocks[c, fold]
            assert b["ids"] == ref["ids"] and b["labels"] == ref["labels"]
            for k in KEYS:
                probs[k].append(b["probs"][k])
    assert len({i for f in FOLDS for i in blocks["clean", f]["ids"]}) == 8000
    logits = {}
    for k, p in probs.items():
        p = np.clip(np.reshape(p, (5, 3, 1600)), 1e-6, 1 - 1e-6)
        logits[k] = np.log(p / (1 - p))
    return np.array(labels)[:, None, :], logits


def specs():
    yield "grand", GRAND
    for count in range(1, 6):
        for keys in itertools.combinations(KEYS, count):
            yield "+".join(keys), dict.fromkeys(keys, 1/count)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("test", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("extra_test", type=Path)
    parser.add_argument("extra_validation", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    lines = read_lines(args.test)
    info = next(lines)
    ids = info["ids"]
    extra = read_lines(args.extra_test)
    assert next(extra)["ids"] == info["ids"]
    models = {(r["key"], r["fold"]): r for r in itertools.chain(lines, extra)}
    assert len(models) == 55 and len(set(ids)) == len(ids) == 1000
    teacher = historical(ids, "40model_grand")
    mild = historical(ids, "15model_mild_only")
    y, val = load_validation(args.validation, args.extra_validation)
    test = {k: np.array([models[k, f]["logits"] for f in FOLDS]) for k in KEYS}
    print(info["gpu"], info["torch"])
    for weights, ref in [(GRAND, teacher), (MILD, mild)]:
        z = sum(w * test[k].mean(axis=0) for k, w in weights.items())
        pred = z >= otsu_threshold(z.tolist())
        print("5-fold reference", int(pred.sum()), "different", int((pred != ref).sum()))
        assert np.array_equal(pred, ref)
    rows = []
    for name, weights in specs():
        # Only the held-out fold is available per image. Each fold is balanced.
        correct = (sum(w * val[k] for k, w in weights.items()) >= 0) == y
        bal = correct.mean(axis=2)
        z = sum(w * test[k] for k, w in weights.items())
        pred = np.array([x >= otsu_threshold(x.tolist()) for x in z])
        agree = (pred == teacher).mean(axis=1)
        if name in EXPORT:
            save(args.out / f"{EXPORT[name]}_f0.csv",
                 [dict(image_id=i, label=int(p)) for i, p in zip(ids, pred[0])])
        row = dict(keys=name, models=len(weights),
                   params=sum(models[k, 0]["params"] for k in weights),
                   bytes_f0=sum(models[k, 0]["size"] for k in weights),
                   seconds_mean=round(np.mean([sum(models[k, f]["seconds"] for k in weights)
                                               for f in FOLDS]), 4))
        for i, c in enumerate(CONDS):
            row[c] = round(float(bal[:, i].mean()), 7)
            row[c+"_f0"] = round(float(bal[0, i]), 7)
        row.update(agree_mean=round(float(agree.mean()), 6), agree_min=agree.min(),
                   agree_max=agree.max(), agree_f0=agree[0], fake_f0=int(pred[0].sum()))
        rows.append(row)
    save(args.out / "comparison.csv", rows)
    save(args.out / "checkpoints.csv",
         [dict(key=k, fold=f, params=r["params"], size=r["size"],
               seconds=round(r["seconds"], 5), path=r["path"]) for (k, f), r in models.items()])


if __name__ == "__main__":
    main()
