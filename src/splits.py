import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1]))
LABELS_CSV = ROOT / "data" / "raw" / "train_labels.csv"
CLUSTERS_CSV = ROOT / "outputs" / "eda" / "noise_clusters.csv"
DATA_TRAIN = ROOT / "data" / "train"
OUT_CSV = ROOT / "outputs" / "splits.csv"


def main():
    labels = pd.read_csv(LABELS_CSV)
    clusters = pd.read_csv(CLUSTERS_CSV)[["image_id", "cluster"]]
    df = labels.merge(clusters, on="image_id", how="inner")
    assert len(df) == len(labels) == 8000, f"Expected 8000 rows, got {len(df)}"

    paths = []
    for _, r in df.iterrows():
        p = DATA_TRAIN / str(r["image_path"])
        if not p.exists():
            p = DATA_TRAIN / "dataset" / "train" / str(r["image_id"])
        assert p.exists(), f"Missing image: {p}"
        paths.append(str(p))
    df["path"] = paths

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    df["fold"] = -1
    for fold, (_, va_idx) in enumerate(skf.split(df, df["label"])):
        df.loc[va_idx, "fold"] = fold

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out = df[["image_id", "label", "path", "cluster", "fold"]]
    out.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} ({len(out)} rows)")

    for name, val_mask in [
        ("fold0", out["fold"] == 0),
        ("leave_c2", out["cluster"] == 2),
        ("leave_c3", out["cluster"] == 3),
    ]:
        tr = out[~val_mask]
        va = out[val_mask]
        print(
            f"  {name:10s} | train={len(tr)} (real={(tr.label==0).sum()}, fake={(tr.label==1).sum()}) "
            f"| val={len(va)} (real={(va.label==0).sum()}, fake={(va.label==1).sum()})"
        )


if __name__ == "__main__":
    main()
