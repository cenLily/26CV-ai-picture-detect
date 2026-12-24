"""Unsupervised logit/rank calibration for Batch 3 frozen test probabilities (zero test labels)."""

import csv
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from calibration_utils import V3_CSV, load_probs, otsu_threshold, to_logit

SUB_DIR = REPO_ROOT / "experiments" / "03_batch3_multiscale_otsu" / "submissions"

MODEL_PROBS = [
    "b3_r50_l2_npr_ae3.probs.csv",
    "b3_r50_l2_srm_ae3.probs.csv",
    "b3_r50_l3_npr_ae3.probs.csv",
    "b3_r50_full_npr_ae3.probs.csv",
]


def top_k_labels(scores, k=500):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    preds = [0] * len(scores)
    for i in order[:k]:
        preds[i] = 1
    return preds


def write_and_verify(path: Path, ref_ids, preds, v3_pos):
    assert len(ref_ids) == len(preds) == 1000, f"Unexpected length: {len(preds)}"
    assert all(p in (0, 1) for p in preds), "Labels must be binary 0/1"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "label"])
        for iid, p in zip(ref_ids, preds):
            w.writerow([iid, int(p)])
    pos_set = {iid for iid, p in zip(ref_ids, preds) if p == 1}
    ov = len(pos_set & v3_pos)
    print(f"SAVED {path.name:30s} | rows={len(preds)} | fake={len(pos_set):3d}/1000 | V3-pos covered={ov}/{len(v3_pos)} ({ov/len(v3_pos):.3f})")


def main():
    ref_ids, all_probs = None, []
    for fn in MODEL_PROBS:
        ids, probs = load_probs(SUB_DIR / fn)
        if ref_ids is None:
            ref_ids = ids
        else:
            assert ids == ref_ids, f"ID order mismatch in {fn}"
        all_probs.append(probs)

    v3_pos = set()
    if V3_CSV.exists():
        with V3_CSV.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if int(r["label"]) == 1:
                    v3_pos.add(r["image_id"])

    n = len(ref_ids)

    rank_sum = [0.0] * n
    for probs in all_probs:
        order = sorted(range(n), key=lambda i: probs[i])
        for r, idx in enumerate(order):
            rank_sum[idx] += r / n
    write_and_verify(SUB_DIR / "b3_ens4_rank_prior500.csv", ref_ids, top_k_labels(rank_sum, 500), v3_pos)

    mean_logit = [sum(to_logit(all_probs[m][i]) for m in range(len(all_probs))) / len(all_probs) for i in range(n)]
    thr_z = otsu_threshold(mean_logit)
    thr_p = 1.0 / (1.0 + math.exp(-thr_z))
    print(f"  Otsu mean-logit threshold: z >= {thr_z:.4f} (prob ~ {thr_p:.4f})")
    write_and_verify(
        SUB_DIR / "b3_ens4_logit_otsu359.csv",
        ref_ids,
        [1 if z >= thr_z else 0 for z in mean_logit],
        v3_pos,
    )

    write_and_verify(SUB_DIR / "b3_r50_l2_srm_prior500.csv", ref_ids, top_k_labels(all_probs[1], 500), v3_pos)


if __name__ == "__main__":
    main()
