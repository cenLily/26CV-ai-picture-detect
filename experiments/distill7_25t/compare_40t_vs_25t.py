"""Compare controlled 25-model KD (drop Multi-Scale ResNet) against 40-model KD (distill7) and controls."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from fit import OOFViews
from targets import HERE, ROOT, CONDS
from calibration_utils import otsu_threshold, to_logit

D40 = ROOT / "experiments" / "distill7"
EXPECTED_ORDER_SHA = {
    1: "551cb8cb34935a4e50b710fba3c4fa9772fea35606cce3ee4df1048c61f574dc",
    2: "44c6943fbae83335f162d03ef6703c2798bee04821df38e2a71a1ed85915a08a",
    3: "18b0c9bb46f21d8650b844e73cda9caff92b3fdb30bc478c582ac8cd192786c4",
}


def check_controlled_parity():
    print("=== 1. CONTROL PARITY CHECK (25T vs 40T) ===")
    for mode in ("full", "fold0"):
        c25 = json.loads((HERE / mode / "config.json").read_text())
        c40 = json.loads((D40 / mode / "config.json").read_text())
        shared = set(c25) & set(c40)
        diffs = {k: (c40[k], c25[k]) for k in shared if c25[k] != c40[k]}
        assert not diffs, f"Config mismatch in {mode}: {diffs}"
        print(f"  {mode} config: EXACT MATCH on all {len(shared)} shared keys (only teacher changed)")

    for ep in (1, 2, 3):
        ds = OOFViews(ep, use_teacher=True)
        loader = torch.utils.data.DataLoader(
            ds, 64, shuffle=True, num_workers=8,
            generator=torch.Generator().manual_seed(42 + ep),
        )
        torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
        ix = np.array(list(loader.batch_sampler))
        h = hashlib.sha256(ix.tobytes()).hexdigest()
        assert h == EXPECTED_ORDER_SHA[ep], f"Order SHA mismatch ep{ep}: {h}"
        print(f"  OOFViews epoch {ep} order SHA256: {h} (EXACT MATCH vs distill7)")

        with np.load(HERE / f"teacher_{ep}.npz") as a, np.load(D40 / f"teacher_{ep}.npz") as b:
            assert np.array_equal(a["pixels"], b["pixels"])
            assert a["ids"].tolist() == b["ids"].tolist()
            corr = float(np.corrcoef(a["z"], b["z"])[0, 1])
            print(f"  PairedViews epoch {ep} pixels: EXACT MATCH vs distill7 | teacher logit r={corr:.6f}")

    o25 = pd.read_csv(HERE / "oof.csv")
    o40 = pd.read_csv(D40 / "oof.csv")
    assert o25["image_id"].equals(o40["image_id"]) and o25["fold"].equals(o40["fold"])
    for c in CONDS:
        corr = float(o25[c].corr(o40[c]))
        diff_mean = float((o25[c] - o40[c]).abs().mean())
        print(f"  OOF {c:12s}: corr(25T, 40T)={corr:.6f}, mean|z25-z40|={diff_mean:.4f}")


def compare_fold0_val():
    print("\n=== 2. FOLD 0 VALIDATION (1,600 imgs: 800R / 800F) ===")
    init_dir = ROOT / "outputs/batch6/fold0/densenet121_npr_srm_mild_ae3"
    init_df = pd.read_csv(init_dir / "val_preds.csv")
    models = {
        "initial": None,
        "control": D40 / "control",
        "kd7_fold0_40T": D40 / "fold0",
        "kd7_25t_fold0": HERE / "fold0",
    }
    rows = []
    corr_map = {}
    for cond in CONDS:
        ref = init_df[init_df.condition == cond].sort_values("image_id").reset_index(drop=True)
        y = ref["label"].to_numpy()
        for name, folder in models.items():
            if folder is None:
                p = ref["prob"].to_numpy()
            else:
                df = pd.read_csv(folder / f"{cond}.csv").sort_values("image_id").reset_index(drop=True)
                assert df["image_id"].equals(ref["image_id"])
                p = df["prob"].to_numpy()
            pred = (p >= 0.5).astype(int)
            ok = (pred == y)
            corr_map[(cond, name)] = ok
            rows.append(dict(
                condition=cond, model=name, correct=int(ok.sum()),
                bal_acc=round(float(balanced_accuracy_score(y, pred)), 6),
                auc=round(float(roc_auc_score(y, p)), 6),
            ))
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(HERE / "fold0_val_comparison.csv", index=False)

    print("\n  Paired diffs (kd7_25t_fold0 vs references):")
    for cond in CONDS:
        a = corr_map[(cond, "kd7_25t_fold0")]
        for ref_name in ("initial", "control", "kd7_fold0_40T"):
            b = corr_map[(cond, ref_name)]
            gained = int((a & ~b).sum())
            lost = int((~a & b).sum())
            print(f"    {cond:12s} vs {ref_name:14s}: +{gained} / -{lost} (net {gained-lost:+d})")


def load_sub_and_z(name, sub_csv, score_csv=None):
    df = pd.read_csv(sub_csv)
    z = pd.read_csv(score_csv)["logit"].to_numpy(dtype=float) if score_csv else None
    return name, df["image_id"].tolist(), df["label"].to_numpy(dtype=int), z


def compare_test():
    print("\n=== 3. TEST.ZIP PREDICTION COMPARISON (n=1,000, zero labels) ===")
    sub_b6 = ROOT / "outputs/submissions"
    entries = [
        load_sub_and_z("b6_40m (0.796)", sub_b6 / "b6_40model_grand_otsu.csv", None),
        load_sub_and_z("kd7_full_ctrl (0.796)", ROOT / "release/kd7_full_control/kd7_full_control.csv", D40 / "kd7_full_control_scores.csv"),
        load_sub_and_z("kd7_full_40T (0.806)", ROOT / "release/kd7_full/kd7_full.csv", D40 / "kd7_full_scores.csv"),
        load_sub_and_z("kd7_25t_full (NEW)", ROOT / "release/kd7_25t_full/kd7_25t_full.csv", HERE / "kd7_25t_full_scores.csv"),
        load_sub_and_z("kd7_ctrl_f0 (0.795)", ROOT / "release/kd7_control/kd7_control.csv", D40 / "kd7_control_scores.csv"),
        load_sub_and_z("kd7_f0_40T (0.797)", ROOT / "release/kd7_fold0/kd7_fold0.csv", D40 / "kd7_fold0_scores.csv"),
        load_sub_and_z("kd7_25t_f0 (NEW)", ROOT / "release/kd7_25t_fold0/kd7_25t_fold0.csv", HERE / "kd7_25t_fold0_scores.csv"),
    ]
    ref_ids = entries[0][1]
    assert len(ref_ids) == 1000
    by_name = {}
    for name, ids, y, z in entries:
        assert ids == ref_ids, f"ID mismatch in {name}"
        t_str = f"{otsu_threshold(z.tolist()):+.6f}" if z is not None else "N/A"
        print(f"  {name:24s} | fake={int(y.sum()):3d}/1000 | otsu_thr={t_str}")
        by_name[name] = (y, z)

    def pair_line(a_name, b_name):
        ya, za = by_name[a_name]
        yb, zb = by_name[b_name]
        r2f = int((ya < yb).sum())
        f2r = int((ya > yb).sum())
        agree = int((ya == yb).sum())
        sp = f"{pd.Series(za).corr(pd.Series(zb), method='spearman'):.6f}" if (za is not None and zb is not None) else "N/A"
        print(f"  {a_name} -> {b_name}: agree={agree}/1000, diff={1000-agree} (0->1:{r2f}, 1->0:{f2r}), spearman={sp}")

    print("\n  Pairwise transitions:")
    pair_line("kd7_full_40T (0.806)", "kd7_25t_full (NEW)")
    pair_line("kd7_full_ctrl (0.796)", "kd7_25t_full (NEW)")
    pair_line("b6_40m (0.796)", "kd7_25t_full (NEW)")
    pair_line("kd7_f0_40T (0.797)", "kd7_25t_f0 (NEW)")
    pair_line("kd7_ctrl_f0 (0.795)", "kd7_25t_f0 (NEW)")

    # Exact list of IDs flipped between 40T full and 25T full
    y40, z40 = by_name["kd7_full_40T (0.806)"]
    y25, z25 = by_name["kd7_25t_full (NEW)"]
    flipped = []
    for iid, a, b, za, zb in zip(ref_ids, y40, y25, z40, z25):
        if a != b:
            flipped.append((iid, int(a), int(b), round(float(za), 4), round(float(zb), 4)))
    print(f"\n  Exact flips kd7_full_40T -> kd7_25t_full ({len(flipped)} images):")
    for row in flipped:
        print(f"    {row[0]}: {row[1]}->{row[2]} (z40={row[3]:+.4f}, z25={row[4]:+.4f})")

    # Build 25-model B6 teacher predictions from archived ltta2 probs for reference
    fam_map = dict(dn="densenet121", mdn="densenet121_mild", pt16="patch16", serx="seresnext50_mild", rgb="r50_rgb_mild")
    w_map = dict(dn=0.125, mdn=0.125, pt16=0.25, serx=0.25, rgb=0.25)
    z_t25 = np.zeros(1000, dtype=float)
    for k, fn in fam_map.items():
        df = pd.read_csv(sub_b6 / f"b6_5fold_{fn}_ltta2.probs.csv")
        assert df["image_id"].tolist() == ref_ids
        vals = df["logit"].to_numpy(dtype=float) if "logit" in df.columns else np.array([to_logit(p) for p in df["prob"]])
        z_t25 += w_map[k] * vals
    t25_thr = otsu_threshold(z_t25.tolist())
    y_t25 = (z_t25 >= t25_thr).astype(int)
    print(f"\n  b6_drop_multiscale (0.799) | fake={int(y_t25.sum()):3d}/1000 | otsu_thr={t25_thr:+.6f}")
    print(f"  b6_drop_multiscale -> kd7_25t_full: agree={int((y_t25==y25).sum())}/1000, diff={int((y_t25!=y25).sum())} (0->1:{int((y_t25<y25).sum())}, 1->0:{int((y_t25>y25).sum())}), spearman={pd.Series(z_t25).corr(pd.Series(z25), method='spearman'):.6f}")


if __name__ == "__main__":
    check_controlled_parity()
    compare_fold0_val()
    compare_test()
