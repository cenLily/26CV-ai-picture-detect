"""Frozen B6 family pruning. No model training, threshold tuning, or online submission."""
import argparse
import csv
import hashlib
import itertools
import zipfile
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "slimming"), str(ROOT / "src")]
from compare import GRAND, KEYS, CONDS, FOLDS, historical, load_validation, read_lines
from calibration_utils import load_logits, otsu_threshold

B6 = ROOT / "outputs/submissions/batch6"
VARIANT = dict(dn="densenet121", mdn="densenet121_mild", pt16="patch16",
              l2="r50_l2", l3="r50_l3", l4="r50_full", serx="seresnext50_mild",
              rgb="r50_rgb_mild")
KEY = list(GRAND)
GROUPS = {"densenet": ("dn", "mdn"), "pt16": ("pt16",),
          "multiscale": ("l2", "l3", "l4"), "serx": ("serx",), "rgb": ("rgb",)}
CASES = {"none": (), **GROUPS}
assert sorted(itertools.chain.from_iterable(GROUPS.values())) == sorted(KEY)
assert all(math.isclose(sum(GRAND[k] for k in group), .2) for group in GROUPS.values())
RES = HERE / "results"
SUB = HERE / "submissions"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def digest(path):
    data = path.read_bytes()
    # Historical submissions are tracked as LF even on CRLF checkouts.
    if path.parent == B6:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def emit_submissions():
    # Use archived B6 variant means (ltta2, six decimals) as the canonical test source.
    ids, test = None, {}
    for k, path in VARIANT.items():
        current, z = load_logits(B6 / f"b6_5fold_{path}_ltta2.probs.csv")
        if ids is None:
            ids = current
        assert current == ids and len(set(ids)) == len(ids) == 1000 and np.isfinite(z).all()
        test[k] = np.array(z)
    base = historical(ids, "40model_grand")
    old = historical(ids, "35model_npr_mild")
    scores = {r["removed"]: r["score"] for r in rows(HERE / "public_scores.csv")}
    assert set(scores) == set(CASES)
    assert all(0 <= float(s) <= 1 for s in scores.values() if s)
    manifest, preds = [], {}
    # Preserve all surviving relative weights. Do not give the remaining siblings extra weight.
    for removed, drop in CASES.items():
        ks = [k for k in KEY if k not in drop]
        z = mix(test, ks)
        t = otsu_threshold(z.tolist())
        p = (z >= t).astype(int)
        preds[removed] = p
        if removed == "none":
            grand_t = t
            assert np.array_equal(p, base)
            file = B6 / "b6_40model_grand_otsu.csv"
        elif removed == "rgb":
            assert np.array_equal(p, old)
            file = B6 / "b6_35model_npr_mild_otsu.csv"
        else:
            file = SUB / f"b6_drop_{removed}.csv"
            save(file, [dict(image_id=i, label=int(v)) for i, v in zip(ids, p)])
        content = rows(file)
        assert list(content[0]) == ["image_id", "label"] and [r["image_id"] for r in content] == ids
        assert [int(r["label"]) for r in content] == p.tolist()
        manifest.append(dict(removed=removed, variants_removed="+".join(drop), file=file.relative_to(ROOT).as_posix(),
                             models=5*len(ks), threshold=round(t, 9), pred_fake=int(p.sum()),
                             changed=int((p != base).sum()), real_to_fake=int((p > base).sum()),
                             fake_to_real=int((p < base).sum()),
                             changes_frozen_threshold=int(((z >= grand_t) != base).sum()),
                             public=scores[removed],
                             delta_public_pp=round(100*(float(scores[removed])-float(scores["none"])), 4)
                             if scores[removed] else "", sha256=digest(file)))
    assert len(set(p.tobytes() for p in preds.values())) == len(CASES)
    exports = [ROOT/r["file"] for r in manifest if r["removed"] not in ("none","rgb")]
    assert set(exports) == set(SUB.glob("*.csv")) and len(exports)==4
    with zipfile.ZipFile(HERE / "b6_family_4.zip","w",zipfile.ZIP_DEFLATED) as archive:
        for file in exports:
            archive.write(file,file.name)
    save(RES / "submission_manifest.csv", manifest)
    save(RES / "changed_predictions.csv", [dict(image_id=i, **{k:int(p[j]) for k,p in preds.items()})
         for j,i in enumerate(ids) if any(p[j] != base[j] for p in preds.values())])
    return ids, test, preds, manifest


def mix(logits, keys):
    return sum(GRAND[k]*logits[k] for k in keys) / sum(GRAND[k] for k in keys)


def corr(x, y):
    return round(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 6)


def load_data(d, ids, test, preds):
    y, z = load_validation(d/"val.jsonl", d/"extra_val.jsonl")
    assert y.shape == (5,1,1600) and set(np.unique(y)) == {0,1}
    assert all(np.isfinite(a).all() for a in z.values())
    checkpoints = {(r["key"], int(r["fold"])):r for r in rows(HERE.parent/"slimming/checkpoints.csv")}
    replay = {}
    for stem in ("test", "extra"):
        head, *models = read_lines(d/(stem+".jsonl"))
        assert head["ids"] == ids
        for r in models:
            k = r["key"], r["fold"]
            assert k not in replay and checkpoints[k]["path"] == r["path"]
            assert int(checkpoints[k]["params"]) == r["params"]
            replay[k] = r["logits"]
    assert len(replay) == 55
    within=[]
    for key, members in GROUPS.items():
        test_folds = np.array([np.mean([replay[k,f] for k in members], axis=0) for f in FOLDS])
        rs = np.corrcoef(test_folds)[np.triu_indices(5,1)]
        within.append(dict(key=key, mean_r=round(rs.mean(),6), min_r=round(rs.min(),6),
                           max_r=round(rs.max(),6), pairs=len(rs)))
    save(RES/"within_family.csv",within)
    means = {k:np.mean([replay[k, f] for f in FOLDS], axis=0) for k in KEYS}
    for k in KEY:
        assert np.allclose(means[k], test[k], rtol=0, atol=2e-6)
    for drop, p in preds.items():
        raw = mix(means, [k for k in KEY if k not in CASES[drop]])
        assert np.array_equal(p, raw >= otsu_threshold(raw.tolist()))
    save(RES/"cache_checksums.csv", [dict(name=f.name, sha256=digest(f)) for f in sorted(d.glob("*.jsonl"))])
    return y, z, means, checkpoints


def stats(p, y):
    # Each validation fold has 800 examples per class.
    assert p.shape == (5, 3, 1600)
    hit = (p == y)
    ba = hit.mean(axis=(0, 2))
    return dict(zip(CONDS, np.round(ba, 7))), hit


def paired_interval(delta, y, seed=42):
    # Fold/class-stratified paired bootstrap. Resample whole images, preserving all views.
    rng = np.random.default_rng(seed)
    values = np.arange(-3, 4)
    boot = np.zeros(10000)
    for f in FOLDS:
        for label in (0, 1):
            d = delta[f].sum(axis=0)[y[f,0] == label]
            prob = np.bincount(d+3, minlength=7)/len(d)
            boot += rng.multinomial(len(d), prob, len(boot)) @ values
    return np.round(np.quantile(boot * 100 / delta.size, [.025, .975]), 5)


def compare_pair(before, after, y):
    a = (before >= 0) == y
    b = (after >= 0) == y
    delta = b.astype(int)-a
    lo, hi = paired_interval(delta, y)
    return dict(delta_pp=round(delta.mean()*100, 5), lo_pp=lo, hi_pp=hi,
                **{c+"_pp":round(delta[:, i].mean()*100, 5) for i,c in enumerate(CONDS)},
                corrected=int((delta>0).sum()), lost=int((delta<0).sum()),
                folds_better=int((delta.sum(axis=(1,2))>0).sum()))


def family_ablation(y, val, checkpoints, manifest):
    ref = mix(val, KEY)
    assert np.array_equal(((ref>=0)==y).sum(axis=(0,2)), [7880,7549,7491])
    out, details = [], []
    for name, drop in CASES.items():
        keys = [k for k in KEY if k not in drop]
        z = mix(val, keys)
        ba, hit = stats(z>=0, y)
        params = sum(int(checkpoints[k,f]["params"]) for k in keys for f in FOLDS)
        seconds = sum(float(checkpoints[k,f]["seconds"]) for k in keys for f in FOLDS)
        rec = dict(removed=name, remaining=5*len(keys), params=params,
                   saved_params=540691335-params, seconds=round(seconds,4),
                   **ba, macro=round(hit.mean(),8), **compare_pair(ref,z,y))
        m = next(r for r in manifest if r["removed"]==name)
        assert m["models"] == rec["remaining"]
        for k in ("changed","pred_fake","public","delta_public_pp"):
            rec[k] = m[k]
        out.append(rec)
        for i,c in enumerate(CONDS):
            good = hit[:,i]
            baseline = (ref[:,i]>=0)==y[:,0]
            details.append(dict(removed=name,condition=c,correct=int(good.sum()),
                         corrected=int((good&~baseline).sum()),lost=int((~good&baseline).sum()),
                         recall=good[y[:,0]==1].mean(),specificity=good[y[:,0]==0].mean(),
                         **{f"fold{f}":good[f].mean() for f in FOLDS}))
    save(RES/"ablation.csv", out)
    save(RES/"by_condition.csv", details)
    return out


def redundancy(y, val, test, checkpoints):
    pairs, single = [], []
    val = {family:mix(val,variants) for family,variants in GROUPS.items()}
    test = {family:mix(test,variants) for family,variants in GROUPS.items()}
    for k in GROUPS:
        ba,h = stats(val[k]>=0, y)
        single.append(dict(key=k, **ba, macro=round(h.mean(),8), params=sum(int(checkpoints[v,f]["params"]) for v in GROUPS[k] for f in FOLDS)))
    for a,b in itertools.combinations(GROUPS, 2):
        for i,c in enumerate(CONDS):
            x1,x2=val[a][:,i], val[b][:,i]
            e1, e2 = (x1>=0)!=y[:,0], (x2>=0)!=y[:,0]
            rowsel = lambda lab: y[:,0]==lab
            pairs.append(dict(a=a,b=b,condition=c,test_r=corr(test[a],test[b]),
                          oof_r=corr(x1,x2), real_r=corr(x1[rowsel(0)],x2[rowsel(0)]),
                          fake_r=corr(x1[rowsel(1)],x2[rowsel(1)]),
                          both_wrong=int((e1&e2).sum()),only_a_wrong=int((e1&~e2).sum()),
                          only_b_wrong=int((e2&~e1).sum()),disagreement=(e1!=e2).mean(),
                          error_jaccard=round((e1&e2).sum()/(e1|e2).sum(),6)))
    save(RES/"family_metrics.csv",single)
    save(RES/"pairwise.csv",pairs)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,default=HERE/"inputs")
    p.add_argument("--submissions-only",action="store_true")
    args=p.parse_args()
    ids,test,preds,manifest=emit_submissions()
    if not args.submissions_only:
        y,val,means,checkpoints=load_data(args.inputs,ids,test,preds)
        ab=family_ablation(y,val,checkpoints,manifest)
        redundancy(y,val,means,checkpoints)
        names = dict(none="Full B6", densenet="DenseNet", pt16="Patch16",
                     multiscale="Multi-scale", serx="SE-ResNeXt", rgb="Pure RGB")
        with (RES/"rows.tex").open("w") as f:
            for r in ab:
                public = f"{100*float(r['public']):.1f}" if r['public'] else "--"
                print(f"{names[r['removed']]} & {r['remaining']} & {r['saved_params']/1e6:.2f} & "
                      f"{r['delta_pp']:+.3f} & {r['changed']} & {public}",r"\\",file=f)
    print("Verified B6 and five family removals. The ZIP is for storage. Submit each CSV separately.")


if __name__=="__main__":
    main()
