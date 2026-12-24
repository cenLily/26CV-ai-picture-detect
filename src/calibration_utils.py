"""Shared pure-stdlib calibration and statistics helpers (zero test labels)."""

import csv
import math
from pathlib import Path

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
REPO_ROOT = Path(__file__).resolve().parent.parent
V3_CSV = REPO_ROOT.parent / "handout" / "04-kaggle-submission.csv"


def load_probs(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["image_id"] for r in rows], [float(r["prob"]) for r in rows]


def load_logits(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["image_id"] for r in rows]
    z = (
        [float(r["logit"]) for r in rows]
        if "logit" in rows[0]
        else [to_logit(float(r["prob"])) for r in rows]
    )
    return ids, z


def to_logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def pearson(x, y) -> float:
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def load_v3_pos():
    v3_pos = set()
    if V3_CSV.exists():
        with V3_CSV.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if int(r["label"]) == 1:
                    v3_pos.add(r["image_id"])
    return v3_pos


def save_csv(path: Path, ref_ids, preds, v3_pos):
    assert len(ref_ids) == len(preds) == 1000
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "label"])
        for iid, p in zip(ref_ids, preds):
            w.writerow([iid, int(p)])
    pos = {iid for iid, p in zip(ref_ids, preds) if p == 1}
    ov_str = f"{len(pos & v3_pos)}/{len(v3_pos)} ({len(pos & v3_pos)/len(v3_pos):.3f})" if v3_pos else "N/A"
    print(f"SAVED {path.name:34s} | fake={len(pos):3d}/1000 | V3-pos covered={ov_str}")


def log_gauss(x: float, mu: float, var: float) -> float:
    return -LOG_SQRT_2PI - 0.5 * math.log(var) - 0.5 * ((x - mu) ** 2) / var


def fit_gmm_1d(values, n_iter: int = 300, var_floor: float = 1e-4):
    """Fit 1D 2-component heteroscedastic GMM via EM, guaranteed mu0 < mu1."""
    n = len(values)
    sv = sorted(values)
    half = n // 2
    lo = sv[:half]
    hi = sv[half:]

    mu0 = sum(lo) / len(lo)
    mu1 = sum(hi) / len(hi)
    var0 = max(var_floor, sum((x - mu0) ** 2 for x in lo) / len(lo))
    var1 = max(var_floor, sum((x - mu1) ** 2 for x in hi) / len(hi))
    pi0 = len(lo) / n
    pi1 = len(hi) / n

    log_pi0 = math.log(max(pi0, 1e-12))
    log_pi1 = math.log(max(pi1, 1e-12))
    prev_ll = None

    for it in range(1, n_iter + 1):
        r0_sum = 0.0
        r1_sum = 0.0
        wx0 = 0.0
        wx1 = 0.0
        r1_list = [0.0] * n
        ll = 0.0

        for i, x in enumerate(values):
            lp0 = log_pi0 + log_gauss(x, mu0, var0)
            lp1 = log_pi1 + log_gauss(x, mu1, var1)
            m = lp0 if lp0 > lp1 else lp1
            s = math.exp(lp0 - m) + math.exp(lp1 - m)
            log_norm = m + math.log(s)
            ll += log_norm
            r1 = math.exp(lp1 - log_norm)
            r0 = 1.0 - r1
            r1_list[i] = r1
            r0_sum += r0
            r1_sum += r1
            wx0 += r0 * x
            wx1 += r1 * x

        mu0 = wx0 / max(r0_sum, 1e-12)
        mu1 = wx1 / max(r1_sum, 1e-12)

        wv0 = 0.0
        wv1 = 0.0
        for x, r1 in zip(values, r1_list):
            r0 = 1.0 - r1
            wv0 += r0 * (x - mu0) ** 2
            wv1 += r1 * (x - mu1) ** 2

        var0 = max(var_floor, wv0 / max(r0_sum, 1e-12))
        var1 = max(var_floor, wv1 / max(r1_sum, 1e-12))
        pi0 = max(1e-6, r0_sum / n)
        pi1 = max(1e-6, r1_sum / n)
        norm_pi = pi0 + pi1
        pi0 /= norm_pi
        pi1 /= norm_pi
        log_pi0 = math.log(pi0)
        log_pi1 = math.log(pi1)

        if prev_ll is not None and abs(ll - prev_ll) < 1e-9:
            break
        prev_ll = ll

    if mu0 > mu1:
        mu0, mu1 = mu1, mu0
        var0, var1 = var1, var0
        pi0, pi1 = pi1, pi0

    return {
        "mu0": mu0,
        "s0": math.sqrt(var0),
        "var0": var0,
        "pi0": pi0,
        "mu1": mu1,
        "s1": math.sqrt(var1),
        "var1": var1,
        "pi1": pi1,
        "iters": it,
        "loglik": prev_ll,
    }


def gmm_posterior_fake(z: float, g: dict) -> float:
    lp0 = math.log(g["pi0"]) + log_gauss(z, g["mu0"], g["var0"])
    lp1 = math.log(g["pi1"]) + log_gauss(z, g["mu1"], g["var1"])
    m = lp0 if lp0 > lp1 else lp1
    return math.exp(lp1 - (m + math.log(math.exp(lp0 - m) + math.exp(lp1 - m))))


def find_cutoff_between(g: dict, equal_prior: bool = False) -> float:
    """Solve for the decision boundary z* in [mu0, mu1] via bisection."""
    lo, hi = g["mu0"], g["mu1"]

    def diff(z: float) -> float:
        l0 = log_gauss(z, g["mu0"], g["var0"]) + (0.0 if equal_prior else math.log(g["pi0"]))
        l1 = log_gauss(z, g["mu1"], g["var1"]) + (0.0 if equal_prior else math.log(g["pi1"]))
        return l1 - l0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if diff(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def find_prob_cutoff_between(g: dict, target_p: float = 0.75) -> float:
    lo, hi = g["mu0"], g["mu1"]
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if gmm_posterior_fake(mid, g) < target_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def otsu_threshold(values) -> float:
    sv = sorted(values)
    n = len(sv)
    total = sum(sv)
    c_sum = 0.0
    best_var, best_t = -1.0, 0.0
    for k in range(100, n - 100):
        c_sum += sv[k - 1]
        w0 = k / n
        w1 = 1.0 - w0
        m0 = c_sum / k
        m1 = (total - c_sum) / (n - k)
        bv = w0 * w1 * (m0 - m1) ** 2
        if bv > best_var:
            best_var = bv
            best_t = 0.5 * (sv[k - 1] + sv[k])
    return best_t


def print_hist(title: str, z):
    print(f"\n{title}:")
    for b in range(-10, 10):
        lo, hi = b * 0.5, (b + 1) * 0.5
        cnt = sum(1 for v in z if lo <= v < hi)
        if cnt > 0 or (-5.0 <= lo <= 4.5):
            print(f"  [{lo:5.1f}, {hi:5.1f}): {cnt:4d} " + "#" * (cnt // 6))
