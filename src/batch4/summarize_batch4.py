import os
import json
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[2]))
B3 = ROOT / "outputs" / "batch3" / "fold0"
B4 = ROOT / "outputs" / "batch4" / "fold0"

ROWS = [
    ("B3", B3, "r50_l2_npr_ae3"),
    ("B3", B3, "r50_l2_npr_srm_ae3"),
    ("B3", B3, "r50_l3_npr_ae3"),
    ("B3", B3, "r50_full_npr_ae3"),
    ("B4", B4, "densenet121_npr_srm_ae3"),
    ("B4", B4, "freq_ycbcr_ae3"),
    ("B4", B4, "patch16_r18_npr_srm_ae3"),
    ("B4", B4, "r50_l3_npr_srm_ae3"),
]


def fmt(v):
    return "-" if v is None else f"{v:.4f}"


def main():
    print("| Batch | Exp | Best Ep | Params | Clean Acc | Clean Bal | Clean AUC | Clean TPR | Clean TNR | JPEG60 Bal | Res75+Q60 Bal | Time(s) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag, root, name in ROWS:
        p = root / name / "eval_summary.json"
        if not p.exists():
            print(f"| {tag} | {name} | MISSING | - | - | - | - | - | - | - | - | - |")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        c, q, r = d["results"]["clean"], d["results"]["jpeg60"], d["results"]["resize75_q60"]
        print(
            f"| {tag} | {name} | {d['best_epoch']} | {d['params_m']}M | "
            f"{fmt(c['acc'])} | {fmt(c['bal_acc'])} | {fmt(c['auroc'])} | {fmt(c['fake_recall'])} | {fmt(c['real_spec'])} | "
            f"{fmt(q['bal_acc'])} | {fmt(r['bal_acc'])} | {d['total_sec']} |"
        )

    print("\n### Fold 0 Per-Cluster Clean Acc / Fake Recall")
    print("| Batch | Exp | C0 (F56%) | C1 (F61%) | C2 (F84%) | C3 (F81%) | C4 (F30%) | C5 (F9%) |")
    print("|---|---|---|---|---|---|---|---|")
    for tag, root, name in ROWS:
        p = root / name / "eval_summary.json"
        if not p.exists():
            continue
        pc = json.loads(p.read_text(encoding="utf-8"))["results"]["clean"]["per_cluster"]
        cells = []
        for cid in ("C0", "C1", "C2", "C3", "C4", "C5"):
            if cid in pc:
                fr = "-" if pc[cid]["fake_recall"] is None else f"{pc[cid]['fake_recall']:.3f}"
                cells.append(f"{pc[cid]['acc']:.3f} / {fr}")
            else:
                cells.append("-")
        print(f"| {tag} | {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
