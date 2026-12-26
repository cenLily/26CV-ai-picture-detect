import os
import json
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[2])) / "outputs" / "batch1"
SPLITS = ["fold0", "leave_c3", "leave_c2"]
EXPS = ["r34_clean", "r34_antishortcut", "convnext_antishortcut", "r34_npr_antishortcut", "r34_npr_realcentric"]


def fmt(v):
    return "-" if v is None else f"{v:.4f}"


def main():
    print("| Split | Exp | Best Ep | Params | Clean Acc | Clean Bal | Clean AUC | Clean TPR | Clean TNR | JPEG60 Bal | Res75+Q60 Bal | Time(s) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in SPLITS:
        for e in EXPS:
            p = ROOT / s / e / "eval_summary.json"
            if not p.exists():
                print(f"| {s} | {e} | MISSING | - | - | - | - | - | - | - | - | - |")
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            c = d["results"]["clean"]
            q = d["results"]["jpeg60"]
            r = d["results"]["resize75_q60"]
            print(
                f"| {s} | {e} | {d['best_epoch']} | {d['params_m']}M | "
                f"{fmt(c['acc'])} | {fmt(c['bal_acc'])} | {fmt(c['auroc'])} | {fmt(c['fake_recall'])} | {fmt(c['real_spec'])} | "
                f"{fmt(q['bal_acc'])} | {fmt(r['bal_acc'])} | {d['total_sec']} |"
            )

    # Also print fold0 per-cluster fake recall
    print("\n### Fold 0 Per-Cluster Clean Accuracy / Fake Recall")
    print("| Exp | C0 (F56%) | C1 (F61%) | C2 (F84%) | C3 (F81%) | C4 (F30%) | C5 (F9%) |")
    print("|---|---|---|---|---|---|---|")
    for e in EXPS:
        p = ROOT / "fold0" / e / "eval_summary.json"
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
        print(f"| {e} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
