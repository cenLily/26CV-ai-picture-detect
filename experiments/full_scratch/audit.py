"""Read-only checks of the full-data run after collecting the logs and predictions."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"src"))
from calibration_utils import otsu_threshold

def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def main():
    cfg=json.loads((HERE/"results/config.json").read_text())
    hist=csv_rows(HERE/"results/history.csv")
    assert cfg['selected_epoch']==44 and cfg['schedule_epochs']==45
    assert cfg['initialization']=="random" and cfg['teacher'] is False
    assert cfg['ae_counts']==[4000,4000,4000] and cfg['ae_prob']==.35
    assert cfg['model']=="densenet121_npr_srm" and cfg['aug']=="native_mild"
    assert cfg['batch_size']==64 and cfg['ema_decay']==.995
    assert len(hist)==44
    for epoch,r in enumerate(hist,1):
        assert (int(r['epoch']),int(r['indices']),int(r['updates']))==(epoch,8000,125*epoch)
        mult=epoch/4 if epoch<=4 else .01+.99*(1+math.cos(math.pi*(epoch-5)/41))/2
        assert math.isclose(float(r["lr_used"]),.001*mult,rel_tol=1e-7)
        assert 0 < float(r['train_loss']) < math.inf
    selection=csv_rows(HERE.parent/"distill7/results/densenet_epoch_selection.csv")
    key=lambda r:(float(r['mean_clean_bal_acc']),float(r['mean_clean_auroc']))
    assert max(selection,key=key)['epoch']=='44'
    epochs=[json.loads((ROOT/f'outputs/batch6/fold{i}/densenet121_npr_srm_mild_ae3/eval_summary.json').read_text())['best_epoch'] for i in range(5)]
    assert median(epochs)==44
    submission=HERE/'full_scratch_e44.csv'
    scores=csv_rows(HERE/'results/scores.csv')
    rows=csv_rows(submission)
    assert list(rows[0])==['image_id','label']
    ids=[r['image_id'] for r in rows]
    assert len(rows)==len(set(ids))==1000 and ids==[r['image_id'] for r in scores]
    z=[float(r['logit']) for r in scores]
    assert all(map(math.isfinite,z))
    cutoff=otsu_threshold(z)
    preds=[int(r['label']) for r in rows]
    assert preds==[int(v>=cutoff) for v in z]
    checksum=hashlib.sha256(submission.read_bytes()).hexdigest()
    record, = csv_rows(HERE/"results/public_score.csv")
    assert record["file"]==submission.name and record["sha256"]==checksum
    assert int(record["epoch"])==cfg["selected_epoch"]
    print("Public score from submission record:", record["public_score"])
    log=(HERE/"results/train.log").read_text()
    assert log.strip().endswith("VERIFIED") and checksum in log
    print("epochs",len(hist),"updates",hist[-1]['updates'],"elapsed",hist[-1]["elapsed_s"])
    print("threshold",cutoff,"fake",sum(preds),"sha256",checksum)
    refs={"initial":ROOT/"experiments/slimming/single7_f0.csv",
          "hard-label refinement":ROOT/"experiments/distill7/pending/kd7_full_control.csv",
          "KD7 Full":ROOT/"experiments/distill7/kd7_full.csv",
          "B6 Grand":ROOT/"outputs/submissions/batch6/b6_40model_grand_otsu.csv"}
    for name,f in refs.items():
        ref=csv_rows(f)
        assert [r['image_id'] for r in ref]==ids
        y=[int(r['label']) for r in ref]
        print(name,"agreement",sum(x==b for x,b in zip(preds,y)),"of 1000",
              "real to fake",sum(x>b for x,b in zip(preds,y)),
              "fake to real",sum(x<b for x,b in zip(preds,y)))

if __name__=="__main__":
    main()
