"""Standalone full-data B6 control. No teacher targets, validation selection or warm start."""
from pathlib import Path
import copy
import csv
import hashlib
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import torch
from torch.utils.data import DataLoader
from dataset import ImageForensicDataset
from models import build_model
from train import lr_lambda, seed_everything


def run():
    ref = ROOT/"outputs/batch6/fold0/densenet121_npr_srm_mild_ae3/config.json"
    cfg = json.loads(ref.read_text())
    assert (cfg["model"],cfg["aug"],cfg["epochs"],cfg["batch_size"],cfg["seed"]) == (
        "densenet121_npr_srm","native_mild",45,64,42)
    assert (cfg["ae_prob"],cfg["ema_decay"],cfg["lr"],cfg["weight_decay"]) == (.35,.995,.001,.02)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    seed_everything(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    data = pd.read_csv(ROOT/"outputs/splits.csv")
    assert len(data)==8000 and data.image_id.is_unique and data.label.value_counts().to_dict()=={0:4000,1:4000}
    ds = ImageForensicDataset(data, mode="train", aug=cfg["aug"],
        ae_dirs=cfg["ae_dirs"].split(","), ae_prob=cfg["ae_prob"])
    counts = [len(pool) for pool in ds.ae_pools]
    assert counts == [4000]*3
    stop=44
    out = HERE/"run"
    out.mkdir()
    cfg.update(split="full",exp_name="full_scratch_e44",out_root=str(out),initialization="random",
               teacher=False,selected_epoch=stop,selection="prespecified from five-fold histories",
               ae_counts=counts,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
               resource=os.environ.get("CUDA_VISIBLE_DEVICES"),schedule_epochs=45)
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    loader = DataLoader(ds, batch_size=cfg["batch_size"],shuffle=True,num_workers=cfg["num_workers"],
                        drop_last=True,pin_memory=True,persistent_workers=True)
    assert len(loader)==125
    model = build_model(cfg["model"]).cuda().train()
    assert sum(p.numel() for p in model.parameters())==7005281
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_lambda(i,45,warmup_epochs=4,min_ratio=1e-5/cfg["lr"]))
    criterion=torch.nn.BCEWithLogitsLoss()
    print(time.asctime(),cfg,flush=True)
    start=time.monotonic()
    with (out/"history.csv").open("x",newline="") as h:
        w=csv.writer(h)
        w.writerow(["epoch","lr_used","train_loss","seconds","indices","updates","elapsed_s"])
        for epoch in range(1,stop+1):
            tick=time.monotonic()
            lr=opt.param_groups[0]["lr"]
            loss_sum=0.
            seen=set()
            for step,(x,y,_,ids) in enumerate(loader,1):
                seen.update(ids)
                x=x.cuda(non_blocking=True)
                y=y.cuda(non_blocking=True)*.95+.025
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                    z=model(x)
                    loss=criterion(z,y)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite loss {epoch}/{step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    d=cfg["ema_decay"]
                    for ep,mp in zip(ema.parameters(),model.parameters()):
                        ep.mul_(d).add_(mp,alpha=1.-d)
                    for eb,mb in zip(ema.buffers(),model.buffers()):
                        eb.copy_(mb)
                loss_sum+=loss.item()
                if epoch==1 and step in (1,25,75):
                    print(f"step {step} loss={loss.item():.5f} time={time.monotonic()-tick:.2f}s")
            assert len(seen)==8000 and step==125
            sched.step()
            row=[epoch,lr,round(loss_sum/step,7),round(time.monotonic()-tick,2),
                 len(seen),epoch*step,round(time.monotonic()-start,2)]
            w.writerow(row)
            h.flush()
            print(time.asctime(),row,flush=True)
            if epoch%5==0 and epoch<stop:
                tmp=out/"recovery.tmp"
                torch.save(dict(epoch=epoch,model=model.state_dict(),ema=ema.state_dict(),
                                optimizer=opt.state_dict(),scheduler=sched.state_dict(),args=cfg),tmp)
                tmp.replace(out/"recovery.pt")
    tmp=out/"e44.tmp"
    torch.save(dict(epoch=stop,model=ema.state_dict(),args=cfg),tmp)
    tmp.replace(out/"e44.pt")
    print("DONE",hashlib.sha256((out/"e44.pt").read_bytes()).hexdigest())


if __name__=="__main__":
    run()
