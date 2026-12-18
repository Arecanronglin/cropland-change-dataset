"""
训练：优先用人工精标 + 逐像元置信度加权
用法:
  python train_refine.py --epochs 120 --bs 32 --out best_v7.pt
  python train_refine.py --min-conf high      # 只用高置信样本
  python train_refine.py --refine-only        # 只用已精标的
"""
import argparse, csv, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import rasterio

sys.path.insert(0, r"D:\cropchg")
from train_unet2 import UNet

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MAN = r"D:\cropchg\dataset\manifest.csv"
REF = r"D:\cropchg\labels_refine"
CMAP = os.path.join(REF, "conf_map")

# 置信度 -> 损失权重（0 = 该像元完全忽略）
CW = {1: 1.0, 2: 0.6, 3: 0.3, 4: 0.0}
IGNORE = 255


def sid(p):
    return os.path.splitext(os.path.basename(p))[0]


def load_sample(row, train=False):
    with rasterio.open(row["path"]) as ds:
        a = ds.read().astype(np.float32)
    x = np.concatenate([a[:4], a[4:8]], 0)
    x = np.clip(np.where(x < 0, 0.0, x), 0, 1)

    id_ = sid(row["path"])
    rp = os.path.join(REF, id_ + ".png")
    cp = os.path.join(CMAP, id_ + ".png")

    if os.path.exists(rp):
        with rasterio.open(row["path"]) as ds:
            pass
        from PIL import Image
        m = np.array(Image.open(rp).convert("L"))
        y = (m == 1).astype(np.float32)
        w = np.ones_like(y)
        w[m == IGNORE] = 0.0                      # 不确定 -> 忽略
        if os.path.exists(cp):
            lvl = np.array(Image.open(cp).convert("L"))
            wl = np.zeros_like(y)
            for k, v in CW.items():
                wl[lvl == k] = v
            # 只在涂过的区域用人工权重，没涂的地方保持弱标签权重
            painted = lvl > 0
            w = np.where(painted, wl, 0.5)        # 未涂区域按弱标签算，权重减半
        src = "refine"
    else:
        lab = np.round(a[8])
        y = (np.where(lab == IGNORE, 0.0, lab) > 0).astype(np.float32)
        w = (np.where(lab == IGNORE, 0.0, 1.0) * 0.5).astype(np.float32)
        src = "weak"

    if train:
        if random.random() < 0.5:
            x = x[:, :, ::-1]; y = y[:, ::-1]; w = w[:, ::-1]
        if random.random() < 0.5:
            x = x[:, ::-1, :]; y = y[::-1, :]; w = w[::-1, :]
        k = random.randint(0, 3)
        if k:
            x = np.rot90(x, k, axes=(1, 2)); y = np.rot90(y, k); w = np.rot90(w, k)
        if random.random() < 0.5:
            x = np.clip(x * random.uniform(0.85, 1.15), 0, 1)
        if random.random() < 0.3:
            x = np.clip(x + random.uniform(-0.03, 0.03), 0, 1)

    return (torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(y))[None],
            torch.from_numpy(np.ascontiguousarray(w))[None], src)


class DS(Dataset):
    def __init__(self, rows, train=False):
        self.rows, self.train = rows, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, y, w, _ = load_sample(self.rows[i], self.train)
        return x, y, w


def loss_fn(pred, y, w):
    bce = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
    bce = (bce * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(pred) * w
    yw = y * w
    dice = 1 - (2 * (p * yw).sum() + 1) / (p.sum() + yw.sum() + 1)
    return bce + dice


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval()
    tp = fp = fn = 0
    for x, y, w in dl:
        x, y, w = x.to(dev), y.to(dev), w.to(dev)
        p = (torch.sigmoid(model(x)) > 0.5).float()
        v = (w > 0).float()
        p = p * v; yy = y * v
        tp += ((p == 1) & (yy == 1)).sum().item()
        fp += ((p == 1) & (yy == 0)).sum().item()
        fn += ((p == 0) & (yy == 1)).sum().item()
    iou = tp / max(tp + fp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return iou, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default=r"D:\cropchg\dataset\best_refine.pt")
    ap.add_argument("--min-conf", type=str, default=None, choices=["high", "mid", "low"])
    ap.add_argument("--refine-only", action="store_true")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(MAN, encoding="utf-8")))
    conf_of = {}
    cf = os.path.join(REF, "confidence.csv")
    if os.path.exists(cf):
        for r in csv.DictReader(open(cf, encoding="utf-8-sig")):
            conf_of[r["id"]] = r["conf"]

    refined = [r for r in rows if os.path.exists(os.path.join(REF, sid(r["path"]) + ".png"))]
    print("精标样本 %d 个 / 总 %d" % (len(refined), len(rows)))

    pool = refined if a.refine_only else rows
    if a.min_conf:
        rank = {"high": 0, "mid": 1, "low": 2}
        thr = rank[a.min_conf]
        pool = [r for r in pool if rank.get(conf_of.get(sid(r["path"]), "low"), 2) <= thr]
        print("按 --min-conf %s 过滤后 %d 个" % (a.min_conf, len(pool)))

    tr = [r for r in pool if r["split"] == "train"]
    va = [r for r in pool if r["split"] == "val"]
    if len(tr) < 10:
        print("训练样本太少（%d），退出" % len(tr)); return
    print("train %d / val %d" % (len(tr), len(va)))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("设备:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")

    dl_tr = DataLoader(DS(tr, True), batch_size=a.bs, shuffle=True, num_workers=0, drop_last=True)
    dl_va = DataLoader(DS(va, False), batch_size=a.bs, shuffle=False, num_workers=0)

    model = UNet(8, 32).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    best, best_ep, patience = -1, 0, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, w in dl_tr:
            x, y, w = x.to(dev), y.to(dev), w.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y, w)
            loss.backward(); opt.step()
            tot += loss.item()
        sch.step()
        iou, f1 = evaluate(model, dl_va, dev) if len(va) else (0.0, 0.0)
        mark = ""
        if f1 > best:
            best, best_ep, patience = f1, ep, 0
            torch.save({"model": model.state_dict(), "iou": iou, "f1": f1, "args": vars(a)}, a.out)
            mark = "  <- best"
        else:
            patience += 1
        if ep % 5 == 0 or mark:
            print("ep %03d  loss %.4f  val IoU %.4f  F1 %.4f  (%.0fs)%s"
                  % (ep, tot / max(len(dl_tr), 1), iou, f1, time.time() - t0, mark), flush=True)
        if patience >= 35:
            print("早停：35 轮无提升", flush=True)
            break
    print("最优 F1 %.4f @ ep %d  -> %s" % (best, best_ep, a.out))


if __name__ == "__main__":
    main()
