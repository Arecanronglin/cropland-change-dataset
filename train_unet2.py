"""
双时相变化检测 训练 v2：更强的数据增强 + 类别加权 + 早停
用法: python train_unet2.py [--epochs 120]
"""
import argparse, csv, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import rasterio

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MAN = r"D:\cropchg\dataset\manifest.csv"
CKPT = r"D:\cropchg\dataset\best_v2.pt"


class CDDataset(Dataset):
    def __init__(self, rows, train=False):
        self.rows = rows
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with rasterio.open(self.rows[i]["path"]) as ds:
            a = ds.read().astype(np.float32)
        x = np.concatenate([a[:4], a[4:8]], 0)
        x = np.where(x < 0, 0.0, x)
        y = a[8]
        valid = (y != 255).astype(np.float32)
        y = (np.where(y == 255, 0.0, y) > 0).astype(np.float32)

        if self.train:
            # 几何增强：t1/t2/label 同步变换
            if random.random() < 0.5:
                x = x[:, :, ::-1]; y = y[:, ::-1]; valid = valid[:, ::-1]
            if random.random() < 0.5:
                x = x[:, ::-1, :]; y = y[::-1, :]; valid = valid[::-1, :]
            k = random.randint(0, 3)
            if k:
                x = np.rot90(x, k, axes=(1, 2))
                y = np.rot90(y, k); valid = np.rot90(valid, k)
            # 辐射增强：只动影像，不动标签
            if random.random() < 0.5:
                x = x * random.uniform(0.85, 1.15)
            if random.random() < 0.3:
                x = x + random.uniform(-0.03, 0.03)
            x = np.clip(x, 0, 1)

        x = np.ascontiguousarray(x); y = np.ascontiguousarray(y); valid = np.ascontiguousarray(valid)
        return (torch.from_numpy(x), torch.from_numpy(y)[None], torch.from_numpy(valid)[None])


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, cin=8, base=32):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3, self.e4 = conv(cin, b), conv(b, b*2), conv(b*2, b*4), conv(b*4, b*8)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(b*8, b*4, 2, 2); self.d3 = conv(b*8, b*4)
        self.u2 = nn.ConvTranspose2d(b*4, b*2, 2, 2); self.d2 = conv(b*4, b*2)
        self.u1 = nn.ConvTranspose2d(b*2, b, 2, 2);     self.d1 = conv(b*2, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def loss_fn(pred, y, valid, pos_w):
    bce = F.binary_cross_entropy_with_logits(pred, y, reduction="none",
                                             pos_weight=torch.tensor(pos_w, device=pred.device))
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(pred) * valid
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval()
    tp = fp = fn = 0
    for x, y, v in dl:
        x, y, v = x.to(dev), y.to(dev), v.to(dev)
        p = (torch.sigmoid(model(x)) > 0.5).float() * v
        tp += ((p == 1) & (y == 1)).sum().item()
        fp += ((p == 1) & (y == 0)).sum().item()
        fn += ((p == 0) & (y == 1)).sum().item()
    iou = tp / max(tp + fp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return iou, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(MAN, encoding="utf-8")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] in ("val", "test")]
    print("train %d / val %d" % (len(tr), len(va)), flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("设备:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)

    # 类别不平衡：正样本像元少，按比例加权
    pos = neg = 0
    for r in tr:
        with rasterio.open(r["path"]) as ds:
            lab = np.round(ds.read(9))
        pos += int(((lab > 0) & (lab != 255)).sum())
        neg += int(((lab == 0)).sum())
    pos_w = float(np.clip(neg / max(pos, 1), 1.0, 12.0))
    print("正/负像元 %d / %d  pos_weight=%.2f" % (pos, neg, pos_w), flush=True)

    dl_tr = DataLoader(CDDataset(tr, True), batch_size=a.bs, shuffle=True, num_workers=0, drop_last=True)
    dl_va = DataLoader(CDDataset(va, False), batch_size=a.bs, shuffle=False, num_workers=0)

    model = UNet(8, a.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    best, best_ep, patience = -1, 0, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, v in dl_tr:
            x, y, v = x.to(dev), y.to(dev), v.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y, v, pos_w)
            loss.backward(); opt.step()
            tot += loss.item()
        sch.step()
        iou, f1 = evaluate(model, dl_va, dev)
        mark = ""
        if f1 > best:
            best, best_ep, patience = f1, ep, 0
            torch.save({"model": model.state_dict(), "iou": iou, "f1": f1, "args": vars(a)}, CKPT)
            mark = "  <- best"
        else:
            patience += 1
        if ep % 5 == 0 or mark:
            print("ep %03d  loss %.4f  val IoU %.4f  F1 %.4f  (%.0fs)%s" % (
                ep, tot/max(len(dl_tr),1), iou, f1, time.time()-t0, mark), flush=True)
        if patience >= 30:
            print("早停：30 轮无提升", flush=True)
            break
    print("最优 F1 %.4f @ ep %d  -> %s" % (best, best_ep, CKPT), flush=True)


if __name__ == "__main__":
    main()
