"""
只从指定 AOI 拉样本，带「坐标去重」和「批次号」
用法: python fetch_extra.py HN 40 b2
"""
import glob, json, os, re, sys, time
import numpy as np
import rasterio
from rasterio.warp import transform as wtr
sys.path.insert(0, r"D:\cropchg")
import fetch_s2 as F

os.environ.update({"NO_PROXY": "*", "no_proxy": "*"})

NEW = {
    "HN": [
        ("hn_lly", [111.55, 29.35, 111.90, 29.63]),   # 澧阳平原
        ("hn_nx",  [112.30, 29.05, 112.65, 29.33]),   # 南县 洞庭湖腹地
        ("hn_hy",  [112.60, 26.35, 112.95, 26.63]),   # 衡阳盆地
        ("hn_cs",  [112.55, 28.10, 112.90, 28.38]),   # 长沙-宁乡
    ],
    "JX": [
        ("jx_yg",  [116.55, 28.55, 116.90, 28.83]),   # 余干 鄱阳湖东
        ("jx_fz",  [116.25, 27.85, 116.60, 28.13]),   # 抚州临川
        ("jx_fc",  [115.55, 28.05, 115.90, 28.33]),   # 丰城-樟树
        ("jx_sc",  [114.55, 26.35, 114.90, 26.63]),   # 遂川-万安
    ],
}
TOL = 0.008   # 约 900 m，已有样本 900m 内视为重复


def build_index(outdir):
    """从已有 tif 反算每个样本中心的经纬度"""
    idx = []
    for f in glob.glob(os.path.join(outdir, "*.tif")):
        try:
            with rasterio.open(f) as ds:
                t = ds.transform
                cx = t.c + t.a * (ds.width / 2)
                cy = t.f + t.e * (ds.height / 2)
                lon, lat = wtr(ds.crs, "EPSG:4326", [cx], [cy])
                idx.append((lon[0], lat[0]))
        except Exception:
            pass
    return idx


def dup(idx, lon, lat):
    for x, y in idx:
        if abs(x - lon) < TOL and abs(y - lat) < TOL:
            return True
    return False


def main():
    rid = sys.argv[1]
    per = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    batch = sys.argv[3] if len(sys.argv) > 3 else "b2"
    reg = F.REGIONS[rid]
    outdir = os.path.join(F.OUT, rid)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()

    idx = build_index(outdir)
    print("[%s] 已有 %d 个样本，开始去重抓取（目标每 AOI +%d，批次 %s）"
          % (rid, len(idx), per, batch), flush=True)

    allbox = [min(a[1][0] for a in NEW[rid]), min(a[1][1] for a in NEW[rid]),
              max(a[1][2] for a in NEW[rid]), max(a[1][3] for a in NEW[rid])]
    c1 = F.search_items(allbox, reg["w1"])
    c2 = F.search_items(allbox, reg["w2"])
    print("  候选景 T1 %d / T2 %d (%.0fs)" % (len(c1), len(c2), time.time() - t0), flush=True)

    scenes, ok = {}, 0
    for tag, rect in NEW[rid]:
        centers = F.grid(rect, F.PX)
        got_here = 0
        skip_dup = 0
        for lon, lat in centers:
            if got_here >= per:
                break
            if dup(idx, lon, lat):
                skip_dup += 1
                continue
            cands = [it for it in c1 if F.in_bbox(it, lon, lat)]
            cands2 = [it for it in c2 if F.in_bbox(it, lon, lat)]
            got = None
            for a in cands[:3]:
                for b in cands2[:3]:
                    try:
                        sa = scenes.setdefault(a["id"], F.Scene(a))
                        sb = scenes.setdefault(b["id"], F.Scene(b))
                        x1, tr, crs = sa.read(lon, lat)
                        if x1 is None:
                            continue
                        x2, _, _ = sb.read(lon, lat)
                        if x2 is None:
                            continue
                        got = (x1, x2, tr, crs); break
                    except Exception:
                        continue
                if got:
                    break
            if not got:
                continue
            x1, x2, tr, crs = got
            stack = np.concatenate([x1, x2], 0)
            if float((stack[0] > 0).mean()) < F.MIN_VALID:
                continue
            ok += 1; got_here += 1
            idx.append((lon, lat))
            start = max([int(m) for m in (re.findall(r'_b\\d+_(\\d+)\\.tif$', os.path.basename(x)) for x in glob.glob(os.path.join(outdir, '%s_%s_%s_*.tif' % (rid, tag, batch))) for m in m)] or [0]) + 1
            prof = dict(driver="GTiff", height=F.PX, width=F.PX, count=8, dtype="float32",
                        nodata=-1.0, compress="deflate", tiled=True,
                        blockxsize=128, blockysize=128, crs=crs, transform=tr)
            fn = os.path.join(outdir, "%s_%s_%s_%02d.tif" % (rid, tag, batch, start))
            with rasterio.open(fn, "w", **prof) as o:
                o.write(stack)
                for i, nm in enumerate(["t1_blue", "t1_green", "t1_red", "t1_nir",
                                        "t2_blue", "t2_green", "t2_red", "t2_nir"]):
                    o.set_band_description(i + 1, nm)
            print("    %s (%.0fs, 有效%.0f%%)" % (os.path.basename(fn), time.time() - t0,
                                                 (stack[0] > 0).mean() * 100), flush=True)
        print("  AOI %s: 新增 %d，跳过重复 %d" % (tag, got_here, skip_dup), flush=True)
    print("[%s] 完成，新增 %d 个，耗时 %.0fs" % (rid, ok, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
