"""
挑出最清楚的样本（供精标）
判据：两期均无云掩膜洞 + 雾霾低 + 纹理清晰
输出: D:\cropchg\labels_refine\_top50.json
"""
import csv, json, os, sys
import numpy as np
import rasterio

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MAN = r"D:\cropchg\dataset\manifest.csv"
OUTJ = r"D:\cropchg\labels_refine\_top50.json"
N = 50


def metrics(path):
    with rasterio.open(path) as ds:
        a = ds.read().astype(np.float32)
    t1, t2 = a[:4], a[4:8]
    # 有效像元：任一波段 >0
    v1 = float(((t1 > 0).all(0)).mean())
    v2 = float(((t2 > 0).all(0)).mean())
    valid = min(v1, v2)
    # 雾霾：蓝/红 比越高越浑浊
    def haze(t):
        r = np.median(t[2][t[2] > 0]) if (t[2] > 0).any() else 1
        b = np.median(t[0][t[0] > 0]) if (t[0] > 0).any() else 1
        return float(b / max(r, 1e-6))
    hz = max(haze(t1), haze(t2))
    # 纹理：绿波段局部方差（越大越清晰）
    def tex(t):
        g = t[1]
        ok = g > 0
        if ok.sum() < 1000:
            return 0.0
        a = g[:-1, :-1]
        b = g[1:, :-1]
        c = g[:-1, 1:]
        ok2 = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:]
        if not ok2.any():
            return 0.0
        d = (np.abs(b - a) + np.abs(c - a))[ok2]
        return float(d.mean())
    tx = min(tex(t1), tex(t2))
    # 亮度过曝/过暗检查：中位亮度接近 0 或 1 的排除
    med = float(np.median(t2[2][t2[2] > 0])) if (t2[2] > 0).any() else 0
    return dict(valid=valid, haze=hz, texture=tx, bright=med)


def main():
    rows = list(csv.DictReader(open(MAN, encoding="utf-8")))
    res = []
    for i, r in enumerate(rows):
        try:
            m = metrics(r["path"])
        except Exception as e:
            continue
        # 硬门槛（按实测分布定）
        if m["valid"] < 0.995:
            continue
        if m["haze"] > 1.10:
            continue
        if not (0.030 < m["bright"] < 0.120):
            continue
        if m["texture"] < 0.012:
            continue
        m["id"] = os.path.splitext(os.path.basename(r["path"]))[0]
        m["path"] = r["path"]
        m["weak_cls"] = r["cls"]
        m["ratio"] = float(r["ratio"])
        m["aoi"] = r.get("aoi", "")
        m["region"] = r["region"]
        res.append(m)
        if (i + 1) % 200 == 0:
            print("  已扫 %d/%d，合格 %d" % (i + 1, len(rows), len(res)), flush=True)

    print("硬门槛通过：%d 个" % len(res))
    # 排序：雾霾低优先，其次纹理高，其次亮度居中
    res.sort(key=lambda m: (round(m["haze"], 3), -round(m["texture"], 5),
                            abs(m["bright"] - 0.2)))
    top = res[:N]
    os.makedirs(os.path.dirname(OUTJ), exist_ok=True)
    json.dump({"ids": [m["id"] for m in top], "detail": top},
              open(OUTJ, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n选出的 %d 张：" % len(top))
    print("%-22s %-6s %-6s %6s %6s %6s %6s" % ("文件", "区", "弱标签", "有效", "雾霾", "纹理", "亮度"))
    for m in top:
        print("%-22s %-6s %-6s %6.3f %6.3f %6.4f %6.3f" % (
            m["id"][:22], m["region"], m["weak_cls"], m["valid"], m["haze"],
            m["texture"], m["bright"]))
    ch = sum(1 for m in top if m["weak_cls"] == "pos")
    print("\n其中有变化 %d / 无变化 %d / 灰区 %d" % (
        ch, sum(1 for m in top if m["weak_cls"] == "neg"),
        sum(1 for m in top if m["weak_cls"] == "mid")))
    print("清单 →", OUTJ)


if __name__ == "__main__":
    main()
