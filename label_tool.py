"""
耕地变化检测 · 人工精标工具
启动: python label_tool.py
浏览器打开 http://127.0.0.1:8765
"""
import base64, csv, io, json, os, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import rasterio
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MAN = r"D:\cropchg\dataset\manifest.csv"
WORK = r"D:\cropchg\labels_work"
REF = r"D:\cropchg\labels_refine"
PORT = 8765
SIZE = 512

os.makedirs(WORK, exist_ok=True)
os.makedirs(REF, exist_ok=True)

ITEMS = []          # [{id, path, ratio, cls}]
CACHE = {}          # id -> (before_img, after_img)


def sid(path):
    return os.path.splitext(os.path.basename(path))[0]


def load_manifest(top_only=False):
    global ITEMS
    if not os.path.exists(MAN):
        print("缺 manifest:", MAN); sys.exit(1)
    rows = list(csv.DictReader(open(MAN, encoding="utf-8")))
    done = set(x[:-4] for x in os.listdir(REF) if x.endswith(".png"))
    order = {"mid": 0, "pos": 1, "neg": 2}
    rows = [r for r in rows if sid(r["path"]) not in done]
    rows.sort(key=lambda r: (order.get(r["cls"], 9), abs(float(r["ratio"]) - 0.012)))
    ITEMS = [dict(id=sid(r["path"]), path=r["path"], ratio=float(r["ratio"]),
                  cls=r["cls"], region=r["region"], aoi=r.get("aoi", "")) for r in rows]
    if top_only:
        topj = os.path.join(REF, "_top50.json")
        if os.path.exists(topj):
            keep = json.load(open(topj, encoding="utf-8"))["ids"]
            rank = {k: i for i, k in enumerate(keep)}
            ITEMS = [it for it in ITEMS if it["id"] in rank]
            ITEMS.sort(key=lambda it: rank[it["id"]])
            print("【精标模式】只加载最清楚的 %d 张" % len(ITEMS))
        else:
            print("缺 _top50.json，先跑 pick_top50.py")
    print("待标 %d 个（已标 %d 个）" % (len(ITEMS), len(done)))


def stretch(a, lo=2, hi=98):
    x = a.astype(np.float32)
    v = x[x > 0]
    if v.size < 100:
        return np.zeros_like(x, dtype=np.uint8)
    p1, p2 = np.percentile(v, lo), np.percentile(v, hi)
    x = np.clip((x - p1) / max(p2 - p1, 1e-6), 0, 1)
    return (x ** 0.8 * 255).astype(np.uint8)


def render(path):
    with rasterio.open(path) as ds:
        a = ds.read()
    out = []
    for off in (0, 4):
        rgb = a[off:off + 3][::-1]              # B4,B3,B2 -> R,G,B
        img = np.stack([stretch(rgb[i]) for i in range(3)], -1)
        out.append(Image.fromarray(img).resize((SIZE, SIZE), Image.LANCZOS))
    return out


def get_pair(item):
    if item["id"] in CACHE:
        return CACHE[item["id"]]
    b, af = render(item["path"])
    CACHE[item["id"]] = (b, af)
    return b, af


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>耕地变化精标</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111;color:#ddd;font:14px/1.5 system-ui,'Microsoft YaHei'}
header{padding:8px 14px;background:#1b1b1b;display:flex;gap:14px;align-items:center;border-bottom:1px solid #2c2c2c;position:sticky;top:0;z-index:9}
h1{font-size:15px;margin:0;font-weight:600;color:#e8c37a}
.stat{color:#888;font-size:12px}
button{background:#2a2a2a;color:#ddd;border:1px solid #3a3a3a;padding:5px 12px;border-radius:5px;cursor:pointer;font-size:13px}
button:hover{background:#343434;border-color:#555}
button.primary{background:#3d5a3d;border-color:#4d7a4d;color:#cfe}
button.warn{background:#4a3030;border-color:#6a4040}
.wrap{display:flex;gap:12px;padding:12px;justify-content:center}
.pane{position:relative}
.pane canvas{display:block;border-radius:4px;background:#000;width:min(46vw,660px);height:auto}
.lbl{position:absolute;top:6px;left:8px;background:#000a;padding:1px 7px;border-radius:3px;font-size:12px;color:#aaa}
#ovl{position:absolute;left:0;top:0;cursor:crosshair;touch-action:none}
#ring{position:absolute;border:1.5px solid rgba(255,255,255,.85);border-radius:50%;pointer-events:none;display:none;box-shadow:0 0 0 1px rgba(0,0,0,.6) inset,0 0 0 1px rgba(0,0,0,.6);mix-blend-mode:difference}
.side{width:230px;flex-shrink:0;font-size:13px}
.kv{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid #222}
.kv b{color:#bbb;font-weight:500}.kv span{color:#e0e0e0}
.tip{color:#777;font-size:12px;margin-top:12px;line-height:1.7}
kbd{background:#262626;border:1px solid #3a3a3a;border-radius:3px;padding:0 4px;font-size:11px}
input[type=range]{width:100%}
</style></head><body>
<header>
  <h1>耕地变化 · 人工精标</h1>
  <span class="stat" id="prog">加载中…</span>
  <button onclick="undo()">撤销 <kbd>Ctrl+Z</kbd></button>
  <button onclick="redo()">重做 <kbd>Ctrl+Y</kbd></button>
  <button onclick="prev()">上一个 <kbd>←</kbd></button>
  <button onclick="next()">下一个 <kbd>→</kbd></button>
  <button onclick="clearMask()">清空 <kbd>Del</kbd></button>
  <button class="primary" onclick="save()">保存并下一个 <kbd>Enter</kbd></button>
  <div style="flex:1"></div>
  <span style="font-size:12px;color:#888">置信度</span>
  <button id="cHigh" onclick="setConf('high')" style="padding:5px 10px">高 <kbd>Z</kbd></button>
  <button id="cMid"  onclick="setConf('mid')"  style="padding:5px 10px">中 <kbd>X</kbd></button>
  <button id="cLow"  onclick="setConf('low')"  style="padding:5px 10px">低 <kbd>C</kbd></button>
  <button id="cUns"  onclick="setConf('unsure')" style="padding:5px 10px">不确定 <kbd>V</kbd></button>
  <label style="font-size:12px;color:#888">笔刷 <input id="brush" type="range" min="4" max="60" value="18" style="width:90px;vertical-align:middle"> <span id="bsz" style="color:#e8c37a;display:inline-block;width:20px">18</span></label>
</header>
<div class="wrap">
  <div class="pane"><canvas id="cb" width="512" height="512"></canvas><div class="lbl">变化前</div></div>
  <div class="pane"><canvas id="co" width="512" height="512" style="cursor:crosshair;touch-action:none"></canvas><div id="ring"></div><div class="lbl">变化后 · 涂变化区域</div></div>
  <div class="side">
    <div class="kv"><b>文件</b><span id="fid" style="font-size:11px"></span></div>
    <div class="kv"><b>区域</b><span id="freg"></span></div>
    <div class="kv"><b>AOI</b><span id="faoi"></span></div>
    <div class="kv"><b>弱标签</b><span id="fcls"></span></div>
    <div class="kv"><b>变化率</b><span id="fratio"></span></div>
    <div class="tip">
      <b style="color:#e8c37a">怎么标</b><br>
      · 在右侧画布上涂<b>真的变了</b>的地方<br>
      · 新增建筑、道路、水塘、撂荒、改种 = 变化<br>
      · 季节差异、云影、阴影 = <b>不算</b><br>
      · 边界贴真实轮廓，别放大<br><br>
      <b style="color:#e8c37a">快捷键</b><br>
      涂 = 左键拖　擦 = 右键拖<br>
      <kbd>Enter</kbd> 保存　<kbd>S</kbd> 跳过　<kbd>C</kbd> 清空
    </div>
  </div>
</div>
<script>
let items=[], cur=0, drawing=false, erase=false;
let conf='mid';
function setConf(v){
  conf=v;
  const m={high:['cHigh','#2d5a35'], mid:['cMid','#5a5220'],
           low:['cLow','#5a3030'], unsure:['cUns','#4a3060']};
  for(const k in m){ const el=document.getElementById(m[k][0]); if(el){ el.style.background='#2a2a2a'; el.style.borderColor='#3a3a3a'; el.style.color='#ddd'; } }
  const cur_=m[v]; const el=document.getElementById(cur_[0]);
  if(el){ el.style.background=cur_[1]; el.style.borderColor='#999'; el.style.color='#fff'; }
  const ring=document.getElementById('ring');
  if(ring) ring.style.borderColor=RINGC[v]||'#fff';
}
const co=document.getElementById('co');
const xc=co.getContext('2d');
const W=512,H=512;
const LEVELS=['high','mid','low','unsure'];
const LVAL={high:50, mid:100, low:150, unsure:200};   // 灰度值 = 级别*50
const mkCv=()=>{const c=document.createElement('canvas');c.width=W;c.height=W;return c;};
let masks={}, xM={};
LEVELS.forEach(k=>{ masks[k]=mkCv(); xM[k]=masks[k].getContext('2d'); });
let tmp=mkCv(); const xt=tmp.getContext('2d');
let wash=mkCv(); const xw=wash.getContext('2d');
let uni=mkCv(); const xu=uni.getContext('2d');
let enc=mkCv(); const xe=enc.getContext('2d');
let afterImg=null, beforeImg=null;
let undoStack=[], redoStack=[], MAXHIST=25;
const TINT={high:'rgba(70,225,130,0.45)', mid:'rgba(250,205,60,0.45)',
            low:'rgba(240,80,70,0.45)', unsure:'rgba(175,120,240,0.45)'};
const RINGC={high:'rgba(110,255,165,.95)', mid:'rgba(255,215,100,.95)',
             low:'rgba(255,110,95,.95)', unsure:'rgba(205,155,255,.95)'};

function snap(){
  undoStack.push(LEVELS.map(k=>xM[k].getImageData(0,0,W,H)));
  if(undoStack.length>MAXHIST) undoStack.shift();
  redoStack.length=0;
}
function restore(st){ LEVELS.forEach((k,i)=>xM[k].putImageData(st[i],0,0)); paint(); }
function undo(){
  if(!undoStack.length) return;
  redoStack.push(LEVELS.map(k=>xM[k].getImageData(0,0,W,H)));
  restore(undoStack.pop());
}
function redo(){
  if(!redoStack.length) return;
  undoStack.push(LEVELS.map(k=>xM[k].getImageData(0,0,W,H)));
  restore(redoStack.pop());
}
function prev(){ if(cur>0) load(cur-1); }
function next(){ if(cur<items.length-1) load(cur+1); }

function resetMask(){ LEVELS.forEach(k=>xM[k].clearRect(0,0,W,H)); paint(); }

function paint(){
  xc.clearRect(0,0,W,H);
  if(afterImg && afterImg.complete){ xc.drawImage(afterImg,0,0,W,H); }
  else { xc.fillStyle='#111'; xc.fillRect(0,0,W,H); return; }
  // 三色并集
  xu.clearRect(0,0,W,H);
  LEVELS.forEach(k=>xu.drawImage(masks[k],0,0));
  // 未涂压暗
  xc.fillStyle='rgba(0,0,0,0.34)'; xc.fillRect(0,0,W,H);
  // 涂过的地方恢复原亮度
  xt.clearRect(0,0,W,H);
  xt.drawImage(afterImg,0,0,W,H);
  xt.globalCompositeOperation='destination-in';
  xt.drawImage(uni,0,0);
  xt.globalCompositeOperation='source-over';
  xc.drawImage(tmp,0,0);
  // 按置信度分别上色
  for(const k of LEVELS){
    xw.clearRect(0,0,W,H);
    xw.fillStyle=TINT[k]; xw.fillRect(0,0,W,H);
    xw.globalCompositeOperation='destination-in';
    xw.drawImage(masks[k],0,0);
    xw.globalCompositeOperation='source-over';
    xc.drawImage(wash,0,0);
  }
}

let stroke=mkCv(); const xst=stroke.getContext('2d');
const PRI={mid:1, low:2, high:3, unsure:4};   // 高/低/不确定 可覆盖 中；高优先于低

function drawAt(x,y){
  const r=brushPx()/2;
  if(erase){
    LEVELS.forEach(k=>{
      const g=xM[k];
      g.globalCompositeOperation='destination-out';
      g.beginPath(); g.arc(x,y,r,0,7); g.fill();
      g.globalCompositeOperation='source-over';
    });
    paint();
    return;
  }
  const p=PRI[conf];
  // 生成这一笔
  xst.clearRect(0,0,W,H);
  xst.fillStyle='#fff';
  xst.beginPath(); xst.arc(x,y,r,0,7); xst.fill();
  // 剔掉更高优先级已经占住的像素（低/中不能盖掉高）
  xst.globalCompositeOperation='destination-out';
  LEVELS.forEach(k=>{ if(PRI[k] > p) xst.drawImage(masks[k],0,0); });
  xst.globalCompositeOperation='source-over';
  // 擦掉范围内所有不高于本档的旧像素
  LEVELS.forEach(k=>{
    if(PRI[k] <= p){
      const g=xM[k];
      g.globalCompositeOperation='destination-out';
      g.drawImage(stroke,0,0);
      g.globalCompositeOperation='source-over';
    }
  });
  // 落到本档
  xM[conf].drawImage(stroke,0,0);
  paint();
}
function pos(e){ const r=co.getBoundingClientRect(); return [ (e.clientX-r.left)*W/r.width, (e.clientY-r.top)*H/r.height ]; }
co.addEventListener('pointerdown',e=>{
  e.preventDefault();
  drawing=true; erase=(e.button===2)||e.shiftKey;
  co.setPointerCapture(e.pointerId);
  snap();
  const [x,y]=pos(e); drawAt(x,y);
});
co.addEventListener('pointermove',e=>{ if(!drawing) return; const [x,y]=pos(e); drawAt(x,y); });
co.addEventListener('pointerup',()=>{ drawing=false; });
co.addEventListener('pointercancel',()=>{ drawing=false; });
co.addEventListener('contextmenu',e=>e.preventDefault());

// 滚轮调笔刷 + 笔刷光标圈
const ring=document.getElementById('ring');
function brushPx(){ return +document.getElementById('brush').value; }
function moveRing(e){
  const r=co.getBoundingClientRect();
  const sc=r.width/W;
  const d=brushPx()*sc;
  ring.style.display='block';
  ring.style.width=d+'px'; ring.style.height=d+'px';
  ring.style.left=(e.clientX-r.left-d/2)+'px';
  ring.style.top=(e.clientY-r.top-d/2)+'px';
}
co.addEventListener('wheel',e=>{
  e.preventDefault();
  const s=document.getElementById('brush');
  const step=e.deltaY<0?2:-2;
  s.value=Math.max(+s.min, Math.min(+s.max, +s.value+step));
  document.getElementById('bsz').textContent=s.value;
  moveRing(e);
},{passive:false});
co.addEventListener('pointermove',moveRing);
co.addEventListener('pointerenter',moveRing);
co.addEventListener('pointerleave',()=>{ ring.style.display='none'; });
document.getElementById('brush').addEventListener('input',e=>{
  document.getElementById('bsz').textContent=e.target.value;
});

function load(i){
  if(i>=items.length){ document.getElementById('prog').textContent='全部标完 ✔'; return; }
  cur=i; const it=items[i];
  document.getElementById('prog').textContent=`第 ${i+1} / ${items.length} 个`;
  document.getElementById('fid').textContent=it.id;
  document.getElementById('freg').textContent=it.region;
  document.getElementById('faoi').textContent=it.aoi||'-';
  document.getElementById('fcls').textContent={pos:'有变化',neg:'无变化',mid:'灰区'}[it.cls]||it.cls;
  document.getElementById('fratio').textContent=(it.ratio*100).toFixed(2)+'%';
  afterImg=null; resetMask(); undoStack=[]; redoStack=[];
  const b=new Image(), a=new Image();
  b.onload=()=>document.getElementById('cb').getContext('2d').drawImage(b,0,0,W,H);
  a.onload=()=>{
    afterImg=a;
    const ca=document.getElementById('cb');   // 不再单独显示变化后
    paint();
  };
  b.src='/img/'+it.id+'_bef.png'; a.src='/img/'+it.id+'_aft.png';
  resetMask();
}
function buildEnc(){
  xe.clearRect(0,0,W,H);
  for(const k of LEVELS){
    const v=LVAL[k];
    xw.clearRect(0,0,W,H);
    xw.drawImage(masks[k],0,0);
    xw.globalCompositeOperation='source-in';
    xw.fillStyle='rgb('+v+','+v+','+v+')'; xw.fillRect(0,0,W,H);
    xw.globalCompositeOperation='source-over';
    xe.drawImage(wash,0,0);
  }
  return enc.toDataURL('image/png');
}
function save(){
  const it=items[cur]; if(!it) return;
  const url=buildEnc();
  fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:it.id,at:url,cls:it.cls,aoi:it.aoi,region:it.region,conf:conf})})
    .then(r=>r.json()).then(d=>{ if(d.ok) load(cur+1); else alert('保存失败: '+d.err); });
}
function skip(){ load(cur+1); }
function clearMask(){ snap(); resetMask(); }
document.addEventListener('keydown',e=>{
  if(e.ctrlKey && (e.key==='z'||e.key==='Z')){ e.preventDefault(); undo(); return; }
  if(e.ctrlKey && (e.key==='y'||e.key==='Y')){ e.preventDefault(); redo(); return; }
  if(e.key==='ArrowLeft'){ e.preventDefault(); prev(); return; }
  if(e.key==='ArrowRight'){ e.preventDefault(); next(); return; }
  if(e.key==='z'||e.key==='Z'){ setConf('high'); return; }
  if(e.key==='x'||e.key==='X'){ setConf('mid');  return; }
  if(e.key==='c'||e.key==='C'){ setConf('low');  return; }
  if(e.key==='v'||e.key==='V'){ setConf('unsure'); return; }
  if(e.key==='Enter'){ e.preventDefault(); save(); }
  else if(e.key==='s'||e.key==='S'){ skip(); }
  else if(e.key==='Backspace'||e.key==='Delete'){ e.preventDefault(); clearMask(); }
});
setConf('mid');
fetch('/api/list').then(r=>r.json()).then(d=>{ items=d.items; load(0); });
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p == "/":
            return self._send(200, PAGE)
        if p == "/api/list":
            done = set(x[:-4] for x in os.listdir(REF) if x.endswith(".png"))
            left = [it for it in ITEMS if it["id"] not in done]
            return self._send(200, json.dumps({"items": left, "done": len(done)}), "application/json")
        if p.startswith("/img/"):
            fn = p[5:]
            sid_ = fn.rsplit("_", 1)[0]
            item = next((i for i in ITEMS if i["id"] == sid_), None)
            if not item:
                return self._send(404, "not found", "text/plain")
            try:
                b, af = get_pair(item)
                img = b if fn.endswith("_bef.png") else af
                buf = io.BytesIO(); img.save(buf, "PNG")
                return self._send(200, buf.getvalue(), "image/png")
            except Exception as e:
                return self._send(500, str(e), "text/plain")
        return self._send(404, "not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            return self._send(404, "{}", "application/json")
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n).decode("utf-8"))
        try:
            b64 = data["at"].split(",", 1)[1]
            img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
            g = np.array(img).astype(np.int16)
            lvl = np.clip(np.round(g / 50.0).astype(np.int16), 0, 4).astype(np.uint8)
            # 1=高 2=中 3=低 4=不确定 0=未涂
            binary = np.zeros(lvl.shape, dtype=np.uint8)
            binary[(lvl >= 1) & (lvl <= 3)] = 1          # 有变化
            binary[lvl == 4] = 255                       # 忽略（训练时掩掉）
            dst = os.path.join(REF, data["id"] + ".png")
            Image.fromarray(binary).save(dst)
            cdir = os.path.join(REF, "conf_map")
            os.makedirs(cdir, exist_ok=True)
            Image.fromarray(lvl).save(os.path.join(cdir, data["id"] + ".png"))
            px = {k: int((lvl == v).sum()) for k, v in
                  {"high": 1, "mid": 2, "low": 3, "unsure": 4}.items()}
            n = px["high"] + px["mid"] + px["low"]
            tot = n + px["unsure"]
            dom = "high"
            if n:
                dom = "high" if px["high"] / n >= 0.5 else ("mid" if (px["high"] + px["mid"]) / n >= 0.5 else "low")
            meta = {k: data.get(k) for k in ("id", "cls", "aoi", "region")}
            meta["conf"] = dom if n else data.get("conf", "mid")
            meta["conf_brush"] = data.get("conf", "mid")
            meta.update({"px_" + k: v for k, v in px.items()})
            meta["changed_ratio"] = float((lvl >= 1).sum() - px["unsure"]) / float(lvl.size)
            meta["ignore_ratio"] = float(px["unsure"]) / float(lvl.size)
            with open(os.path.join(REF, "_meta.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            cf = os.path.join(REF, "confidence.csv")
            new = not os.path.exists(cf)
            with open(cf, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["id", "conf", "px_high", "px_mid", "px_low", "px_unsure",
                                "weak_cls", "aoi", "region", "changed_ratio", "ignore_ratio"])
                w.writerow([meta["id"], meta["conf"], px["high"], px["mid"], px["low"],
                            px["unsure"], meta["cls"], meta["aoi"], meta["region"],
                            round(meta["changed_ratio"], 5), round(meta["ignore_ratio"], 5)])
            return self._send(200, json.dumps({"ok": True}), "application/json")
        except Exception as e:
            return self._send(200, json.dumps({"ok": False, "err": str(e)}), "application/json")


def main():
    top = "--top" in sys.argv
    load_manifest(top_only=top)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    url = "http://127.0.0.1:%d" % PORT
    print("服务已启动:", url)
    print("标注结果写入:", REF)
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
