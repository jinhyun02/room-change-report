#!/usr/bin/env python3
"""[새 장면 세트 전용 복사본, 원본 label_real.py는 수정하지 않음] 실제 변화 쌍의 정답 마스크를 만드는 브라우저 라벨링 도구 (추가 설치 없음: opencv, numpy, pillow 만 사용).

실행:  python label_real_extra.py      -> 브라우저(Windows)에서 http://localhost:8000 접속
입력:  real_pairs_extra/pairs.csv, real_pairs_extra/*_before|after|same.jpg
출력:  real_masks_extra/<space>_<scene>.png   (after 사진과 같은 크기, 변화 영역=255, 나머지=0)

- 마스크는 '있던 것에서 새로 생긴 물체/자국'을 after 사진 위에 칠한다.
- 메모에 '밝기'가 들어간 장면은 자동으로 빈 마스크(변화 없음)로 저장된다.
- same 사진은 정답이 항상 빈 마스크라서 따로 저장하지 않는다.
- _extra: 기존 real_pairs/ · real_masks* 등은 읽지도 쓰지도 않는다(경로 검사로 멈춤). 사전 예측(--pre, SAM 3) 기능은 없앴다(blind 라벨링).
"""
import argparse
import base64
import csv
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image

# ---- 새 장면 세트 전용(_extra): 기존 데이터 경로는 읽지도 쓰지도 않는다 ----
_ROOT = Path(__file__).resolve().parent
_FORBID = [_ROOT / n for n in ("real_in", "real_pairs", "real_masks", "real_masks_blind", "raw", "incoming",
                               "synth", "publish", "publish_v2", "hf_upload", "real_reports", "results")]


def _check_path(p, what):
    """기존 데이터 폴더(또는 그 안)를 가리키면 멈춘다."""
    rp = Path(p).resolve()
    for f in _FORBID:
        f = f.resolve()
        if rp == f or f in rp.parents:
            raise SystemExit(f"!! {what}={p} 는 기존 데이터 경로({f.name}/)라 쓰지 않는다 -> 멈춤")


WORK = 1024          # 화면에서 칠하는 해상도(긴 변). 저장할 때 원본 크기로 되돌린다.
ST = {}


def tag_of(r):
    return f"{r['space']}_{r['scene']}"


def load_rows(pairs_dir):
    with open(pairs_dir / "pairs.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["after"]]
    return rows


def read_bgr(path, max_side=WORK):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        im = cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return im


def png_bytes(arr):
    ok, buf = cv2.imencode(".png", arr)
    return buf.tobytes()


def jpg_bytes(arr):
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


def scene_info(r):
    t = tag_of(r)
    return {"tag": t, "space": r["space"], "scene": r["scene"], "memo": r["memo"],
            "auto_blank": "밝기" in r["memo"], "saved": (ST["out"] / f"{t}.png").exists()}


def auto_blank():
    n = 0
    for r in ST["rows"]:
        p = ST["out"] / f"{tag_of(r)}.png"
        if "밝기" in r["memo"] and not p.exists():
            w, h = Image.open(ST["pairs"] / r["after"]).size
            cv2.imwrite(str(p), np.zeros((h, w), np.uint8))
            n += 1
    return n


def grabcut(tag, rect):
    r = ST["by_tag"][tag]
    img = read_bgr(ST["pairs"] / r["after"])
    h, w = img.shape[:2]
    x, y, rw, rh = [int(round(v)) for v in rect]
    x, y = max(0, x), max(0, y)
    rw, rh = min(rw, w - x), min(rh, h - y)
    if rw < 4 or rh < 4:
        return np.zeros((h, w), np.uint8)
    m = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, m, (x, y, rw, rh), bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
    out = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # 사각형 밖은 절대 포함하지 않는다
    keep = np.zeros_like(out); keep[y:y + rh, x:x + rw] = 1
    return out * keep


def save_mask(tag, data_url):
    r = ST["by_tag"][tag]
    raw = base64.b64decode(data_url.split(",", 1)[1])
    m = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    w, h = Image.open(ST["pairs"] / r["after"]).size
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    m = np.where(m > 127, 255, 0).astype(np.uint8)
    cv2.imwrite(str(ST["out"] / f"{tag}.png"), m)
    return float((m > 0).mean())


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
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
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send(200, HTML, "text/html; charset=utf-8")
            if u.path == "/api/scenes":
                return self.send(200, json.dumps([scene_info(r) for r in ST["rows"]], ensure_ascii=False))
            if u.path == "/img":
                r = ST["by_tag"][q["tag"]]
                return self.send(200, jpg_bytes(read_bgr(ST["pairs"] / r[q["role"]])), "image/jpeg")
            if u.path == "/mask":
                p = ST["out"] / f"{q['tag']}.png"
                if not p.exists() and ST.get("pre"):
                    p = ST["pre"] / f"{q['tag']}.png"       # 저장된 마스크가 없으면 SAM 3 사전 예측을 초기값으로
                if not p.exists():
                    return self.send(404, "no mask", "text/plain")
                m = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
                h, w = m.shape
                s = WORK / max(h, w)
                if s < 1:
                    m = cv2.resize(m, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_NEAREST)
                return self.send(200, png_bytes(m), "image/png")
            self.send(404, "not found", "text/plain")
        except Exception as e:
            self.send(500, json.dumps({"error": str(e)}))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            d = json.loads(self.rfile.read(n))
            if self.path == "/api/grabcut":
                return self.send(200, png_bytes(grabcut(d["tag"], d["rect"])), "image/png")
            if self.path == "/api/save":
                ratio = save_mask(d["tag"], d["png"])
                return self.send(200, json.dumps({"ok": True, "ratio": ratio}))
            self.send(404, "not found", "text/plain")
        except Exception as e:
            self.send(500, json.dumps({"error": str(e)}))


HTML = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>변화 마스크 라벨링</title>
<style>
body{margin:0;font:14px sans-serif;background:#1e1e1e;color:#eee;display:flex;height:100vh}
#side{width:230px;overflow:auto;background:#262626;padding:6px;flex:none}
#side div{padding:4px 6px;cursor:pointer;border-radius:4px;white-space:nowrap}
#side div:hover{background:#3a3a3a}#side .cur{background:#2d5a8a}#side .ok::before{content:"✓ ";color:#6c6}
#main{flex:1;padding:8px;overflow:auto}
#bar{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:6px}
button{background:#3b3b3b;color:#eee;border:1px solid #555;border-radius:4px;padding:5px 10px;cursor:pointer}
button.on{background:#2d6a2d}button:hover{background:#4a4a4a}
#refs{display:flex;gap:6px;margin-bottom:6px}#refs div{font-size:12px}#refs img{height:150px;display:block}
#wrap{position:relative;display:inline-block}
canvas{display:block;height:76vh;width:auto}#m,#ov{position:absolute;left:0;top:0;width:100%;height:100%}
#m{opacity:.55;cursor:crosshair}#ov{pointer-events:none}
#msg{margin-left:10px;color:#fc6}
</style></head><body>
<div id="side"></div>
<div id="main">
 <div id="bar">
  <b id="title"></b><span id="memo"></span>
  <button id="bBrush" class="on">브러시 (B)</button><button id="bErase">지우개 (E)</button>
  <button id="bRect">사각형 자동분할 (R)</button>
  크기 <input id="size" type="range" min="2" max="80" value="14"> <span id="sv">14</span>
  <button id="bUndo">되돌리기 (Z)</button><button id="bClear">전체 지우기</button>
  <button id="bSave">저장하고 다음 (S)</button><button id="bBlank">변화 없음으로 저장</button>
  <button id="bPrev">◀</button><button id="bNext">▶</button>
  <span id="msg"></span>
 </div>
 <div id="refs"><div>before<img id="rb"></div><div>same<img id="rs"></div></div>
 <div id="wrap"><canvas id="base"></canvas><canvas id="m"></canvas><canvas id="ov"></canvas></div>
 <p style="color:#aaa;font-size:12px">after 사진 위에 <b>새로 생긴 물체·자국</b>만 칠하세요. 가는 나뭇가지는 브러시 크기를 줄여 따라 그리고, 휴지처럼 덩어리는 사각형 자동분할 후 브러시로 다듬으세요.</p>
</div>
<script>
const $=id=>document.getElementById(id);
const base=$('base'),mc=$('m'),ov=$('ov'),bctx=base.getContext('2d'),mctx=mc.getContext('2d',{willReadFrequently:true}),octx=ov.getContext('2d');
const S={scenes:[],i:-1,mode:'brush',size:14,undo:[],w:0,h:0,drag:null,drawing:false,last:null};
function msg(t){$('msg').textContent=t}
function pos(e){const r=mc.getBoundingClientRect();return[(e.clientX-r.left)*mc.width/r.width,(e.clientY-r.top)*mc.height/r.height]}
function pushUndo(){S.undo.push(mctx.getImageData(0,0,S.w,S.h));if(S.undo.length>30)S.undo.shift()}
function setMode(m){S.mode=m;for(const [k,id] of [['brush','bBrush'],['erase','bErase'],['rect','bRect']])$(id).classList.toggle('on',k===m)}
async function loadImg(src){const im=new Image();im.src=src;await im.decode();return im}
async function open(i){
  if(i<0||i>=S.scenes.length)return;S.i=i;const s=S.scenes[i];
  $('title').textContent=s.tag+'  ('+(i+1)+'/'+S.scenes.length+')';$('memo').textContent='['+s.memo+']'+(s.auto_blank?' 자동 빈 마스크':'');
  $('rb').src=`/img?tag=${s.tag}&role=before`;$('rs').src=`/img?tag=${s.tag}&role=same`;
  const im=await loadImg(`/img?tag=${s.tag}&role=after`);S.w=im.naturalWidth;S.h=im.naturalHeight;
  for(const c of [base,mc,ov]){c.width=S.w;c.height=S.h}
  bctx.drawImage(im,0,0);mctx.clearRect(0,0,S.w,S.h);S.undo=[];
  const r=await fetch(`/mask?tag=${s.tag}`);
  if(r.ok){const mi=await loadImg(URL.createObjectURL(await r.blob()));paintFrom(mi,true)}
  render();msg('')
}
function paintFrom(img,replace){
  const t=document.createElement('canvas');t.width=S.w;t.height=S.h;const tc=t.getContext('2d');tc.drawImage(img,0,0,S.w,S.h);
  const d=tc.getImageData(0,0,S.w,S.h).data;const cur=replace?mctx.createImageData(S.w,S.h):mctx.getImageData(0,0,S.w,S.h);
  for(let k=0;k<d.length;k+=4)if(d[k]>127){cur.data[k]=255;cur.data[k+1]=32;cur.data[k+2]=32;cur.data[k+3]=255}
  mctx.putImageData(cur,0,0)
}
function render(){$('side').innerHTML='';S.scenes.forEach((s,k)=>{const d=document.createElement('div');d.textContent=s.tag+(s.memo?' '+s.memo:'');
  d.className=(s.saved?'ok ':'')+(k===S.i?'cur':'');d.onclick=()=>open(k);$('side').appendChild(d)})}
function maskPNG(){const d=mctx.getImageData(0,0,S.w,S.h);const t=document.createElement('canvas');t.width=S.w;t.height=S.h;
  const tc=t.getContext('2d'),o=tc.createImageData(S.w,S.h);
  for(let k=0;k<d.data.length;k+=4){const v=d.data[k+3]>127?255:0;o.data[k]=o.data[k+1]=o.data[k+2]=v;o.data[k+3]=255}
  tc.putImageData(o,0,0);return t.toDataURL('image/png')}
function area(){const d=mctx.getImageData(0,0,S.w,S.h).data;let n=0;for(let k=3;k<d.length;k+=4)if(d[k]>127)n++;return n/(S.w*S.h)}
async function save(blank){
  const s=S.scenes[S.i];if(blank){pushUndo();mctx.clearRect(0,0,S.w,S.h)}
  else if(!s.auto_blank&&area()===0){msg('칠한 영역이 없습니다. 변화가 안 보이면 "변화 없음으로 저장"을 누르세요.');return}
  const r=await fetch('/api/save',{method:'POST',body:JSON.stringify({tag:s.tag,png:maskPNG()})});const j=await r.json();
  if(j.ok){s.saved=true;msg('저장됨 (영역 '+(j.ratio*100).toFixed(2)+'%)');render();if(S.i<S.scenes.length-1)open(S.i+1)}else msg('오류: '+j.error)
}
mc.addEventListener('pointerdown',e=>{
  const p=pos(e);mc.setPointerCapture(e.pointerId);
  if(S.mode==='rect'){S.drag=p;return}
  pushUndo();S.drawing=true;S.last=p;stroke(p,p)});
mc.addEventListener('pointermove',e=>{
  const p=pos(e);
  if(S.mode==='rect'&&S.drag){octx.clearRect(0,0,S.w,S.h);octx.strokeStyle='#ff0';octx.lineWidth=Math.max(2,S.w/400);
    octx.strokeRect(S.drag[0],S.drag[1],p[0]-S.drag[0],p[1]-S.drag[1]);return}
  if(S.drawing){stroke(S.last,p);S.last=p}});
mc.addEventListener('pointerup',async e=>{
  const p=pos(e);
  if(S.mode==='rect'&&S.drag){const a=S.drag;S.drag=null;octx.clearRect(0,0,S.w,S.h);
    const rect=[Math.min(a[0],p[0]),Math.min(a[1],p[1]),Math.abs(p[0]-a[0]),Math.abs(p[1]-a[1])];
    if(rect[2]<4||rect[3]<4)return;msg('자동 분할 중...');
    const r=await fetch('/api/grabcut',{method:'POST',body:JSON.stringify({tag:S.scenes[S.i].tag,rect})});
    if(!r.ok){msg('자동 분할 실패');return}
    pushUndo();paintFrom(await loadImg(URL.createObjectURL(await r.blob())),false);msg('분할됨 - 브러시/지우개로 다듬으세요');return}
  S.drawing=false});
function stroke(a,b){mctx.globalCompositeOperation=S.mode==='erase'?'destination-out':'source-over';
  mctx.strokeStyle='#ff2020';mctx.lineWidth=S.size*S.w/1024;mctx.lineCap='round';mctx.beginPath();mctx.moveTo(a[0],a[1]);mctx.lineTo(b[0],b[1]);mctx.stroke();mctx.globalCompositeOperation='source-over'}
$('bBrush').onclick=()=>setMode('brush');$('bErase').onclick=()=>setMode('erase');$('bRect').onclick=()=>setMode('rect');
$('size').oninput=e=>{S.size=+e.target.value;$('sv').textContent=S.size};
$('bUndo').onclick=undo;function undo(){const u=S.undo.pop();if(u)mctx.putImageData(u,0,0)}
$('bClear').onclick=()=>{pushUndo();mctx.clearRect(0,0,S.w,S.h)};
$('bSave').onclick=()=>save(false);$('bBlank').onclick=()=>save(true);
$('bPrev').onclick=()=>open(S.i-1);$('bNext').onclick=()=>open(S.i+1);
addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;const k=e.key.toLowerCase();
  if(k==='b')setMode('brush');else if(k==='e')setMode('erase');else if(k==='r')setMode('rect');else if(k==='z')undo();
  else if(k==='s')save(false);else if(k==='[')$('size').value=S.size=Math.max(2,S.size-3),$('sv').textContent=S.size;
  else if(k===']')$('size').value=S.size=Math.min(80,S.size+3),$('sv').textContent=S.size});
(async()=>{S.scenes=await (await fetch('/api/scenes')).json();render();
  const first=S.scenes.findIndex(s=>!s.saved);open(first<0?0:first)})();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="real_pairs_extra")
    ap.add_argument("--out", default="real_masks_extra")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    _check_path(a.pairs, "--pairs"); _check_path(a.out, "--out")
    ST["pairs"], ST["out"] = Path(a.pairs), Path(a.out)
    ST["out"].mkdir(parents=True, exist_ok=True)
    ST["pre"] = None                                       # _extra: 사전 예측 없음(blind)
    ST["rows"] = load_rows(ST["pairs"])
    ST["by_tag"] = {tag_of(r): r for r in ST["rows"]}
    n = auto_blank()
    todo = [r for r in ST["rows"] if not (ST["out"] / f"{tag_of(r)}.png").exists()]
    print(f"장면 {len(ST['rows'])}개 (밝기 장면 {n}개 자동 빈 마스크 저장), 라벨링할 장면 {len(todo)}개")
    print(f"브라우저에서 http://localhost:{a.port} 를 여세요. 종료: Ctrl+C")
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
