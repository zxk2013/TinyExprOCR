# -*- coding: utf-8 -*-
"""TinyExpr 部署识别 Demo 的 Web 图形界面（深色模式，零参数启动）。

用法：双击本文件（或 python guidemo.py），无需任何命令行参数。
      自动启动本地服务并打开浏览器；关闭命令行窗口或点页面上的「退出服务」即可结束。

打开后默认是「手写画板」：鼠标/触屏书写，停笔约 260ms 自动识别；顶部可切回「上传图片」形式。
说明：请把本文件放在与新版 demo.py / paths.py 同一目录；权重与配置由 paths.MODELS 管理。
依赖沿用 demo.py 原有的 numpy / opencv-python / onnxruntime，Web 部分只用 Python 标准库。
"""
import base64
import json
import os
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MAX_BODY = 64 * 1024 * 1024  # 一次请求最大 64MB，防止误传超大文件


class Backend:
    """懒加载 demo.py 的识别能力；模型缺失时也能正常提供页面与明确报错。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.demo = None
        self.rec = None
        self.error = None

    def _init(self):
        with self.lock:
            if self.rec is not None or self.error is not None:
                return
            try:
                import demo
                self.demo = demo
                self.rec = demo.Recognizer()
            except Exception as e:  # 模型/依赖缺失时保留可读原因，交给页面展示
                self.error = "%s: %s" % (type(e).__name__, e)

    def info(self):
        self._init()
        data = {"ready": self.rec is not None, "error": self.error}
        if self.rec is not None:
            data["model"] = os.path.basename(self.rec.onnx_path)
            data["classes"] = "".join(self.rec.classes)
            try:
                with open(os.path.join(getattr(self.demo, "MODELS", HERE), "model_config.json"), encoding="utf-8") as f:
                    ver = json.load(f).get("version", "")
            except Exception:
                ver = ""
            data["version"] = ("v" + ver) if ver else "未标注"
        return data

    def recognize(self, images, calc=False, debug=False, verbose=False):
        self._init()
        if self.rec is None:
            raise RuntimeError(self.error or "识别后端未就绪")
        import cv2
        import numpy as np

        results = []
        for item in images:
            name = str(item.get("name") or "图片")
            payload = str(item.get("data") or "")
            if "," in payload and payload[:5] == "data:":
                payload = payload.split(",", 1)[1]
            try:
                raw = base64.b64decode(payload, validate=True)
            except Exception:
                raise ValueError("图片数据不是合法的 base64：%s" % name)
            if not raw:
                raise ValueError("图片内容为空：%s" % name)
            gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise IOError("无法解码图片：%s" % name)

            out = self.rec.recognize(gray)
            chars = [{"char": c["char"], "conf": round(float(c["conf"]), 4),
                      "box": [int(v) for v in c["box"]]} for c in out["chars"]]

            calcs = []
            if calc:
                for ln in out["lines"]:
                    v, chk = self.demo.eval_expr(ln)
                    if v is not None:
                        calcs.append({"expr": ln.split("=")[0],
                                      "value": v if isinstance(v, (int, float)) else str(v),
                                      "check": chk})

            debug_png = None
            if debug:
                fd, path = tempfile.mkstemp(suffix=".png")
                os.close(fd)
                try:
                    self.demo.debug_draw(gray, out["chars"], path)
                    with open(path, "rb") as f:
                        debug_png = base64.b64encode(f.read()).decode("ascii")
                finally:
                    try:
                        os.remove(path)
                    except OSError:
                        pass

            results.append({"name": name,
                            "width": int(gray.shape[1]),
                            "height": int(gray.shape[0]),
                            "text": out["text"],
                            "lines": out["lines"],
                            "chars": chars if verbose else [],
                            "char_count": len(chars),
                            "calcs": calcs,
                            "debug": debug_png})
        return {"results": results}


HTML = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>手写算式识别 · Web 控制台</title>
<link rel="icon" type="image/svg+xml" href="/TinyExpr.svg">
<style>
:root{
  --bg:#0b0f14; --panel:#131a23; --panel2:#0f151d; --line:#243040;
  --fg:#e6edf3; --muted:#8b98a9; --accent:#4ade80; --accent2:#38bdf8;
  --danger:#f87171; --warn:#fbbf24; --shadow:0 8px 28px rgba(0,0,0,.35);
  --mono:ui-monospace,SFMono-Regular,Consolas,"Cascadia Code","Microsoft YaHei Mono",monospace;
}
body[data-theme="light"]{
  --bg:#f2f5f9; --panel:#ffffff; --panel2:#f7f9fc; --line:#dbe3ec;
  --fg:#16202c; --muted:#607089; --accent:#0f9d58; --accent2:#0284c7;
  --danger:#dc2626; --warn:#b45309; --shadow:0 8px 24px rgba(20,40,70,.10);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;min-height:100%}
body{background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
     background-image:radial-gradient(900px 500px at 12% -12%,rgba(56,189,248,.10),transparent 70%),radial-gradient(800px 500px at 95% 0%,rgba(74,222,128,.08),transparent 70%);}
.wrap{max-width:1240px;margin:0 auto;padding:28px 22px 60px}
header{display:flex;align-items:flex-start;gap:16px;flex-wrap:wrap;margin-bottom:22px}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;
      background:#fff;box-shadow:var(--shadow);overflow:hidden}
.logo img{width:38px;height:38px;display:block}
h1{font-size:21px;margin:0;letter-spacing:.3px}
.sub{color:var(--muted);font-size:12.5px;margin-top:2px}
.spacer{flex:1}
.badges{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.badge{background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:6px 12px;font-size:12px;color:var(--muted)}
.badge b{color:var(--fg);font-weight:600}
.badge.ok{border-color:rgba(74,222,128,.45);color:var(--accent)}
.badge.bad{border-color:rgba(248,113,113,.5);color:var(--danger)}
.iconbtn{background:var(--panel);border:1px solid var(--line);color:var(--muted);border-radius:10px;
         padding:8px 12px;cursor:pointer;font-size:12.5px;transition:.15s}
.iconbtn:hover{color:var(--fg);border-color:var(--accent2)}
.grid{display:grid;grid-template-columns:minmax(320px,420px) minmax(0,1fr);gap:20px;align-items:start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);overflow:hidden}
.card h2{font-size:13px;letter-spacing:1px;text-transform:uppercase;color:var(--muted);margin:0;padding:16px 18px 0;font-weight:600}
.body{padding:16px 18px 20px}
.drop{border:1.5px dashed var(--line);border-radius:12px;background:var(--panel2);padding:26px 16px;text-align:center;
      cursor:pointer;transition:.18s}
.drop:hover,.drop.over{border-color:var(--accent);background:rgba(74,222,128,.05)}
.drop .big{font-size:34px;line-height:1;margin-bottom:8px;color:var(--accent2)}
.drop .t{font-weight:600;margin-bottom:4px}
.drop .h{font-size:12px;color:var(--muted)}
.row{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
.btn{border:0;border-radius:10px;padding:10px 16px;font-size:14px;font-weight:600;cursor:pointer;transition:.15s}
.btn.primary{background:linear-gradient(135deg,var(--accent),var(--accent2));color:#04120a;flex:1;min-width:130px}
.btn.primary:disabled{opacity:.5;cursor:not-allowed}
.btn.ghost{background:var(--panel2);border:1px solid var(--line);color:var(--fg)}
.btn.ghost:hover{border-color:var(--accent2)}
.opts{display:grid;gap:9px;margin-top:18px;padding-top:16px;border-top:1px solid var(--line)}
label.opt{display:flex;align-items:center;gap:10px;font-size:13.5px;cursor:pointer;user-select:none}
label.opt input{appearance:none;width:18px;height:18px;border:1.5px solid var(--line);border-radius:5px;background:var(--panel2);cursor:pointer;position:relative;flex:none}
label.opt input:checked{background:var(--accent);border-color:var(--accent)}
label.opt input:checked::after{content:"";position:absolute;left:5px;top:1px;width:5px;height:10px;border:solid #04120a;border-width:0 2px 2px 0;transform:rotate(42deg)}
label.opt small{color:var(--muted);font-size:11.5px}
.preview{margin-top:16px;border-top:1px solid var(--line);padding-top:16px}
.preview img{max-width:100%;max-height:220px;border-radius:10px;border:1px solid var(--line);display:block;margin:0 auto;background:var(--panel2)}
.filelist{margin-top:10px;font-size:12px;color:var(--muted);word-break:break-all}
.hidden{display:none}
.empty{color:var(--muted);text-align:center;padding:56px 18px;font-size:14px}
.empty .big{font-size:40px;display:block;margin-bottom:10px;opacity:.6}
.notice{margin-bottom:16px;padding:11px 14px;border-radius:10px;font-size:13px;display:none}
.notice.err{display:block;background:rgba(248,113,113,.10);border:1px solid rgba(248,113,113,.4);color:var(--danger)}
.notice.info{display:block;background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.35);color:var(--accent2)}
.res{border:1px solid var(--line);border-radius:14px;background:var(--panel2);margin-bottom:14px;overflow:hidden}
.res .top{display:flex;align-items:center;gap:10px;padding:11px 14px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.res .name{font-weight:600;font-size:13.5px;word-break:break-all}
.res .dim{font-size:11.5px;color:var(--muted);font-family:var(--mono)}
.res .pad{padding:14px}
pre.text{margin:0;font:600 22px/1.7 var(--mono);white-space:pre-wrap;word-break:break-all;color:var(--accent);letter-spacing:2px}
pre.text.none{color:var(--muted);font-size:15px;font-weight:400;letter-spacing:0}
.calc{margin-top:12px;display:grid;gap:6px}
.calc div{font:13px var(--mono);background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 11px}
.calc .yes{color:var(--accent)} .calc .no{color:var(--danger)}
details{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
summary{cursor:pointer;font-size:12.5px;color:var(--muted);user-select:none}
.chars{display:flex;flex-wrap:wrap;gap:7px;margin-top:10px}
.ch{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 9px;font:13px var(--mono);min-width:54px;text-align:center}
.ch .bar{height:3px;border-radius:2px;background:var(--accent2);margin-top:5px;opacity:.85}
.ch .cf{font-size:10px;color:var(--muted)}
.dbg{margin-top:12px}
.dbg img{max-width:100%;border-radius:10px;border:1px solid var(--line);display:block}
a.dl{font-size:12px;color:var(--accent2);text-decoration:none;display:inline-block;margin-top:8px}
a.dl:hover{text-decoration:underline}
.spin{width:15px;height:15px;border:2px solid var(--line);border-top-color:var(--accent);border-radius:50%;display:inline-block;animation:r .7s linear infinite;vertical-align:-2px}
@keyframes r{to{transform:rotate(360deg)}}
footer{margin-top:26px;color:var(--muted);font-size:12px;text-align:center;line-height:1.9}
kbd{background:var(--panel2);border:1px solid var(--line);border-radius:5px;padding:1px 6px;font:11px var(--mono)}
.tabs{display:flex;gap:6px;padding:0 18px;margin-top:12px;border-bottom:1px solid var(--line)}
.tab{background:none;border:0;border-bottom:2px solid transparent;color:var(--muted);padding:9px 14px 11px;
     font-size:13.5px;font-weight:600;cursor:pointer;transition:.15s;margin-bottom:-1px}
.tab:hover{color:var(--fg)}
.tab.active{color:var(--accent);border-bottom-color:var(--accent)}
.mode{padding-top:16px}
.canvasbox{position:relative;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#000;line-height:0}
canvas#pad{display:block;width:100%;height:auto;touch-action:none;cursor:crosshair}
.hint{font-size:11.5px;color:var(--muted);margin-top:9px;line-height:1.7}
.tools{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:12px}
.tools .btn{padding:8px 11px;font-size:12.5px;flex:none;min-width:0}
.tools label{font-size:12px;color:var(--muted);display:flex;align-items:center;gap:7px}
input[type=range]{width:92px;accent-color:var(--accent);cursor:pointer}
.live{margin-top:14px;border:1px solid rgba(74,222,128,.28);background:linear-gradient(135deg,rgba(74,222,128,.07),rgba(56,189,248,.04));
      border-radius:12px;padding:12px 14px}
.live .lab{display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--muted);letter-spacing:.5px}
.live .state{color:var(--accent);font-family:var(--mono)}
.liveval{font:700 30px/1.5 var(--mono);color:var(--accent);letter-spacing:3px;white-space:pre-wrap;word-break:break-all;min-height:44px;margin-top:4px}
.liveval.none{font-size:14px;font-weight:400;font-family:inherit;color:var(--muted);letter-spacing:0}
.livecalc{font:12.5px var(--mono);color:var(--accent2);margin-top:2px}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body data-theme="dark">
<div class="wrap">
  <header>
    <div class="brand">
      <div class="logo"><img src="/TinyExpr.svg" alt="TinyExpr"></div>
      <div><h1>手写算式识别 · Web 控制台</h1><div class="sub">本地 CPU 推理 · 分割 → 逐字符分类 → 拼接</div></div>
    </div>
    <div class="spacer"></div>
    <div class="badges" id="badges"><span class="badge">正在读取模型…</span></div>
    <button class="iconbtn" id="theme" title="切换深色 / 浅色">◐ 主题</button>
    <button class="iconbtn" id="quit" title="停止本地服务">⏻ 退出服务</button>
  </header>

  <div id="notice" class="notice"></div>

  <div class="grid">
    <div class="card">
      <h2>输入</h2>
      <div class="tabs">
        <button class="tab active" id="tabDraw">✎ 手写画板 · 即时识别</button>
        <button class="tab" id="tabUpload">⬆ 上传图片</button>
      </div>
      <div class="body">

        <div id="drawMode" class="mode">
          <div class="canvasbox"><canvas id="pad" width="1000" height="320"></canvas></div>
          <div class="hint">直接用鼠标 / 触屏 / 手写笔在黑底上书写，停笔即出结果。画板固定黑底白字以匹配模型输入；若识别不准，点「反色」切换白底黑字。</div>
          <div class="tools">
            <button class="btn ghost" id="undo">↶ 撤销一笔</button>
            <button class="btn ghost" id="clearCanvas">清空画布</button>
            <button class="btn ghost" id="invert">◑ 反色</button>
            <button class="btn primary" id="goLive">立即识别</button>
            <label>笔宽 <input type="range" id="pen" min="6" max="44" value="20"><span id="penVal">20</span></label>
          </div>
          <div class="live">
            <div class="lab"><span>即时识别结果</span><span class="state" id="liveState">等待书写</span></div>
            <div class="liveval none" id="liveVal">在画板上写点什么…</div>
            <div class="livecalc" id="liveCalc"></div>
          </div>
        </div>

        <div id="uploadMode" class="mode hidden">
          <div class="drop" id="drop">
            <div class="big">⬆</div>
            <div class="t">点击选择图片，或拖拽 / 粘贴到此处</div>
            <div class="h">支持 PNG / JPG / BMP / WEBP，可多选；中文路径与多行算式均可</div>
          </div>
          <input type="file" id="file" class="hidden" accept="image/*" multiple>
          <input type="file" id="folder" class="hidden" webkitdirectory multiple>
          <div class="row">
            <button class="btn primary" id="go">开始识别</button>
            <button class="btn ghost" id="pickFolder">选择文件夹</button>
            <button class="btn ghost" id="clear">清空</button>
          </div>
          <div class="preview hidden" id="preview">
            <img id="thumb" alt="预览">
            <div class="filelist" id="filelist"></div>
          </div>
        </div>

        <div class="opts">
          <label class="opt"><input type="checkbox" id="auto" checked><span>停笔自动识别 <small>约 260ms 无新笔画即触发；关掉后用「立即识别」手动触发</small></span></label>
          <label class="opt"><input type="checkbox" id="calc" checked><span>计算算式结果 <small>对应 --calc，×÷ 自动转 */ 并校验等号右侧</small></span></label>
          <label class="opt"><input type="checkbox" id="debug" checked><span>显示分割框可视化 <small>对应 --debug</small></span></label>
          <label class="opt"><input type="checkbox" id="verbose"><span>显示逐字符置信度 <small>对应 --verbose</small></span></label>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>识别结果 · 分割与明细</h2>
      <div class="body" id="out">
        <div class="empty"><span class="big">⌗</span>在画板上书写，或切到「上传图片」<br>结果会显示在这里</div>
      </div>
    </div>
  </div>

  <footer>
    快捷键：<kbd>Ctrl/⌘ + Z</kbd> 撤销一笔 · <kbd>Ctrl/⌘ + V</kbd> 粘贴图片（自动切到上传） · <kbd>Enter</kbd> 重新识别　|　零参数启动 · 仅监听 127.0.0.1 · 不上传任何数据到外网<br>
    关闭命令行窗口，或点击右上角「退出服务」即可停止。
  </footer>
</div>

<script>
const $ = id => document.getElementById(id);
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let files = [];
let mode = 'draw';               // 'draw' | 'upload'
let strokes = [];                // [{w, pts:[[x,y]...]}]
let drawing = false;
let inkWhite = true;             // 黑底白字 / 白底黑字
let penW = 20;
let liveTimer = null, liveSeq = 0;

function notice(msg, kind){
  const n = $('notice');
  n.textContent = msg || '';
  n.className = msg ? 'notice ' + (kind || 'info') : 'notice';
}

async function api(path, body){
  const opt = body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {};
  const r = await fetch(path, opt);
  if(!r.ok) throw new Error('HTTP ' + r.status);
  return await r.json();
}

async function loadInfo(){
  try{
    const d = await api('/api/info');
    if(d.ready){
      $('badges').innerHTML = '<span class="badge ok">● 模型就绪</span>' +
        '<span class="badge">权重 <b>' + esc(d.model) + '</b></span>' +
        '<span class="badge">版本 <b>' + esc(d.version) + '</b></span>' +
        '<span class="badge">类别 <b>' + esc(d.classes) + '</b></span>' +
        '<span class="badge">CPU 推理</span>';
    }else{
      $('badges').innerHTML = '<span class="badge bad">● 模型未就绪</span>';
      notice('识别后端加载失败：' + (d.error || '未知原因') + '。请确认权重已放到 paths.MODELS 目录。', 'err');
    }
  }catch(e){
    $('badges').innerHTML = '<span class="badge bad">● 服务异常</span>';
    notice('无法读取模型信息：' + e.message, 'err');
  }
}

function readFile(f){
  return new Promise((resolve, reject) => {
    const rd = new FileReader();
    rd.onload = () => resolve({name:f.name || '图片', data:rd.result});
    rd.onerror = () => reject(new Error('读取失败：' + f.name));
    rd.readAsDataURL(f);
  });
}

async function setFiles(list){
  if(mode !== 'upload') setMode('upload');   // 拖拽 / 粘贴图片时自动换回上传形式
  const picked = Array.from(list).filter(f => /\.(png|jpe?g|bmp|webp)$/i.test(f.name) || f.type.startsWith('image/'));
  if(!picked.length){ notice('没有找到可用图片。', 'err'); return; }
  const total = picked.reduce((s,f) => s + f.size, 0);
  if(total > 55 * 1024 * 1024){ notice('图片总大小超过 55MB，请分批识别。', 'err'); return; }
  try{
    files = await Promise.all(picked.map(readFile));
    $('preview').classList.remove('hidden');
    $('thumb').src = files[0].data;
    $('filelist').textContent = '已选 ' + files.length + ' 张：' + files.map(f => f.name).join('、');
    await run();
  }catch(e){ notice(e.message, 'err'); }
}

async function run(){
  if(!files.length){ notice('请先选择图片。', 'err'); return; }
  const btn = $('go');
  btn.disabled = true; btn.innerHTML = '<span class="spin"></span> 识别中…';
  $('out').innerHTML = '<div class="empty"><span class="big">◌</span>正在分割与推理，请稍候…</div>';
  notice('');
  try{
    const d = await api('/api/recognize', {
      images: files,
      calc: $('calc').checked, debug: $('debug').checked, verbose: $('verbose').checked
    });
    render(d.results || []);
  }catch(e){
    $('out').innerHTML = '<div class="empty">识别失败</div>';
    notice('识别失败：' + e.message, 'err');
  }finally{
    btn.disabled = false; btn.textContent = '开始识别';
  }
}

function render(results){
  if(!results.length){ $('out').innerHTML = '<div class="empty">没有结果</div>'; return; }
  $('out').innerHTML = results.map((r, i) => {
    const text = r.text
      ? '<pre class="text">' + esc(r.text) + '</pre>'
      : '<pre class="text none">(未检测到字符)</pre>';
    const calcs = r.calcs.length ? '<div class="calc">' + r.calcs.map(c => {
      const tail = c.check === null ? '' : (c.check ? ' <span class="yes">✓ 等号右侧正确</span>' : ' <span class="no">✗ 等号右侧不符</span>');
      return '<div>' + esc(c.expr) + ' = ' + esc(c.value) + tail + '</div>';
    }).join('') + '</div>' : '';
    const chars = r.chars.length ? '<details><summary>字符明细（' + r.char_count + ' 个）</summary><div class="chars">' +
      r.chars.map(c => '<div class="ch">' + esc(c.char) + '<div class="cf">' + c.conf.toFixed(2) +
        '</div><div class="bar" style="width:' + Math.max(6, c.conf * 100).toFixed(0) + '%"></div></div>').join('') +
      '</div></details>' : '';
    const dbg = r.debug ? '<div class="dbg"><img alt="分割可视化" src="data:image/png;base64,' + r.debug +
      '"><a class="dl" download="' + esc(r.name) + '_debug.png" href="data:image/png;base64,' + r.debug + '">↓ 下载分割图</a></div>' : '';
    return '<div class="res"><div class="top"><span class="name">' + esc(r.name) +
      '</span><span class="dim">' + r.width + '×' + r.height + ' · ' + r.char_count + ' 字符</span></div>' +
      '<div class="pad">' + text + calcs + chars + dbg + '</div></div>';
  }).join('');
}

/* ---------- 手写画板：笔迹重绘 + 停笔即时识别 ---------- */
const cv = $('pad'), ctx = cv.getContext('2d');
const bgColor = () => inkWhite ? '#000000' : '#ffffff';
const inkColor = () => inkWhite ? '#ffffff' : '#000000';

function redraw(){
  ctx.fillStyle = bgColor(); ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = inkColor();
  for(const s of strokes){
    if(!s.pts.length) continue;
    ctx.lineWidth = s.w;
    ctx.beginPath();
    if(s.pts.length === 1){
      ctx.arc(s.pts[0][0], s.pts[0][1], s.w / 2, 0, Math.PI * 2);
      ctx.fillStyle = inkColor(); ctx.fill();
    }else{
      ctx.moveTo(s.pts[0][0], s.pts[0][1]);
      for(let i = 1; i < s.pts.length; i++) ctx.lineTo(s.pts[i][0], s.pts[i][1]);
      ctx.stroke();
    }
  }
}

function padPoint(e){
  const r = cv.getBoundingClientRect();
  return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height];
}

function drawSeg(a, b, w){
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.lineWidth = w; ctx.strokeStyle = inkColor();
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
}

cv.addEventListener('pointerdown', e => {
  e.preventDefault();
  try{ cv.setPointerCapture(e.pointerId); }catch(err){}
  drawing = true;
  const p = padPoint(e);
  strokes.push({w:penW, pts:[p]});
  ctx.fillStyle = inkColor(); ctx.beginPath(); ctx.arc(p[0], p[1], penW / 2, 0, Math.PI * 2); ctx.fill();
  $('liveState').textContent = '书写中…';
});
cv.addEventListener('pointermove', e => {
  if(!drawing) return;
  e.preventDefault();
  const s = strokes[strokes.length - 1], p = padPoint(e), q = s.pts[s.pts.length - 1];
  s.pts.push(p);
  drawSeg(q, p, s.w);
});
function endStroke(e){
  if(!drawing) return;
  drawing = false;
  try{ cv.releasePointerCapture(e.pointerId); }catch(err){}
  scheduleLive();
}
cv.addEventListener('pointerup', endStroke);
cv.addEventListener('pointercancel', endStroke);

function scheduleLive(){
  clearTimeout(liveTimer);
  if(mode !== 'draw') return;
  if(!$('auto').checked){ $('liveState').textContent = '自动识别已关 · 点「立即识别」'; return; }
  liveTimer = setTimeout(liveRecognize, 260);   // 停笔 260ms 即识别
}

function clearLive(msg){
  $('liveVal').className = 'liveval none';
  $('liveVal').textContent = msg || '在画板上写点什么…';
  $('liveCalc').textContent = '';
  $('liveState').textContent = '等待书写';
}

function showLive(r, ms){
  $('liveVal').className = r.text ? 'liveval' : 'liveval none';
  $('liveVal').textContent = r.text || '(未检测到字符)';
  $('liveCalc').textContent = (r.calcs || []).map(c =>
    c.expr + ' = ' + c.value + (c.check === null || c.check === undefined ? '' : (c.check ? '  ✓ 正确' : '  ✗ 不符'))
  ).join('    |    ');
  $('liveState').textContent = '⚡ ' + ms + ' ms · ' + r.char_count + ' 字符';
}

async function liveRecognize(){
  if(mode !== 'draw') return;
  if(!strokes.length){ clearLive(); return; }
  const seq = ++liveSeq, t0 = Date.now();
  const data = cv.toDataURL('image/png');
  $('liveState').textContent = '识别中…';
  try{
    const d = await api('/api/recognize', {
      images: [{name:'手写画板', data:data}],
      calc: $('calc').checked, debug: $('debug').checked, verbose: $('verbose').checked
    });
    if(seq !== liveSeq || mode !== 'draw') return;   // 只认最后一次结果，防乱序回写
    if(d.error) throw new Error(d.error);
    const rs = d.results || [];
    if(rs.length) showLive(rs[0], Date.now() - t0);
    render(rs);
    notice('');
  }catch(e){
    if(seq === liveSeq){ $('liveState').textContent = '识别失败'; notice('即时识别失败：' + e.message, 'err'); }
  }
}

function emptyHtml(){
  return '<div class="empty"><span class="big">⌗</span>在画板上书写，或切到「上传图片」<br>结果会显示在这里</div>';
}

function setMode(m){
  mode = m;
  $('tabDraw').classList.toggle('active', m === 'draw');
  $('tabUpload').classList.toggle('active', m === 'upload');
  $('drawMode').classList.toggle('hidden', m !== 'draw');
  $('uploadMode').classList.toggle('hidden', m !== 'upload');
  notice('');
  if(m === 'draw'){
    liveSeq++;                                  // 作废切模式前尚未返回的请求
    if(strokes.length) scheduleLive(); else clearLive();
  }else{
    clearTimeout(liveTimer); liveSeq++;
    if(!files.length) $('out').innerHTML = emptyHtml();
  }
}

$('tabDraw').onclick = () => setMode('draw');
$('tabUpload').onclick = () => setMode('upload');
$('pen').oninput = e => { penW = +e.target.value; $('penVal').textContent = penW; };
$('invert').onclick = () => { inkWhite = !inkWhite; redraw(); scheduleLive(); };
$('undo').onclick = () => {
  strokes.pop(); redraw();
  if(strokes.length) scheduleLive();
  else { liveSeq++; clearTimeout(liveTimer); clearLive(); $('out').innerHTML = emptyHtml(); }
};
$('clearCanvas').onclick = () => {
  strokes = []; redraw(); liveSeq++; clearTimeout(liveTimer); clearLive();
  $('out').innerHTML = emptyHtml();
};
$('goLive').onclick = () => { clearTimeout(liveTimer); liveRecognize(); };
$('auto').onchange = () => {
  if(mode !== 'draw') return;
  if($('auto').checked && strokes.length) scheduleLive();
  else if(!$('auto').checked){ clearTimeout(liveTimer); $('liveState').textContent = '自动识别已关 · 点「立即识别」'; }
};
const reopts = () => { if(mode === 'draw') scheduleLive(); else if(files.length) run(); };
$('calc').onchange = reopts; $('debug').onchange = reopts; $('verbose').onchange = reopts;
redraw();

$('drop').onclick = () => $('file').click();
$('file').onchange = e => setFiles(e.target.files);
$('pickFolder').onclick = () => $('folder').click();
$('folder').onchange = e => setFiles(e.target.files);
$('go').onclick = run;
$('clear').onclick = () => {
  files = []; $('preview').classList.add('hidden'); $('file').value = ''; $('folder').value = '';
  $('out').innerHTML = emptyHtml();
  notice('');
};
const dz = $('drop');
['dragenter','dragover'].forEach(t => dz.addEventListener(t, e => {e.preventDefault(); dz.classList.add('over');}));
['dragleave','drop'].forEach(t => dz.addEventListener(t, e => {e.preventDefault(); dz.classList.remove('over');}));
dz.addEventListener('drop', e => setFiles(e.dataTransfer.files));
document.addEventListener('paste', e => { if(e.clipboardData && e.clipboardData.files.length) setFiles(e.clipboardData.files); });
document.addEventListener('keydown', e => {
  const k = e.key.toLowerCase();
  if((e.ctrlKey || e.metaKey) && k === 'z' && mode === 'draw'){
    e.preventDefault(); $('undo').click(); return;
  }
  if(e.key === 'Enter' && e.target.tagName !== 'INPUT'){
    if(mode === 'draw'){ clearTimeout(liveTimer); liveRecognize(); } else run();
  }
});
$('theme').onclick = () => {
  const b = document.body, next = b.dataset.theme === 'dark' ? 'light' : 'dark';
  b.dataset.theme = next;
  try{ localStorage.setItem('ocr_theme', next); }catch(err){}
};
try{ if(localStorage.getItem('ocr_theme') === 'light') document.body.dataset.theme = 'light'; }catch(err){}
$('quit').onclick = async () => {
  if(!confirm('确定停止本地服务？')) return;
  try{ await api('/api/shutdown'); }catch(err){}
  notice('服务已停止，可以关闭此窗口。', 'info');
  $('quit').disabled = true;
};
loadInfo();
</script>
</body>
</html>
'''


class Handler(BaseHTTPRequestHandler):
    server_version = "OCRWeb/1.0"

    def _reply(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._reply(200, HTML, "text/html; charset=utf-8")
        elif path == "/api/info":
            try:
                self._reply(200, self.server.app.info())
            except Exception as e:
                self._reply(200, {"ready": False, "error": str(e)})
        elif path == "/api/shutdown":
            self._reply(200, {"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
        elif path == "/TinyExpr.svg":
            try:
                with open(os.path.join(getattr(self.server.app.demo, "ASSETS", HERE), "TinyExpr.svg"), "rb") as f:
                    self._reply(200, f.read(), "image/svg+xml; charset=utf-8")
            except OSError:
                self._reply(404, {"error": "icon not found"})
        elif path == "/favicon.ico":
            self._reply(204, b"", "image/x-icon")
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/recognize":
            self._reply(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                raise ValueError("请求体大小不合法")
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            images = req.get("images") or []
            if not isinstance(images, list) or not images:
                raise ValueError("没有收到图片")
            data = self.server.app.recognize(
                images,
                calc=bool(req.get("calc")),
                debug=bool(req.get("debug")),
                verbose=bool(req.get("verbose")),
            )
            self._reply(200, data)
        except Exception as e:
            self._reply(200, {"results": [], "error": "%s: %s" % (type(e).__name__, e)})

    def log_message(self, fmt, *args):
        pass  # 控制台保持干净，只显示启动信息


def main():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.app = Backend()
    port = httpd.server_address[1]
    url = "http://127.0.0.1:%d/" % port
    print("=" * 56)
    print("  手写算式识别 · Web 控制台（深色模式）")
    print("  服务地址: " + url)
    print("  默认模式: 手写画板（停笔即时识别），页面顶部可切换上传图片")
    print("  模型目录: " + HERE)
    print("  已在默认浏览器打开；按 Ctrl+C 或关闭本窗口退出。")
    print("=" * 56, flush=True)
    threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\n正在关闭服务…")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
