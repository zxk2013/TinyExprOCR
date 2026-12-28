# -*- coding: utf-8 -*-
"""CTC 行级分支端到端评测：自动分行 -> 整行 CTC 解码，与 0.10 主线同口径对比。

用法：python eval_seq.py [--model model_seq.onnx] [--gt-lines]
  --gt-lines 用 10x2 的 corners 精确行带（上界口径，只用于诊断，不用于对外指标）
"""
import os, sys, json, argparse, collections, difflib
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import CLASSES, ink_mask, to_white_bg, _runs
from seq_model import greedy_decode
from demo import imread_any
from synth import usable_fonts, split_fonts, render_line, RNG

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

D10 = os.path.join(DATA_DIR, '10x2')


def norm_line(gray):
    """裁墨迹外接框后显式补白，再等比缩到高 32。

    必须先裁外接框再补白：若直接在原图上按 pad 裁切，行带已被裁到紧贴墨迹时
    y 方向会被图像边界 clamp，上下留白消失，导致缩到 32 高后字符被水平拉长，
    与训练分布不一致。
    """
    ink = ink_mask(to_white_bg(gray))
    ys, xs = np.where(ink > 0)
    if len(xs) < 4: return None
    pad = max(3, int(0.03 * max(ink.shape)))
    roi = ink[ys.min():ys.max()+1, xs.min():xs.max()+1]
    rh, rw = roi.shape
    canvas = np.zeros((rh + 2*pad, rw + 2*pad), np.uint8)
    canvas[pad:pad+rh, pad:pad+rw] = roi
    w = max(96, min(448, int(round(canvas.shape[1] * 32 / canvas.shape[0]))))
    return (cv2.resize(canvas, (w, 32), interpolation=cv2.INTER_AREA) > 127).astype(np.float32)[None]


def line_bands(gray):
    """与 preprocess.segment 相同的 ROI + 水平投影分行，返回行带图列表。"""
    ink = ink_mask(gray)
    ys, xs = np.where(ink > 0)
    if len(xs) == 0: return []
    pad = max(4, int(0.02 * max(ink.shape)))
    ry0, ry1 = max(0, ys.min()-pad), min(ink.shape[0], ys.max()+1+pad)
    rx0, rx1 = max(0, xs.min()-pad), min(ink.shape[1], xs.max()+1+pad)
    roi = ink[ry0:ry1, rx0:rx1]
    rh = roi.shape[0]
    p = (roi > 0).sum(1)
    lines = _runs(p > max(1, 0.08 * p.max()), min_len=max(4, int(0.03*rh)),
                  max_gap=max(2, int(0.01*rh)))
    out = []
    for a, b in lines:
        band = roi[a:b]
        yy, xx = np.where(band > 0)
        if len(xx) < 4: continue
        # 白底黑字还原成灰度图供 norm_line
        g = 255 - band[max(0, yy.min()-4):min(band.shape[0], yy.max()+5),
                       max(0, xx.min()-4):min(band.shape[1], xx.max()+5)]
        out.append(g)
    return out


def gt_bands(src):
    """10x2 corners 精确行带（诊断用上界）。"""
    idx = os.path.join(D10, 'index.jsonl')
    rows = [json.loads(l) for l in open(idx, encoding='utf-8') if l.strip()]
    by = collections.defaultdict(list)
    for r in rows: by[r['source']].append(r)
    g = imread_any(os.path.join(D10, src))
    out = []
    for li in range(2):
        grp = by[src][li*10:(li+1)*10]
        cs = [r['corners'] for r in grp]
        x0 = min(min(p[0] for p in c) for c in cs) - 6
        x1 = max(max(p[0] for p in c) for c in cs) + 6
        y0 = min(min(p[1] for p in c) for c in cs) - 6
        y1 = max(max(p[1] for p in c) for c in cs) + 6
        out.append(g[max(0,y0):min(g.shape[0],y1), max(0,x0):min(g.shape[1],x1)])
    return out


class SeqRecognizer:
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    def decode(self, bands):
        out = []
        for g in bands:
            x = norm_line(g)
            if x is None: out.append(''); continue
            lg = self.s.run(None, {'input': x[None]})[0][0]
            idxs = greedy_decode(lg)
            out.append(''.join(CLASSES[i] for i in idxs if 0 <= i < len(CLASSES)))
        return out


def score(lines_pred, lines_true, tag=''):
    full = int(lines_pred == lines_true)
    p, t = ''.join(lines_pred), ''.join(lines_true)
    c = sum(b.size for b in difflib.SequenceMatcher(None, t, p, autojunk=False).get_matching_blocks())
    return dict(full=full, char=c, tot=len(t), n_lines=len(lines_true))


def eval_main(rec, use_gt=False):
    idx = os.path.join(D10, 'index.jsonl')
    rows = [json.loads(l) for l in open(idx, encoding='utf-8') if l.strip()]
    srcs = sorted(set(r['source'] for r in rows))
    agg = collections.Counter(); per = []
    for src in srcs:
        truth = src[:-4].split(',')
        bands = gt_bands(src) if use_gt else line_bands(imread_any(os.path.join(D10, src)))
        pred = rec.decode(bands)
        s = score(pred, truth)
        for k in ('full','char','tot'): agg[k] += s[k]
        per.append(dict(src=src, pred='|'.join(pred), truth='|'.join(truth), full=s['full']))
    return dict(line_full=f"{agg['full']}/{len(srcs)}", line_full_acc=round(agg['full']/len(srcs),4),
                char_acc=round(agg['char']/agg['tot'],4), per=per)


def eval_guard(rec):
    sdir = os.path.join(DATA_DIR, 'samples')
    truth = dict(l.strip().split('\t') for l in open(os.path.join(sdir,'labels.txt'),encoding='utf-8') if '\t' in l)
    ok15 = 0; conf = []
    for f,t in truth.items():
        bands = line_bands(imread_any(os.path.join(sdir,f)))
        ok15 += int(''.join(rec.decode(bands)).replace('\n','') == t)
    texts = ["12+34=46","7×8=56","9-3=6","84÷4=21","1+2×3=7","305-27=278","6÷2+5=8","9×9=81"]
    ftr,fva = split_fonts(usable_fonts()); rng = RNG(20261227)
    ok48=0; tot48=0; buckets=collections.defaultdict(lambda:[0,0])
    for fs in (ftr,fva):
        for t in texts:
            g = render_line(t,fs,rng,height=int(rng.integers(38,56)))
            for im in (g,255-g,cv2.GaussianBlur(g,(3,3),0)):
                pred=''.join(rec.decode(line_bands(im)))
                good=int(pred==t); ok48+=good; tot48+=1
                k='3-6' if len(t)<=6 else ('7-10' if len(t)<=10 else '11+')
                buckets[k][0]+=good; buckets[k][1]+=1
    return dict(samples15=f'{ok15}/15',variants48=f'{ok48}/{tot48}',
                length_buckets={k:f'{v[0]}/{v[1]}' for k,v in sorted(buckets.items())})


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',default=os.path.join(MODELS, 'model_seq.onnx'))
    ap.add_argument('--gt-lines',action='store_true'); ap.add_argument('--tag',default='seq')
    a=ap.parse_args()
    rec=SeqRecognizer(a.model)
    res=dict(model=os.path.basename(a.model),
             main_32=eval_main(rec,use_gt=a.gt_lines), guard=eval_guard(rec))
    print(json.dumps({k:v for k,v in res.items() if k!='main_32'},ensure_ascii=False,indent=2))
    print('main_32:',{k:v for k,v in res['main_32'].items() if k!='per'})
    print('逐图全对:',[p['src'] for p in res['main_32']['per'] if p['full']][:40])
    out=os.path.join(OUT_DIR, f'eval_{a.tag}.json')
    json.dump(res,open(out,'w',encoding='utf-8'),ensure_ascii=False,indent=2)
    print('saved',out)

if __name__=='__main__': main()
