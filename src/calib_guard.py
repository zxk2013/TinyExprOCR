# -*- coding: utf-8 -*-
"""0.11 收尾尝试：在最终分割上叠加「保守框尺度守卫」。

动机：真实截图护栏仍有尾随 '.'、'5.'、'367' 之类由近空框/极端宽高比框
引起的误判。只拦 canvas 墨迹占比极低或宽高比极端的框，不动分行与合并。
护栏：15 示例 15/15、48 变体 48/48、真实截图 certain 6 张不回退、
大样本 250 子集字符准确率与图全对不下降。
"""
import os, sys, json, time
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo
from demo import Recognizer, imread_any
from eval_board import run as eval_board_run
from preprocess import segment as BASE_SEG
from calib_merge_board import guard as base_guard

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

BR = os.path.join(DATA_DIR, 'board_real')


def wrap(seg, p):
    def s(gray):
        cells = seg(gray)
        if not p['enable']: return cells
        kept = []
        for c in cells:
            x0, y0, x1, y1 = c['box']
            ar = (x1 - x0) / max(y1 - y0, 1)
            dens = float(c['canvas'].mean())
            if ar < p['min_ar'] or ar > p['max_ar'] or dens < p['min_dens']:
                continue
            kept.append(c)
        return kept
    return s


def real_guard(rec, seg):
    demo.segment = seg
    meta = json.load(open(os.path.join(BR, 'labels.json'), encoding='utf-8'))
    ok = tot = 0
    preds = {}
    for fn, d in meta.items():
        lines = rec.recognize(imread_any(os.path.join(BR, fn)))['lines']
        preds[fn] = lines
        if d['certain']:
            tot += 1; ok += int(lines == d['truth'])
    return ok, tot, preds


def main():
    rec = Recognizer()
    grid = dict(min_dens=[0.0, 0.01, 0.02, 0.03, 0.05],
                min_ar=[0.0, 0.10, 0.18, 0.25],
                max_ar=[99.0, 4.0, 3.0])
    cands = [dict(enable=False, min_dens=0, min_ar=0, max_ar=99)]
    for k, vs in grid.items():
        for v in vs:
            p = dict(enable=True, min_dens=0.0, min_ar=0.0, max_ar=99.0); p[k] = v
            cands.append(p)
    for d in grid['min_dens']:
        for a in grid['min_ar']:
            p = dict(enable=True, min_dens=d, min_ar=a, max_ar=99.0)
            cands.append(p)
    seen, uniq = set(), []
    for p in cands:
        k = json.dumps(p, sort_keys=True)
        if k not in seen: seen.add(k); uniq.append(p)
    print('候选', len(uniq), '组', flush=True)
    t0 = time.time(); out = []
    for i, p in enumerate(uniq):
        seg = wrap(BASE_SEG, p); demo.segment = seg
        rep = eval_board_run(rec, 250, seg, tag='_tmp')
        s15, s48, n48, rok, rtot = base_guard(rec, seg)
        ok, tot, preds = real_guard(rec, seg)
        e = dict(params=p, overall=rep['overall'], samples15=s15,
                 variants48=f'{s48}/{n48}', real=f'{ok}/{tot}', preds=preds)
        out.append(e)
        clean = s15 == 15 and s48 == n48
        if i == 0 or (clean and (ok >= 4 or rep['overall']['char_acc'] > 0.82)):
            print(f"  [{i}] 字符 {rep['overall']['char_acc']:.4f} 图全对 {rep['overall']['image_full_acc']:.4f} "
                  f"行全对 {rep['overall']['line_full_acc']:.4f} 过切 {rep['overall']['over']} "
                  f"护栏 {s15}/15 {s48}/{n48} 真实 {ok}/{tot} p={p} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, 'calib_guard.json'),'w',encoding='utf-8'), ensure_ascii=False, indent=2)
    b = out[0]
    print('\n基线:', b['overall'], '真实', b['real'], '护栏', b['samples15'], b['variants48'])
    better = [x for x in out[1:] if x['samples15']==15 and x['variants48']=='48/48'
              and int(x['real'].split('/')[0]) > int(b['real'].split('/')[0])
              and x['overall']['char_acc'] >= b['overall']['char_acc'] - 0.002]
    print('真实截图有提升且不回退的候选:', len(better))
    for x in better[:8]:
        print(' ', x['params'], '真实', x['real'], '字符', x['overall']['char_acc'],
              '图全对', x['overall']['image_full_acc'])
    print('用时', round(time.time()-t0,1), 's')


if __name__ == '__main__': main()
