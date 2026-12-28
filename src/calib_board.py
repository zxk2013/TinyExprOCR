# -*- coding: utf-8 -*-
"""用大样本集 + 真实截图护栏，对分行增强参数做择优。

候选 = 基线（现 preprocess.segment） + board_fix 参数网格。
目标：最大化大样本集「图全对 + 行全对 + 字符准确率」，硬护栏为
15 示例 15/15、48 变体 48/48、真实截图 7 张不回退。
用法：python calib_board.py [--limit 300]
"""
import os, sys, json, argparse, itertools, time, collections
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo
from demo import Recognizer, imread_any
from board_fix import make_segment, DEFAULT
from eval_board import run as eval_board_run, eval_one, aggregate
from synth import usable_fonts, split_fonts, render_line, RNG
from preprocess import CLASSES

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

BR = os.path.join(DATA_DIR, 'board_real')


def guard(rec, seg):
    demo.segment = seg
    sdir = os.path.join(DATA_DIR, 'samples')
    truth = dict(l.strip().split('\t') for l in open(os.path.join(sdir,'labels.txt'),encoding='utf-8') if '\t' in l)
    s15 = sum(rec.recognize(imread_any(os.path.join(sdir,f)))['text'].replace('\n','') == t
              for f,t in truth.items())
    texts = ["12+34=46","7×8=56","9-3=6","84÷4=21","1+2×3=7","305-27=278","6÷2+5=8","9×9=81"]
    ftr,fva = split_fonts(usable_fonts()); rng = RNG(20261227)
    ok = tot = 0
    for fs in (ftr,fva):
        for t in texts:
            g = render_line(t,fs,rng,height=int(rng.integers(38,56)))
            for im in (g,255-g,cv2.GaussianBlur(g,(3,3),0)):
                ok += int(rec.recognize(im)['text'].replace('\n','') == t); tot += 1
    # 真实截图硬护栏（只算 certain）
    meta = json.load(open(os.path.join(BR,'labels.json'),encoding='utf-8'))
    real_ok = real_tot = 0
    for fn, d in meta.items():
        if not d['certain']: continue
        g = imread_any(os.path.join(BR,fn))
        lines = rec.recognize(g)['lines']
        real_tot += 1; real_ok += int(lines == d['truth'])
    return s15, ok, tot, real_ok, real_tot


def score_of(rep):
    o = rep['overall']
    # 图全对与行全对是这轮的主目标，字符准确率与框覆盖作辅助
    return (0.40*o['image_full_acc'] + 0.30*o['line_full_acc'] +
            0.20*o['char_acc'] + 0.10*o['gt_cover'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    rec = Recognizer()
    grid = dict(
        main_h=[0.30, 0.40, 0.45, 0.55],
        tall_ratio=[1.25, 1.45, 1.65, 1.85],
        gap_ratio=[0.45, 0.55, 0.75, 1.0],
        min_cc=[3, 4, 6],
        min_per_cluster=[1, 2],
        min_ar=[0.0, 0.15, 0.22],
        min_dens=[0.0, 0.02, 0.035],
    )
    cands = [None]  # 基线
    keys = list(grid)
    # 单参数扫描
    for k in keys:
        for v in grid[k]:
            if v == DEFAULT[k]: continue
            p = dict(DEFAULT); p[k] = v; cands.append(p)
    # 定向组合
    for tr in grid['tall_ratio']:
        for gr in grid['gap_ratio']:
            p = dict(DEFAULT); p['tall_ratio']=tr; p['gap_ratio']=gr
            cands.append(p)
    for ma in grid['min_ar']:
        for md in grid['min_dens']:
            p = dict(DEFAULT); p['min_ar']=ma; p['min_dens']=md
            cands.append(p)
    seen, uniq = set(), []
    for p in cands:
        k = 'base' if p is None else json.dumps(p, sort_keys=True)
        if k not in seen: seen.add(k); uniq.append(p)
    print(f'候选 {len(uniq)} 组（含基线），limit={a.limit or "全量"}', flush=True)
    t0 = time.time(); out = []
    for i, p in enumerate(uniq):
        seg = demo.segment if p is None else make_segment(p)
        demo.segment = seg
        rep = eval_board_run(rec, a.limit, seg, tag='_tmp')
        s15, s48, n48, rok, rtot = guard(rec, seg)
        e = dict(params=p, score=round(score_of(rep),4),
                 overall=rep['overall'], by_scenario=rep['by_scenario'],
                 samples15=s15, variants48=f'{s48}/{n48}', real=f'{rok}/{rtot}')
        out.append(e)
        ok = (s15==15 and s48==n48)
        if i==0 or ok:
            print(f"  [{i}] score {e['score']:.4f} 图全对 {rep['overall']['image_full_acc']:.4f} "
                  f"行全对 {rep['overall']['line_full_acc']:.4f} 字符 {rep['overall']['char_acc']:.4f} "
                  f"框覆盖 {rep['overall']['gt_cover']:.4f} 护栏 {s15}/15 {s48}/{n48} 真实 {rok}/{rtot} "
                  f"p={'base' if p is None else {k:v for k,v in p.items() if v!=DEFAULT[k]}} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, 'calib_board.json'),'w',encoding='utf-8'), ensure_ascii=False, indent=2)
    safe = [x for x in out if x['samples15']==15 and x['variants48'].split('/')[0]==x['variants48'].split('/')[1]]
    safe.sort(key=lambda x: x['score'], reverse=True)
    print('\n基线:', out[0]['overall'])
    print(f'无回退候选 {len(safe)}/{len(out)}')
    for x in safe[:10]:
        diff = 'base' if x['params'] is None else {k:v for k,v in x['params'].items() if v!=DEFAULT[k]}
        print(f"  score {x['score']:.4f} 图全对 {x['overall']['image_full_acc']:.4f} "
              f"行全对 {x['overall']['line_full_acc']:.4f} 字符 {x['overall']['char_acc']:.4f} "
              f"真实 {x['real']} 改动 {diff}")
    print('用时', round(time.time()-t0,1),'s')


if __name__ == '__main__': main()
