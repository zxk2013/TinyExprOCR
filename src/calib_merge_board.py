# -*- coding: utf-8 -*-
"""针对画板域重新校准「过切框合并」三个常量。

10x2 域的 GT 框宽中位 72px，画板域只有 58px，原先按 10x2 设的
NARROW_W=25.2 / MERGED_MAX_W=72 / TRIGGER=10 未必适配。
用动态替换 preprocess.py 源码后 exec 的方式注入 segment，网格择优，
护栏：15 示例 15/15、48 变体 48/48、真实截图 certain 6 张不回退。
"""
import os, sys, json, time
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo
from demo import Recognizer, imread_any
from eval_board import run as eval_board_run
from preprocess import CLASSES

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

CODE = open(os.path.join(HERE, 'preprocess.py'), encoding='utf-8').read()
BR = os.path.join(DATA_DIR, 'board_real')
BASE = dict(narrow=25.2, merged_max=72.0, trigger=10)


def mk_segment(p):
    s = CODE
    old = 'NARROW_W, MERGED_MAX_W, TRIGGER = 25.2, 72.0, 10'
    assert old in s
    s = s.replace(old, 'NARROW_W, MERGED_MAX_W, TRIGGER = %s, %s, %s' %
                  (p['narrow'], p['merged_max'], p['trigger']))
    ns = {'__name__': 'preprocess_var'}
    exec(compile(s, 'preprocess_var.py', 'exec'), ns)
    return ns['segment']


def guard(rec, seg):
    demo.segment = seg
    sdir = os.path.join(DATA_DIR, 'samples')
    truth = dict(l.strip().split('\t') for l in open(os.path.join(sdir,'labels.txt'),encoding='utf-8') if '\t' in l)
    s15 = sum(rec.recognize(imread_any(os.path.join(sdir,f)))['text'].replace('\n','') == t
              for f,t in truth.items())
    from synth import usable_fonts, split_fonts, render_line, RNG
    texts = ["12+34=46","7×8=56","9-3=6","84÷4=21","1+2×3=7","305-27=278","6÷2+5=8","9×9=81"]
    ftr,fva = split_fonts(usable_fonts()); rng = RNG(20261227)
    ok = tot = 0
    for fs in (ftr,fva):
        for t in texts:
            g = render_line(t,fs,rng,height=int(rng.integers(38,56)))
            for im in (g,255-g,cv2.GaussianBlur(g,(3,3),0)):
                ok += int(rec.recognize(im)['text'].replace('\n','') == t); tot += 1
    meta = json.load(open(os.path.join(BR,'labels.json'),encoding='utf-8'))
    rok = rtot = 0
    for fn,d in meta.items():
        if not d['certain']: continue
        lines = rec.recognize(imread_any(os.path.join(BR,fn)))['lines']
        rtot += 1; rok += int(lines == d['truth'])
    return s15, ok, tot, rok, rtot


def score_of(rep):
    o = rep['overall']
    return 0.40*o['image_full_acc'] + 0.30*o['line_full_acc'] + 0.20*o['char_acc'] + 0.10*o['gt_cover']


def main():
    rec = Recognizer()
    grid = dict(narrow=[18.0, 25.2, 32.0], merged_max=[58.0, 72.0, 90.0], trigger=[5, 7, 10])
    cands = [dict(BASE)]
    for k, vs in grid.items():
        for v in vs:
            if v == BASE[k]: continue
            p = dict(BASE); p[k] = v; cands.append(p)
    for t in grid['trigger']:
        for n in grid['narrow']:
            p = dict(BASE); p['trigger']=t; p['narrow']=n; p['merged_max']=58.0
            cands.append(p)
    seen, uniq = set(), []
    for p in cands:
        k = json.dumps(p, sort_keys=True)
        if k not in seen: seen.add(k); uniq.append(p)
    print('候选', len(uniq), '组', flush=True)
    t0 = time.time(); out = []
    for i, p in enumerate(uniq):
        seg = mk_segment(p); demo.segment = seg
        rep = eval_board_run(rec, 250, seg, tag='_tmp')
        s15, s48, n48, rok, rtot = guard(rec, seg)
        e = dict(params=p, score=round(score_of(rep),4), overall=rep['overall'],
                 by_scenario=rep['by_scenario'], samples15=s15,
                 variants48=f'{s48}/{n48}', real=f'{rok}/{rtot}')
        out.append(e)
        ok = s15 == 15 and s48 == n48
        if i == 0 or ok:
            print(f"  [{i}] score {e['score']:.4f} 图全对 {rep['overall']['image_full_acc']:.4f} "
                  f"行全对 {rep['overall']['line_full_acc']:.4f} 字符 {rep['overall']['char_acc']:.4f} "
                  f"过切 {rep['overall']['over']} 切出 {rep['overall']['avg_cuts']:.2f} "
                  f"护栏 {s15}/15 {s48}/{n48} 真实 {rok}/{rtot} p={p} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, 'calib_merge_board.json'),'w',encoding='utf-8'), ensure_ascii=False, indent=2)
    safe = [x for x in out if x['samples15']==15 and x['variants48'].split('/')[0]==x['variants48'].split('/')[1]]
    safe.sort(key=lambda x: x['score'], reverse=True)
    print('\n基线:', out[0]['overall'])
    print('无回退', len(safe), '/', len(out))
    for x in safe[:8]:
        print(f"  score {x['score']:.4f} 图全对 {x['overall']['image_full_acc']:.4f} "
              f"行全对 {x['overall']['line_full_acc']:.4f} 字符 {x['overall']['char_acc']:.4f} "
              f"过切 {x['overall']['over']} 真实 {x['real']} p={x['params']}")
    print('用时', round(time.time()-t0,1), 's')


if __name__ == '__main__': main()
