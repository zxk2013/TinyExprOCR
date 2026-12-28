# -*- coding: utf-8 -*-
"""0.01 多字准确率迭代：用 10x2 的 640 个精确框做分割多参数联合校准。

目标：直接最大化 32 张 10x2 主图的整行字符准确率（多字准确），
辅以 GT 框 IoU≥0.5 覆盖率与「平均切出个数 vs 真值 20」的偏差；
硬护栏：15 示例 15/15、48 变体 48/48，任何回退的候选直接淘汰。
不引入外部数据、不改权重、不改 32×32 输入契约。
用法：python calib_multichar.py [--trials 48]
"""
import os, sys, json, argparse, collections, difflib, time, itertools
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo
from demo import Recognizer, imread_any
from synth import usable_fonts, split_fonts, render_line, RNG

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

D10 = os.path.join(DATA_DIR, '10x2')
CODE = open(os.path.join(HERE, 'preprocess.py'), encoding='utf-8').read()
rows = [json.loads(l) for l in open(os.path.join(D10, 'index.jsonl'), encoding='utf-8') if l.strip()]
by = collections.defaultdict(list)
for r in rows: by[r['source']].append(r)


def box_of(r):
    c = r['corners']
    return (min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c))


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1]); ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1-ix0)*max(0, iy1-iy0)
    ua = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua else 0


def mk_segment(p):
    """把 preprocess.py 源码中的可校准常数替换后 exec，返回 segment 函数。"""
    s = CODE
    rep = [
        ('0.08 * row_proj.max()', '%s * row_proj.max()' % p['row_thr']),
        ('int(0.01 * bh)', 'int(%s * bh)' % p['col_thr']),
        ('min_len=max(2, int(0.008 * bh)), max_gap=1',
         'min_len=max(2, int(%s * bh)), max_gap=%s' % (p['min_seg'], p['max_gap'])),
        ('yy.mean() > 0.42 * bh', 'yy.mean() > %s * bh' % p['baseline']),
        ('a - pb <= max(2, int(0.22 * bh))', 'a - pb <= max(2, int(%s * bh))' % p['merge_gap']),
        ('seg_h(pa, pb) < 0.5 * bh', 'seg_h(pa, pb) < %s * bh' % p['flat_h']),
        ('seg_h(a, b) < 0.5 * bh', 'seg_h(a, b) < %s * bh' % p['flat_h']),
        ('(b - a) > 1.6 * max(hh, 1)', '(b - a) > %s * max(hh, 1)' % p['flat_ratio']),
        ('b - a > 1.6 * med', 'b - a > %s * med' % p['split_ratio']),
        ('_runs(low, min_len=2, max_gap=0)', '_runs(low, min_len=%s, max_gap=0)' % p['valley_min']),
        ('0.18 * (b - a) < v0 and v1 < 0.82 * (b - a)',
         '%s * (b - a) < v0 and v1 < %s * (b - a)' % (p['valley_lo'], p['valley_hi'])),
    ]
    for a, b in rep:
        if a not in s: raise RuntimeError('未找到待替换常量: ' + a)
        s = s.replace(a, b)
    ns = {'__name__': 'preprocess_var'}
    exec(compile(s, 'preprocess_var.py', 'exec'), ns)
    return ns['segment']


BASE = dict(row_thr=0.08, col_thr=0.01, min_seg=0.008, max_gap=1,
            baseline=0.42, merge_gap=0.22, flat_h=0.5, flat_ratio=1.6,
            split_ratio=1.6, valley_min=2, valley_lo=0.18, valley_hi=0.82)

SPACE = dict(
    row_thr=[0.06, 0.08, 0.10, 0.12],
    col_thr=[0.006, 0.008, 0.01, 0.014, 0.02],
    min_seg=[0.006, 0.008, 0.012, 0.018],
    max_gap=[0, 1, 2],
    baseline=[0.35, 0.42, 0.50],
    merge_gap=[0.14, 0.22, 0.30],
    flat_h=[0.40, 0.50, 0.62],
    flat_ratio=[1.4, 1.6, 2.0],
    split_ratio=[1.4, 1.6, 1.9, 2.2],
    valley_min=[1, 2, 3],
    valley_lo=[0.12, 0.18, 0.25],
    valley_hi=[0.75, 0.82, 0.88],
)


def eval_main(rec, seg):
    demo.segment = seg
    full = char = tot = hit = ngt = over = under = 0
    cuts = []
    lens = collections.defaultdict(lambda: [0, 0])
    for src in sorted(by):
        g = imread_any(os.path.join(D10, src))
        out = rec.recognize(g)
        truth = src[:-4].split(',')
        full += int(out['lines'] == truth)
        p, t = ''.join(out['lines']), ''.join(truth)
        c = sum(b.size for b in difflib.SequenceMatcher(None, t, p, autojunk=False).get_matching_blocks())
        char += c; tot += len(t)
        n = len(out['chars']); cuts.append(n)
        over += max(0, n - 20); under += max(0, 20 - n)
        pb = [x['box'] for x in out['chars']]; used = set()
        for r in by[src]:
            gb = box_of(r); best, bi = 0, -1
            for i, q in enumerate(pb):
                if i in used: continue
                v = iou(gb, q)
                if v > best: best, bi = v, i
            ngt += 1
            if bi >= 0 and best >= 0.5: hit += 1; used.add(bi)
    return dict(full=full, char=round(char/tot, 4), cover=round(hit/ngt, 4),
                avg_cuts=round(float(np.mean(cuts)), 2), over=over, under=under)


def guard(rec, seg):
    demo.segment = seg
    sdir = os.path.join(DATA_DIR, 'samples')
    truth = dict(l.strip().split('\t') for l in open(os.path.join(sdir, 'labels.txt'), encoding='utf-8') if '\t' in l)
    s15 = sum(rec.recognize(imread_any(os.path.join(sdir, f)))['text'].replace('\n', '') == t
              for f, t in truth.items())
    texts = ["12+34=46", "7×8=56", "9-3=6", "84÷4=21", "1+2×3=7", "305-27=278", "6÷2+5=8", "9×9=81"]
    ftr, fva = split_fonts(usable_fonts()); rng = RNG(20261227)
    ok = tot = 0
    for fs in (ftr, fva):
        for t in texts:
            g = render_line(t, fs, rng, height=int(rng.integers(38, 56)))
            for im in (g, 255-g, cv2.GaussianBlur(g, (3, 3), 0)):
                ok += int(rec.recognize(im)['text'].replace('\n', '') == t); tot += 1
    return s15, ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--trials', type=int, default=48)
    a = ap.parse_args()
    rec = Recognizer()
    rng = np.random.default_rng(20261227 + 101)
    cands = [dict(BASE)]
    # 先做单参数扫描（每个维度各取若干值），再做随机组合
    for key, vals in SPACE.items():
        for v in vals:
            if v == BASE[key]: continue
            p = dict(BASE); p[key] = v; cands.append(p)
    for _ in range(a.trials):
        p = {}
        for k, v in SPACE.items():
            x = rng.choice(v)
            p[k] = x.item() if isinstance(x, np.generic) else x
        # 随机组合只扰动一部分维度，避免全部脱轨
        keep = rng.choice(len(SPACE), size=rng.integers(3, 7), replace=False)
        keys = list(SPACE)
        for i, k in enumerate(keys):
            if i not in keep: p[k] = BASE[k]
        cands.append(p)
    seen = set(); uniq = []
    for p in cands:
        k = json.dumps(p, sort_keys=True)
        if k not in seen: seen.add(k); uniq.append(p)
    print(f'候选 {len(uniq)} 组，开始评估 ...', flush=True)
    t0 = time.time(); out = []
    for i, p in enumerate(uniq):
        try: seg = mk_segment(p)
        except Exception as e:
            print('构造失败', e); continue
        e = eval_main(rec, seg)
        s15, s48 = guard(rec, seg)
        e.update(params=p, samples15=s15, variants48=s48)
        out.append(e)
        ok = s15 == 15 and s48 == 48
        if i == 0 or (ok and e['char'] > 0.80):
            print(f"  [{i}] char {e['char']:.4f} cover {e['cover']:.4f} cuts {e['avg_cuts']:.2f} "
                  f"过切{e['over']} 漏切{e['under']} 护栏{s15}/15 {s48}/48 "
                  f"{'OK' if ok else '回退'} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, 'calib_multichar.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    safe = [x for x in out if x['samples15'] == 15 and x['variants48'] == 48]
    safe.sort(key=lambda x: (x['char'], x['cover'], -abs(x['avg_cuts'] - 20)), reverse=True)
    print('\n基线:', {k: out[0][k] for k in ('char','cover','avg_cuts','over','under','full')})
    print(f'无回退候选 {len(safe)}/{len(out)}')
    for x in safe[:8]:
        diff = {k: v for k, v in x['params'].items() if v != BASE[k]}
        print(f"  char {x['char']:.4f} cover {x['cover']:.4f} cuts {x['avg_cuts']:.2f} "
              f"过切{x['over']} 漏切{x['under']} 全对{x['full']}/32  改动 {diff}")
    print('用时', round(time.time()-t0, 1), 's')


if __name__ == '__main__': main()
