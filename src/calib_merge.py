# -*- coding: utf-8 -*-
"""0.01 多字准确率迭代（第二轮）：数据驱动的「过切框合并」后处理。

诊断：GT 框宽中位 72px，segment 框宽中位仅 44px，40.3% 的切出框宽度不到
GT 中位的一半，每行中位切出 12 个（真值 10）→ 大量字符被切成碎片。
本模块用 640 个 GT 框的真实宽度分布当标尺，把「窄且挨得近」的相邻框合回去，
重新从原图墨迹裁出 32×32 canvas，再交给原有 CharCNN（权重完全不变）。

关键护栏设计：只在「该行切出框数 > trigger」时启用合并。
15 示例与 48 变体最长 10 字符，正常切分不会触发，因此回归集合在结构上不受影响。
用法：python calib_merge.py [--trials 40]
"""
import os, sys, json, argparse, collections, difflib, time
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo
from demo import Recognizer, imread_any
from preprocess import segment as BASE_SEG, ink_mask, to_white_bg, make_canvas
from synth import usable_fonts, split_fonts, render_line, RNG

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

D10 = os.path.join(DATA_DIR, '10x2')
rows = [json.loads(l) for l in open(os.path.join(D10, 'index.jsonl'), encoding='utf-8') if l.strip()]
by = collections.defaultdict(list)
for r in rows: by[r['source']].append(r)
GT_MED_W = 72.0


def box_of(r):
    c = r['corners']
    return (min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c))


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1]); ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1-ix0)*max(0, iy1-iy0)
    ua = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua else 0


def make_merged_segment(p):
    alpha, beta, gamma, trigger = p['alpha'], p['beta'], p['gamma'], p['trigger']
    bw, gw = beta * GT_MED_W, gamma * GT_MED_W

    def seg(gray):
        cells = BASE_SEG(gray)
        if not cells: return cells
        ink = ink_mask(to_white_bg(gray))
        out = []
        for li in sorted(set(c['line'] for c in cells)):
            bs = sorted([c for c in cells if c['line'] == li], key=lambda c: c['box'][0])
            if len(bs) <= trigger:
                out += bs; continue
            changed = True
            while changed:
                changed = False
                for i in range(len(bs) - 1):
                    a, b = bs[i], bs[i+1]
                    x0a, _, x1a, _ = a['box']; x0b, _, x1b, _ = b['box']
                    gap = x0b - x1a
                    w1, w2 = x1a - x0a, x1b - x0b
                    nw = x1b - x0a
                    if gap <= alpha and (min(w1, w2) <= bw or nw <= gw):
                        nb = (a['box'][0], min(a['box'][1], b['box'][1]),
                              b['box'][2], max(a['box'][3], b['box'][3]))
                        x0, y0, x1, y1 = nb
                        crop = ink[max(0, y0):min(ink.shape[0], y1), max(0, x0):min(ink.shape[1], x1)]
                        bs = bs[:i] + [dict(line=li, box=nb, canvas=make_canvas(crop))] + bs[i+2:]
                        changed = True; break
            out += bs
        return sorted(out, key=lambda c: (c['line'], c['box'][0]))
    return seg


def eval_main(rec, seg):
    demo.segment = seg
    full = char = tot = hit = ngt = over = under = 0
    cuts = []
    for src in sorted(by):
        g = imread_any(os.path.join(D10, src))
        out = rec.recognize(g)
        truth = src[:-4].split(',')
        full += int(out['lines'] == truth)
        p, t = ''.join(out['lines']), ''.join(truth)
        char += sum(b.size for b in difflib.SequenceMatcher(None, t, p, autojunk=False).get_matching_blocks())
        tot += len(t)
        n = len(out['chars']); cuts.append(n)
        over += max(0, n-20); under += max(0, 20-n)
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
    ap = argparse.ArgumentParser(); ap.add_argument('--trials', type=int, default=40)
    a = ap.parse_args()
    rec = Recognizer()
    rng = np.random.default_rng(20261227 + 202)
    grid = dict(alpha=[0, 4, 8, 12, 16, 20, 26],
                beta=[0.35, 0.5, 0.65, 0.8],
                gamma=[1.0, 1.3, 1.6, 2.0],
                trigger=[9, 10, 11])
    cands = [dict(alpha=0, beta=0.0, gamma=0.0, trigger=99)]  # 基线：不启用
    for al in grid['alpha']:
        for be in grid['beta']:
            for ga in grid['gamma']:
                cands.append(dict(alpha=al, beta=be, gamma=ga, trigger=10))
    for _ in range(a.trials):
        cands.append({k: (lambda x: x.item() if isinstance(x, np.generic) else x)(rng.choice(v))
                      for k, v in grid.items()})
    seen, uniq = set(), []
    for p in cands:
        k = json.dumps(p, sort_keys=True)
        if k not in seen: seen.add(k); uniq.append(p)
    print(f'候选 {len(uniq)} 组', flush=True)
    t0 = time.time(); out = []
    for i, p in enumerate(uniq):
        seg = make_merged_segment(p)
        e = eval_main(rec, seg); s15, s48 = guard(rec, seg)
        e.update(params=p, samples15=s15, variants48=s48)
        out.append(e)
        if i == 0 or (s15 == 15 and s48 == 48 and e['char'] >= 0.82):
            print(f"  [{i}] char {e['char']:.4f} cover {e['cover']:.4f} cuts {e['avg_cuts']:.2f} "
                  f"过切{e['over']} 漏切{e['under']} 全对{e['full']}/32 护栏{s15}/15 {s48}/48 "
                  f"p={p} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, 'calib_merge.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    safe = [x for x in out if x['samples15'] == 15 and x['variants48'] == 48]
    safe.sort(key=lambda x: (x['char'], x['cover'], -abs(x['avg_cuts']-20)), reverse=True)
    print('\n基线:', {k: out[0][k] for k in ('char','cover','avg_cuts','over','under','full')})
    print(f'无回退候选 {len(safe)}/{len(out)}')
    for x in safe[:10]:
        print(f"  char {x['char']:.4f} cover {x['cover']:.4f} cuts {x['avg_cuts']:.2f} "
              f"过切{x['over']} 漏切{x['under']} 全对{x['full']}/32  p={x['params']}")
    print('用时', round(time.time()-t0, 1), 's')


if __name__ == '__main__': main()
