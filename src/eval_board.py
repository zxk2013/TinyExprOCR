# -*- coding: utf-8 -*-
"""画板域大样本集评测：分场景量化「分行 / 字符 / 框覆盖 / 过切」四项。

用法：python eval_board.py [--limit 0] [--tag board]
输出 outputs/eval_<tag>.json 与控制台分场景表。
"""
import os, sys, json, argparse, collections, difflib, time
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo
from demo import Recognizer, imread_any

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

BD = os.path.join(DATA_DIR, 'board_samples')


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1]); ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1-ix0) * max(0, iy1-iy0)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua else 0


def gbox(r):
    c = r['corners']
    return (min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c))


def eval_one(rec, gray, truth, grows, seg=None):
    if seg is not None: demo.segment = seg
    out = rec.recognize(gray)
    lines = out['lines']
    # 行全对（按顺序）
    n = min(len(lines), len(truth))
    line_ok = sum(lines[i] == truth[i] for i in range(n))
    full = int(lines == truth)
    p, t = ''.join(lines), ''.join(truth)
    char_ok = sum(b.size for b in difflib.SequenceMatcher(None, t, p, autojunk=False).get_matching_blocks())
    # 框覆盖
    pb = [c['box'] for c in out['chars']]; used = set(); hit = 0
    for r in grows:
        gb = gbox(r); best, bi = 0, -1
        for i, q in enumerate(pb):
            if i in used: continue
            v = iou(gb, q)
            if v > best: best, bi = v, i
        if bi >= 0 and best >= 0.5: hit += 1; used.add(bi)
    k = len(out['chars']); g = len(grows)
    return dict(full=full, line_ok=line_ok, n_lines=len(truth), n_lines_pred=len(lines),
                lines_match=int(len(lines) == len(truth)),
                char_ok=char_ok, char_tot=len(t), cover=hit, cover_tot=g,
                cuts=k, gt=g, over=max(0, k-g), under=max(0, g-k))


def aggregate(items, key=None):
    def agg(v):
        c = collections.Counter()
        for x in v:
            for k in ('full','line_ok','n_lines','lines_match','char_ok','char_tot',
                      'cover','cover_tot','cuts','gt','over','under'):
                c[k] += x[k]
        return dict(n=len(v),
                    image_full=f"{c['full']}/{len(v)}",
                    image_full_acc=round(c['full']/max(len(v),1),4),
                    line_full=f"{c['line_ok']}/{c['n_lines']}",
                    line_full_acc=round(c['line_ok']/max(c['n_lines'],1),4),
                    line_count_acc=round(c['lines_match']/max(len(v),1),4),
                    char_acc=round(c['char_ok']/max(c['char_tot'],1),4),
                    gt_cover=round(c['cover']/max(c['cover_tot'],1),4),
                    avg_cuts=round(c['cuts']/max(len(v),1),2),
                    avg_gt=round(c['gt']/max(len(v),1),2),
                    over=c['over'], under=c['under'])
    if key is None: return agg(items)
    g = collections.defaultdict(list)
    for x in items: g[key(x)].append(x)
    return {k: agg(v) for k, v in sorted(g.items())}


def run(rec, limit=0, seg=None, tag='board'):
    rows = [json.loads(l) for l in open(os.path.join(BD, 'index.jsonl'), encoding='utf-8') if l.strip()]
    labels = json.load(open(os.path.join(BD, 'labels.json'), encoding='utf-8'))
    by = collections.defaultdict(list)
    for r in rows: by[r['source']].append(r)
    srcs = sorted(by)
    if limit: srcs = srcs[:limit]
    out = []
    t0 = time.time()
    for i, src in enumerate(srcs):
        gray = imread_any(os.path.join(BD, 'images', src))
        r = eval_one(rec, gray, labels[src], by[src], seg)
        r.update(source=src, scenario=by[src][0]['scenario'],
                 gap_ratio=by[src][0]['gap_ratio'], black_bg=by[src][0]['black_bg'])
        out.append(r)
        if (i+1) % 200 == 0: print(f'  {i+1}/{len(srcs)} ({time.time()-t0:.0f}s)', flush=True)
    rep = dict(tag=tag, n_images=len(out), overall=aggregate(out),
               by_scenario=aggregate(out, lambda x: x['scenario']),
               by_polarity=aggregate(out, lambda x: 'black_bg' if x['black_bg'] else 'white_bg'),
               by_length=aggregate(out, lambda x: '3-8' if x['gt'] <= 8 else ('9-16' if x['gt'] <= 16 else '17+')),
               seconds=round(time.time()-t0,1))
    json.dump(rep, open(os.path.join(OUT_DIR, f'eval_{tag}.json'),'w',encoding='utf-8'), ensure_ascii=False, indent=2)
    json.dump(out, open(os.path.join(OUT_DIR, f'eval_{tag}_per.json'),'w',encoding='utf-8'), ensure_ascii=False)
    print('\n== 总体 ==', json.dumps(rep['overall'], ensure_ascii=False))
    print('\n== 分场景 ==')
    for k, v in rep['by_scenario'].items():
        print(f"  {k:12s} 图全对 {v['image_full']:>9s} ({v['image_full_acc']:.3f})  行全对 {v['line_full']:>9s} ({v['line_full_acc']:.3f})  "
              f"行数对 {v['line_count_acc']:.3f}  字符 {v['char_acc']:.4f}  框覆盖 {v['gt_cover']:.4f}  切出 {v['avg_cuts']:.2f}/{v['avg_gt']:.2f}")
    print('\n== 按极性 ==')
    for k, v in rep['by_polarity'].items():
        print(f"  {k:10s} 图全对 {v['image_full_acc']:.3f} 行全对 {v['line_full_acc']:.3f} 字符 {v['char_acc']:.4f} 框覆盖 {v['gt_cover']:.4f}")
    print('\n== 按字符数 ==')
    for k, v in rep['by_length'].items():
        print(f"  {k:6s} 图全对 {v['image_full_acc']:.3f} 行全对 {v['line_full_acc']:.3f} 字符 {v['char_acc']:.4f} 框覆盖 {v['gt_cover']:.4f}")
    print('用时', rep['seconds'], 's  ->', os.path.join(OUT_DIR, f'eval_{tag}.json'))
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='board'); a = ap.parse_args()
    run(Recognizer(), a.limit, None, a.tag)
