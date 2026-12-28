# -*- coding: utf-8 -*-
"""画板域大样本生成器：批量合成「多行 / 叠字 / 零投影谷」整图与字符级真值。

动机：10x2 是 1200×400、规整 2 行 × 10 字符、固定行距；Web 控制台画板是
1000×320 自由书写，上下行可能**没有垂直投影空白谷**，导致水平投影分行塌成一行。
本生成器专门覆盖「行距从宽到负重叠」的连续谱，并给出与 10x2 同构的
index.jsonl（filename / source / corners / label / line / scenario）。

字库来源（全部自有、无外部数据集）：
  - 10x2 的 640 张精确框真实手写切片（仅取训练组 source，避免留出泄漏）
  - synth 的合成字体 / 手绘运算符字形（训练字体）
输出：board_samples/ 目录（整图 + 切片 + index.jsonl）与 board_samples.zip
用法：python board_gen.py [--n 1200] [--seed 20261227]
"""
import os, sys, json, argparse, collections, shutil
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import CLASSES, ink_mask, to_white_bg, make_canvas
from synth import usable_fonts, split_fonts, render_font_char, draw_hand_symbol, RNG

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

D10 = os.path.join(DATA_DIR, '10x2')
OUT = os.path.join(DATA_DIR, 'board_samples')


def load_bank():
    """返回 {ch: [mask...]}，mask 为 0/255 的墨迹二值图（已裁到外接框）。"""
    bank = collections.defaultdict(list)
    idx = os.path.join(D10, 'index.jsonl')
    rows = [json.loads(l) for l in open(idx, encoding='utf-8') if l.strip()]
    bysrc = collections.defaultdict(list)
    for r in rows: bysrc[r['source']].append(r)
    srcs = sorted(bysrc)
    rng0 = np.random.default_rng(2026 + 10); order = rng0.permutation(len(srcs))
    k = max(1, int(round(len(order) * 0.2)))
    vaset = set(srcs[i] for i in order[:k])
    for r in rows:
        if r['source'] in vaset: continue
        ch = os.path.basename(r['filename']).split(',')[0]
        if ch not in CLASSES: continue
        p = os.path.join(D10, r['filename'])
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        ink = ink_mask(to_white_bg(im))
        yy, xx = np.where(ink > 0)
        if len(xx) < 4: continue
        bank[ch].append(ink[yy.min():yy.max()+1, xx.min():xx.max()+1])
    return bank


def font_glyph(ch, ftr, rng):
    if ch in '+-×÷=.' and rng.random() < 0.5:
        m = draw_hand_symbol(ch, rng, augment=True)
    else:
        m = render_font_char(ch, str(rng.choice(ftr)), rng)
    yy, xx = np.where(m > 0)
    if len(xx) < 4: return None
    return (m[yy.min():yy.max()+1, xx.min():xx.max()+1] > 127).astype(np.uint8) * 255


def build_image(rng, bank, ftr, spec):
    """生成一张画板整图，返回 (灰度图, 每字符标注 list)。"""
    W, H = spec['w'], spec['h']
    nlines = spec['nlines']
    black_bg = spec['black_bg']
    bg = 0 if black_bg else 255
    ink_c = 255 if black_bg else 0
    canvas = np.full((H, W), bg, np.uint8)
    # 行基线：从顶部留白开始，按 gap_ratio * gh 递进；字高按可用垂直空间收敛
    top = int(rng.integers(14, 32))
    max_gh = int((H - 20 - top) / max(0.6, 1.0 + (nlines - 1) * spec['gap_ratio']))
    gh = min(spec['glyph_h'], max_gh)
    if gh < 30: return None, None
    baselines = [top + i * int(round(spec['gap_ratio'] * gh)) for i in range(nlines)]
    if baselines[-1] + gh > H - 8:
        return None, None
    ann = []
    for li, y0 in enumerate(baselines):
        L = int(rng.integers(spec['min_len'], spec['max_len'] + 1))
        chars = [str(rng.choice(CLASSES)) for _ in range(L)]
        tiles = []
        for c in chars:
            src = bank[c] if (bank[c] and rng.random() < spec['real_prob']) else None
            if src:
                m = src[int(rng.integers(0, len(src)))]
            else:
                m = font_glyph(c, ftr, rng)
                if m is None: return None, None
            # 等比缩到目标字高（允许 ±12% 抖动），保持宽高比
            th = max(12, int(gh * rng.uniform(0.88, 1.12)))
            tw = max(3, int(round(m.shape[1] * th / m.shape[0])))
            t = cv2.resize(m, (tw, th), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.25:   # 笔宽扰动
                t = cv2.dilate(t, np.ones((2, 2), np.uint8)) if rng.random() < .5 \
                    else cv2.erode(t, np.ones((2, 2), np.uint8))
            tiles.append((c, (t > 127).astype(np.uint8) * 255))
        step = int(round(gh * spec['step_ratio'] * rng.uniform(0.92, 1.08)))
        sum_w = sum(t.shape[1] for _, t in tiles)
        total_w = sum_w + step * (L - 1)
        if total_w > W - 24:   # 放不下就压缩间距，仍不行则丢弃这张
            step = max(0, (W - 24 - sum_w) // max(1, L - 1))
            total_w = sum_w + step * (L - 1)
            if total_w > W - 24: return None, None
        hi = W - 12 - total_w
        x0 = int(rng.integers(12, max(13, hi + 1)))
        x = x0
        for ci, (c, t) in enumerate(tiles):
            th, tw = t.shape
            dy = int(rng.integers(-3, 4))
            y = y0 + dy
            if y < 0 or y + th > H or x + tw > W: return None, None
            reg = canvas[y:y+th, x:x+tw]
            # 黑底白字时墨迹=255，白底黑字时墨迹=0；用 max/min 合成避免覆盖
            canvas[y:y+th, x:x+tw] = np.maximum(reg, t) if black_bg else np.minimum(reg, 255 - t)
            yy, xx = np.where(t > 0)
            if len(xx):
                ann.append(dict(source=None, corners=[[int(x+xx.min()), int(y+yy.min())],
                                                      [int(x+xx.max()+1), int(y+yy.min())],
                                                      [int(x+xx.max()+1), int(y+yy.max()+1)],
                                                      [int(x+xx.min()), int(y+yy.max()+1)]],
                                label=c, line=li, order=ci))
            x += tw + step
    if spec['noise'] > 0:
        canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, spec['noise'], canvas.shape), 0, 255).astype(np.uint8)
    return canvas, ann


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=20261227)
    a = ap.parse_args()
    rng = RNG(a.seed)
    ftr, fva = split_fonts(usable_fonts())
    bank = load_bank()
    print('真实切片字库:', {k: len(v) for k, v in bank.items()}, flush=True)
    if os.path.exists(OUT): shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, 'images')); os.makedirs(os.path.join(OUT, 'crops'))
    # 场景配比：宽行距(有谷) / 临界窄谷 / 零谷叠字 / 三行 / 单行
    scenarios = [
        ('single',       dict(nlines=1, gap_ratio=0.0,  min_len=3, max_len=12)),
        ('wide_gap',     dict(nlines=2, gap_ratio=1.45, min_len=4, max_len=11)),
        ('tight_gap',    dict(nlines=2, gap_ratio=1.10, min_len=4, max_len=11)),
        ('zero_gap',     dict(nlines=2, gap_ratio=0.96, min_len=4, max_len=11)),
        ('overlap',      dict(nlines=2, gap_ratio=0.80, min_len=4, max_len=11)),
        ('three_lines',  dict(nlines=3, gap_ratio=1.15, min_len=3, max_len=8)),
    ]
    weights = [0.18, 0.22, 0.16, 0.20, 0.16, 0.08]
    rows, labels, n_ok = [], {}, 0
    for i in range(a.n):
        sc = str(rng.choice(scenarios, p=weights)[0]) if False else None
        name = scenarios[int(rng.choice(len(scenarios), p=weights))][0]
        spec = dict(scenarios[[s[0] for s in scenarios].index(name)][1])
        spec.update(w=int(rng.choice([1000, 1000, 1000, 1200, 900, 1400])),
                    h=int(rng.choice([320, 320, 320, 400, 280, 360])),
                    glyph_h=int(rng.integers(58, 112)),
                    step_ratio=float(rng.uniform(0.72, 1.02)),
                    real_prob=float(rng.uniform(0.35, 0.85)),
                    black_bg=bool(rng.random() < 0.55),
                    noise=float(rng.uniform(0, 3.5)))
        g, ann = build_image(rng, bank, ftr, spec)
        if g is None or not ann: continue
        fname = f'{i:05d}_{name}.png'
        cv2.imencode('.png', g)[1].tofile(os.path.join(OUT, 'images', fname))
        lines = collections.defaultdict(list)
        for r in ann:
            r['source'] = fname
            lines[r['line']].append((r['order'], r['label']))
        truth = ','.join(''.join(c for _, c in sorted(lines[k])) for k in sorted(lines))
        labels[fname] = truth.split(',')
        for j, r in enumerate(ann):
            cfn = f'{i:05d}_{j:02d}_{r["label"]}.png'
            x0, y0 = r['corners'][0]; x1, y1 = r['corners'][2]
            cv2.imencode('.png', g[y0:y1, x0:x1])[1].tofile(os.path.join(OUT, 'crops', cfn))
            rows.append(dict(filename='crops/' + cfn, source=fname,
                             corners=r['corners'], label=r['label'], line=r['line'],
                             order=r['order'], scenario=name,
                             gap_ratio=spec['gap_ratio'], w=spec['w'], h=spec['h'],
                             black_bg=spec['black_bg']))
        n_ok += 1
        if (i + 1) % 200 == 0: print(f'  已生成 {i+1}/{a.n}，有效 {n_ok}', flush=True)
    with open(os.path.join(OUT, 'index.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    json.dump(labels, open(os.path.join(OUT, 'labels.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'完成：整图 {n_ok} 张，字符切片 {len(rows)} 张', flush=True)
    cnt = collections.Counter(r['scenario'] for r in rows)
    print('切片场景分布:', dict(cnt))
    imgs = collections.Counter(r['source'] for r in rows)
    print('整图场景分布:', dict(collections.Counter(k.split('_', 1)[1][:-4] for k in imgs)))
    # 打包
    zp = os.path.join(DATA, 'board_samples.zip')
    import zipfile
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for dp, dn, fn in os.walk(OUT):
            for f in fn:
                p = os.path.join(dp, f)
                z.write(p, os.path.join('board_samples', os.path.relpath(p, OUT)))
    print('打包', zp, round(os.path.getsize(zp)/1024/1024, 2), 'MB', flush=True)


if __name__ == '__main__': main()
