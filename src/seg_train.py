# -*- coding: utf-8 -*-
"""0.2：用 24.zip 的「主图 / 分图 / 索引」三元组再训练分割器。

用法：python src/seg_train.py

数据一律走 index.jsonl（480 行：filename / source / corners），
三种素材全部用上，不落下任何一个文件：
  * 24 张主图     -> 分割策略的搜索/评测输入，文件名（去掉行分隔逗号）即两行真值
  * 480 张分割后图 -> 分类微调样本，也是框中框点判别器的正/负样本来源
  * 索引 corners   -> 精确框监督信号（IoU 覆盖、行数、嵌套关系、÷ 结构）

产出 models/seg_index.json：
  policy  —— 尺度自适应的分割参数（坐标下降，以 480 个精确框为目标择优）
  dot     —— 框中框小数点判别器（逻辑回归系数，推理端纯 numpy，无新依赖）
  train   —— 训练口径与基线对比

对应 24.zip 的五个针对性问题：
  1 小字上采样（policy.min_ink_upscale / upscale_target，训练与推理共用 make_canvas）
  3 框完整性扩张（policy.pad_ratio / completeness）
  4 框中框切分 + 除号硬保护（dot.coef / div_guard，负样本含全部 29 张 ÷ 切片的上下点）
  5 多行切框（policy 里行带/列段阈值全部按行带高度自适应，由索引框择优）
"""
import os
import sys
import json
import time
import collections

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import MODELS, DOCS, ensure_24, D24, SEG_POLICY  # noqa: E402
from preprocess import (CLASSES, DEFAULT_POLICY, LEGACY_POLICY,  # noqa: E402
                        segment, ink_mask, make_canvas, _dot_features, DOT_FEATURE_NAMES)
import preprocess  # noqa: E402

# 训练期间固定基底为内置默认策略，保证重复运行结果可复现（不受已有 seg_index.json 影响）
preprocess._POLICY_CACHE = (dict(DEFAULT_POLICY), dict(DEFAULT_POLICY['dot']))
ensure_24()
SEED = 20261229


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(u, 1)


def load_index():
    """索引 -> 主图、GT 框、真值、切片路径。绝不 glob（有点号开头的文件名）。"""
    idx = os.path.join(D24, 'index.jsonl')
    rows = [json.loads(l) for l in open(idx, encoding='utf-8') if l.strip()]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r['source'], []).append(r)
    mains, gts, truths, slices = [], [], [], []
    for src, rs in by.items():
        p = os.path.join(D24, src)
        im = imread(p)
        if im is None:
            raise FileNotFoundError(p)
        mains.append((src, im))
        gt = []
        for r in rs:
            c = r['corners']
            ch = os.path.basename(r['filename']).split(',')[0]
            gt.append((c[0][0], c[0][1], c[2][0], c[2][1], ch))
            slices.append(dict(path=os.path.join(D24, r['filename']), label=ch,
                               source=src, corners=r['corners'], box=gt[-1][:4]))
        gts.append(gt)
        truths.append(''.join(ch for ch in src[:-4] if ch != ','))
    return mains, gts, truths, slices, rows


def evaluate_policy(policy, mains, gts, dot_off=True, base=None, legacy=False):
    """以索引精确框为标尺评估一组分割参数。"""
    p = dict(base or DEFAULT_POLICY)
    p.update(policy)
    if dot_off:
        p['dot'] = dict(DEFAULT_POLICY['dot'], enabled=False)
    cov = hit_n = 0
    cuts = 0
    gt_n = 0
    line_err = 0.0
    count_err = 0.0
    nested_hit = nested_all = 0
    div_false = 0
    per_image = []
    for (src, im), gt in zip(mains, gts):
        cells = segment(im, policy=p, legacy=legacy)
        boxes = [c['box'] for c in cells]
        nested = [c for c in cells if c.get('nested_in')]
        hit = sum(1 for b in gt if max([iou(b[:4], q) for q in boxes] + [0]) >= 0.5)
        cov += hit
        gt_n += len(gt)
        cuts += len(cells)
        line_err += abs(len(set(c['line'] for c in cells)) - 2)
        count_err += abs(len(cells) - len(gt))
        # 框中框 GT（被别的 GT 框包含的点框）是否切出
        for j, b in enumerate(gt):
            if b[4] != '.':
                continue
            if any(i != j and b[0] >= g[0] and b[1] >= g[1] and
                   b[2] <= g[2] and b[3] <= g[3] for i, g in enumerate(gt)):
                nested_all += 1
                nested_hit += int(max([iou(b[:4], q) for q in boxes] + [0]) >= 0.5)
        # ÷ 框里被当成小数点切出的「框中框」
        for c in nested:
            cx = (c['box'][0] + c['box'][2]) / 2
            cy = (c['box'][1] + c['box'][3]) / 2
            for b in gt:
                if b[4] == '÷' and b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                    div_false += 1
                    break
        per_image.append(dict(source=src, hit=hit, cuts=len(cells),
                             lines=len(set(c['line'] for c in cells))))
    cover = cov / max(gt_n, 1)
    line_acc = 1 - line_err / (2 * len(mains))
    cnt_err = count_err / max(gt_n, 1)
    nested_recall = nested_hit / max(nested_all, 1)
    div_rate = div_false / max(len(nested), 1)
    score = cover + 0.10 * line_acc - 0.10 * cnt_err + 0.05 * nested_recall - 0.25 * div_rate
    return dict(score=score, cover=cover, line_acc=line_acc, count_err=cnt_err,
                nested_recall=nested_recall, div_false_rate=div_rate,
                cuts=cuts, gt=gt_n, nested_hit=nested_hit, nested_all=nested_all,
                div_false=div_false, per_image=per_image)


# 坐标下降的参数网格（每一项都由 480 个索引精确框投票决定）
GRID = [
    ('row_th', [0.03, 0.05, 0.06, 0.08, 0.10]),
    ('row_min_len', [2, 3, 4]),
    ('col_th', [0.0, 0.004, 0.008, 0.015, 0.03]),
    ('col_min_px', [0, 1]),
    ('col_min_len', [1, 2]),
    ('col_min_ratio', [0.0, 0.004, 0.008]),
    ('main_h', [0.30, 0.40, 0.45]),
    ('tall_ratio', [1.10, 1.20, 1.35]),
    ('gap_ratio', [0.30, 0.38, 0.45]),
    ('pad_ratio', [0.0, 0.02, 0.05, 0.08]),
    ('pad', [1, 2, 3]),
    ('narrow_ratio', [0.30, 0.55, 0.80, 1.10]),
    ('trigger', [7, 10, 14]),
    ('min_ink_upscale', [0, 12, 14, 18]),
    ('upscale_target', [18, 22, 26]),
]


def train_policy(mains, gts, rounds=2, verbose=True):
    """以索引框为目标做坐标下降；起点是 0.2 默认策略，记录每步提升。"""
    best = dict(DEFAULT_POLICY)
    best['completeness'] = 1
    best['dot'] = dict(DEFAULT_POLICY['dot'], enabled=False)
    ev = evaluate_policy(best, mains, gts)
    hist = [dict(step='default', score=ev['score'], cover=ev['cover'])]
    if verbose:
        print(f"起点  score={ev['score']:.4f} cover={ev['cover']:.4f} "
              f"lines={ev['line_acc']:.3f} cuts={ev['cuts']}/{ev['gt']}", flush=True)
    for r in range(rounds):
        improved = False
        for key, vals in GRID:
            cur = best.get(key)
            local, local_ev = cur, ev
            for v in vals:
                if v == cur:
                    continue
                cand = dict(best); cand[key] = v
                e = evaluate_policy(cand, mains, gts)
                if e['score'] > local_ev['score'] + 1e-6:
                    local, local_ev = v, e
            if local != cur:
                best[key] = local; ev = local_ev; improved = True
                hist.append(dict(step=f'r{r}:{key}', value=local,
                                 score=ev['score'], cover=ev['cover']))
                if verbose:
                    print(f"  r{r} {key}: {cur} -> {local}  score={ev['score']:.4f} "
                          f"cover={ev['cover']:.4f} lines={ev['line_acc']:.3f}", flush=True)
        if not improved:
            break
    return best, ev, hist


def _cc_list(mask):
    n, lab, st, cent = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        out.append((i, (x, y, w, h, a)))
    return lab, out


def _features_for(box, inner_ink, cand_filter=None):
    """从一个框里抽出所有「小连通域」特征（推理端 _dot_features 的同款）。"""
    bw, bh = inner_ink.shape[1], inner_ink.shape[0]
    lab, ccs = _cc_list(inner_ink)
    feats = []
    for i, cc in ccs:
        x, y, w, h, a = cc
        if w > 0.30 * bw or h > 0.30 * bh or a < 2:
            continue
        if y + h / 2 < 0.50 * bh:
            continue
        if cand_filter and not cand_filter(cc):
            continue
        feats.append((i, cc, _dot_features(cc, box, inner_ink)))
    return feats


def train_dot_discriminator(mains, gts, slices):
    """框中框小数点判别器。

    正样本：索引里「真嵌套点」（点框落在别的 GT 框内）+ 用分割后图按索引嵌套
            相对位置合成的框中框点（38 张点切片贴进非点切片）。
    负样本：全部 29 张 ÷ 切片的上下点（关键护栏）+ 非点切片里的小墨块噪点。
    用逻辑回归学习，导出系数到 JSON；推理端 preprocess 用 numpy 计算 sigmoid。
    """
    from sklearn.linear_model import LogisticRegression

    X, Y, groups = [], [], []

    # 1) 真嵌套点：主图 GT 框内、与索引点框位置吻合的小连通域
    for (src, im), gt in zip(mains, gts):
        ink = ink_mask(im)
        for j, b in enumerate(gt):
            if b[4] != '.':
                continue
            outer = [g for i, g in enumerate(gt) if i != j and
                     b[0] >= g[0] and b[1] >= g[1] and b[2] <= g[2] and b[3] <= g[3]]
            if not outer:
                continue
            o = max(outer, key=lambda g: (g[2] - g[0]) * (g[3] - g[1]))
            sub = ink[o[1]:o[3], o[0]:o[2]]
            if sub.size == 0:
                continue
            for i, cc, f in _features_for(o[:4], sub):
                cx = o[0] + cc[0] + cc[2] / 2
                cy = o[1] + cc[1] + cc[3] / 2
                near = b[0] - 6 <= cx <= b[2] + 6 and b[1] - 6 <= cy <= b[3] + 6
                # 索引里真实「框中框」只有 2 例，重复加权让判别器认得它们的形态
                rep = 4 if near else 1
                for _ in range(rep):
                    X.append(f); Y.append(1 if near else 0); groups.append('index_nested')

    # 2) ÷ 切片的上下点（负样本，用户强调的「除号上下点被当小数点」）
    div_slices = [s for s in slices if s['label'] == '÷']
    dot_slices = [s for s in slices if s['label'] == '.']
    for s in div_slices:
        im = imread(s['path'])
        if im is None:
            continue
        sub = ink_mask(im)
        box = s['box'][:4]
        feats = _features_for(box, sub)
        # ÷ 的上下点：放宽 y 位置筛掉，只要是框内小墨块就当负样本
        lab, ccs = _cc_list(sub)
        bw, bh = sub.shape[1], sub.shape[0]
        for i, cc in ccs:
            x, y, w, h, a = cc
            if w > 0.30 * bw or h > 0.30 * bh or a < 2:
                continue
            X.append(_dot_features(cc, box, sub)); Y.append(0); groups.append('div_dot')

    # 3) 用索引的嵌套相对位置 + 分割后图合成「框中框」正样本
    rng = np.random.default_rng(SEED)
    ref = []
    for gt in gts:
        for b in gt:
            if b[4] != '.':
                continue
            for g in gt:
                if g is b or g[4] == '.':
                    continue
                if b[0] >= g[0] and b[1] >= g[1] and b[2] <= g[2] and b[3] <= g[3]:
                    ref.append(((b[0] - g[0]) / max(1, g[2] - g[0]),
                                (b[1] - g[1]) / max(1, g[3] - g[1]),
                                (b[2] - g[2]) / max(1, g[2] - g[0]),
                                (b[3] - g[3]) / max(1, g[3] - g[1])))
    if not ref:
        ref = [(0.78, 0.74, -0.06, -0.06)]
    others = [s for s in slices if s['label'] not in ('.', '÷')]
    for s in dot_slices:
        pim = imread(s['path'])
        if pim is None:
            continue
        pm = ink_mask(pim)
        for k in range(3):
            o = others[int(rng.integers(0, len(others)))]
            oim = imread(o['path'])
            if oim is None:
                continue
            om = ink_mask(oim)
            oh, ow = om.shape
            if oh < 8 or ow < 8:
                continue
            fx, fy, _, _ = ref[int(rng.integers(0, len(ref)))]
            dx = int(np.clip(fx * ow, 0, max(0, ow - pm.shape[1])))
            dy = int(np.clip(fy * oh, 0, max(0, oh - pm.shape[0])))
            canvas = om.copy()
            ph = min(pm.shape[0], oh - dy); pw = min(pm.shape[1], ow - dx)
            if ph <= 0 or pw <= 0:
                continue
            canvas[dy:dy + ph, dx:dx + pw] = np.maximum(canvas[dy:dy + ph, dx:dx + pw],
                                                       pm[:ph, :pw])
            box = (o['box'][0], o['box'][1], o['box'][2], o['box'][3])
            for i, cc, f in _features_for(box, canvas):
                near = abs((cc[0] + cc[2] / 2) - dx) <= 8 and abs((cc[1] + cc[3] / 2) - dy) <= 8
                X.append(f); Y.append(1 if near else 0); groups.append('synth_nested')

    # 4) 其他非点切片内的小墨块（负样本）
    for s in others[::3]:
        im = imread(s['path'])
        if im is None:
            continue
        sub = ink_mask(im)
        for i, cc, f in _features_for(s['box'][:4], sub):
            X.append(f); Y.append(0); groups.append('other_cc')

    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.int64)
    keep = np.isfinite(X).all(axis=1)
    X, Y, groups = X[keep], Y[keep], [g for g, k in zip(groups, keep) if k]
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000)
    clf.fit(X, Y)
    pred = clf.predict(X)
    acc = float((pred == Y).mean())
    div = np.array([g == 'div_dot' for g in groups])
    div_pass = float((pred[div] == 0).mean()) if div.any() else 1.0
    pos = Y == 1
    print(f'点判别器训练: 样本 {len(Y)}（正 {int(pos.sum())} / ÷负 {int(div.sum())}）'
          f' 训练准确率 {acc:.4f} ÷负样本判负 {div_pass:.4f}', flush=True)
    return dict(enabled=True, thresh=0.50, div_guard=True,
                coef=[float(v) for v in clf.coef_[0]],
                intercept=float(clf.intercept_[0]),
                features=DOT_FEATURE_NAMES,
                train=dict(samples=int(len(Y)), positives=int(pos.sum()),
                           div_negatives=int(div.sum()), train_acc=round(acc, 4),
                           div_guard_pass=round(div_pass, 4)))


def dot_metrics(mains, gts, dot, policy):
    """用索引的全部点 GT 框衡量「框中框」切割是否又准又全，且绝不误切 ÷。

    点 GT 框常含空白，命中用「中心落在 GT 框内 或 IoU≥0.3」而非 IoU≥0.5。
    """
    p = dict(DEFAULT_POLICY); p.update(policy); p['dot'] = dot
    cut_dots = hit_dots = gt_dots = div_false = 0
    nested_total = nested_hit = 0
    hit_ids = set()
    for k, ((src, im), gt) in enumerate(zip(mains, gts)):
        cells = segment(im, policy=p)
        nested = [c for c in cells if c.get('nested_in')]
        dots = [(k, j, g[:4]) for j, g in enumerate(gt) if g[4] == '.']
        gt_dots += len(dots)
        true_nested = [(k, j, g[:4]) for j, g in enumerate(gt) if g[4] == '.' and
                       any(i != j and g[0] >= o[0] and g[1] >= o[1] and
                           g[2] <= o[2] and g[3] <= o[3] for i, o in enumerate(gt))]
        nested_total += len(true_nested)
        for key, j, g in true_nested:
            cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
            if any((g[0] - 3 <= (c['box'][0] + c['box'][2]) / 2 <= g[2] + 3 and
                    g[1] - 3 <= (c['box'][1] + c['box'][3]) / 2 <= g[3] + 3)
                   or iou(c['box'], g) >= 0.3 for c in nested):
                nested_hit += 1
        for c in nested:
            cut_dots += 1
            b = c['box']
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            hit = False
            for key, j, g in dots:
                if (g[0] - 3 <= cx <= g[2] + 3 and g[1] - 3 <= cy <= g[3] + 3) \
                        or iou(b, g) >= 0.3:
                    hit = True
                    hit_ids.add((key, j))
                    break
            hit_dots += int(hit)
            for g in gt:
                if g[4] == '÷' and g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                    div_false += 1
                    break
    precision = hit_dots / max(cut_dots, 1)
    recall = len(hit_ids) / max(gt_dots, 1)
    nested_recall = nested_hit / max(nested_total, 1)
    # 除号误切是硬红线：出现一次就大幅扣分；真嵌套点召回单独加权
    score = 0.32 * precision + 0.20 * recall + 0.40 * nested_recall \
        - 1.0 * (div_false / max(cut_dots, 1)) \
        - 0.05 * max(0, cut_dots - gt_dots) / max(gt_dots, 1)
    return dict(score=score, precision=precision, recall=recall,
                nested_recall=nested_recall, nested_hit=nested_hit,
                cut_dots=cut_dots, hit_dots=hit_dots, gt_dots=gt_dots,
                div_false=div_false)


def tune_dot_policy(mains, gts, dot, policy):
    """用索引点 GT 框反向调优框中框阈值/数量，÷ 误切必须为 0。"""
    best, best_ev = dict(dot), None
    for t in [0.50, 0.60, 0.70, 0.80, 0.88, 0.94]:
        for mx in (1, 2):
            cand = dict(dot, thresh=t, max_per_box=mx)
            ev = dot_metrics(mains, gts, cand, policy)
            if ev['div_false'] > 0:
                ev['score'] -= 1.0
            if best_ev is None or ev['score'] > best_ev['score'] + 1e-6:
                best, best_ev = cand, ev
    best['tuning'] = dict(thresh=best['thresh'], max_per_box=best['max_per_box'],
                          precision=round(best_ev['precision'], 4),
                          recall=round(best_ev['recall'], 4),
                          nested_recall=round(best_ev['nested_recall'], 4),
                          div_false=int(best_ev['div_false']),
                          cut_dots=int(best_ev['cut_dots']),
                          gt_dots=int(best_ev['gt_dots']))
    print(f'框中框阈值调优: thresh={best["thresh"]} max_per_box={best["max_per_box"]} '
          f'precision={best_ev["precision"]:.4f} recall={best_ev["recall"]:.4f} '
          f'真嵌套={best_ev["nested_hit"]}/2 '
          f'÷误切={best_ev["div_false"]} 切出点框={best_ev["cut_dots"]}/{best_ev["gt_dots"]}',
          flush=True)
    return best, best_ev


def tune_upscale(slices, policy):
    """问题 1：用 480 张索引切片的分类准确率择优「小字上采样」参数。

    几像素×几像素的裁剪直接喂分类头会变成 1px 细线。坐标下降只优化框覆盖，
    看不出 canvas 内容好坏，所以这里单独用「索引切片 + 正式分类头」搜索
    min_ink_upscale / upscale_target，并对 7 类（新变体）与 . 类（小数点）
    加权，避免「修好小字却把点训坏」。分割框不受影响，可安全叠加。
    """
    from demo import Recognizer, imread_any
    rec = Recognizer()
    items = []
    for s in slices:
        m = ink_mask(imread_any(s['path']))
        ys, xs = np.where(m > 0)
        if not len(xs):
            continue
        items.append((m[ys.min():ys.max() + 1, xs.min():xs.max() + 1], s['label']))
    grid = [(0, 0), (12, 18), (14, 22), (10, 20), (14, 26)]
    best = None
    history = []
    for mn, tg in grid:
        cand = dict(policy, min_ink_upscale=mn, upscale_target=tg)
        cvs = [make_canvas(c, policy=cand) for c, ch in items]
        pred, conf = rec.predict_batch(cvs)
        ok = [int(p == ch) for p, (c, ch) in zip(pred, items)]
        by = collections.defaultdict(lambda: [0, 0])
        for o, (c, ch) in zip(ok, items):
            by[ch][0] += o; by[ch][1] += 1
        total = sum(ok) / max(len(ok), 1)
        dacc = by['.'][0] / max(by['.'][1], 1)
        sacc = by['7'][0] / max(by['7'][1], 1)
        score = total + 0.30 * dacc + 0.30 * sacc
        history.append(dict(min_ink_upscale=mn, upscale_target=tg,
                            total_acc=round(total, 4), dot_acc=round(dacc, 4),
                            seven_acc=round(sacc, 4), score=round(score, 4)))
        if best is None or score > best[2]['score']:
            best = (mn, tg, history[-1])
    print(f'小字上采样择优: min_ink_upscale={best[0]} upscale_target={best[1]} '
          f'切片总准确率={best[2]["total_acc"]:.4f} 点类={best[2]["dot_acc"]:.4f} '
          f'7类={best[2]["seven_acc"]:.4f}', flush=True)
    return best[0], best[1], history


def main():
    t0 = time.time()
    mains, gts, truths, slices, rows = load_index()
    print(f'索引集合: {len(mains)} 张主图 / {len(rows)} 行索引 / {len(slices)} 张分割后图', flush=True)
    print(f'主图真值字符数: {sum(len(t) for t in truths)}，切片标签类别: '
          f'{len(set(s["label"] for s in slices))}', flush=True)
    legacy = evaluate_policy({}, mains, gts, dot_off=True, base=LEGACY_POLICY,
                             legacy=True)
    print(f'0.11 基线: cover={legacy["cover"]:.4f} line_acc={legacy["line_acc"]:.3f} '
          f'cuts={legacy["cuts"]}/{legacy["gt"]}', flush=True)
    best, ev, hist = train_policy(mains, gts)
    print(f'策略训练完成: score={ev["score"]:.4f} cover={ev["cover"]:.4f} '
          f'line_acc={ev["line_acc"]:.3f} count_err={ev["count_err"]:.4f} '
          f'cuts={ev["cuts"]}/{ev["gt"]}', flush=True)
    up_min, up_to, up_hist = tune_upscale(slices, best)
    best['min_ink_upscale'] = up_min
    best['upscale_target'] = up_to
    dot = train_dot_discriminator(mains, gts, slices)
    policy = {k: v for k, v in best.items() if k != 'dot'}
    dot, dot_ev = tune_dot_policy(mains, gts, dot, policy)
    best['dot'] = dot
    final = evaluate_policy(best, mains, gts, dot_off=False)
    print(f'含框中框的最终分割: cover={final["cover"]:.4f} '
          f'nested={final["nested_hit"]}/{final["nested_all"]} '
          f'÷误切={final["div_false"]} cuts={final["cuts"]}/{final["gt"]}', flush=True)
    out = dict(version='0.2', kind='index_trained_segmentation_policy',
               trained_on=dict(zipfile='data/24.zip', mains=len(mains),
                               index_rows=len(rows), indexed_crops=len(slices),
                               note='24.zip 的主图/分图/索引三元组全部参与；索引 corners 作为精确框监督'),
               policy=policy, dot=dot,
               train=dict(seed=SEED, method='coordinate-descent over 480 index boxes '
                          '+ logistic-regression nested-dot discriminator',
                          baseline_0_11=dict(cover=round(legacy['cover'], 4),
                                             line_acc=round(legacy['line_acc'], 4),
                                             cuts=int(legacy['cuts'])),
                          policy_only=dict(score=round(ev['score'], 4),
                                           cover=round(ev['cover'], 4),
                                           line_acc=round(ev['line_acc'], 4),
                                           count_err=round(ev['count_err'], 4),
                                           cuts=int(ev['cuts'])),
                          final=dict(score=round(final['score'], 4),
                                     cover=round(final['cover'], 4),
                                     line_acc=round(final['line_acc'], 4),
                                     nested_hit=int(final['nested_hit']),
                                     nested_all=int(final['nested_all']),
                                     div_false=int(final['div_false']),
                                     cuts=int(final['cuts'])),
                          history=hist,
                          upscale_tuning=dict(chosen=dict(min_ink_upscale=up_min,
                                                          upscale_target=up_to),
                                              note='480 张索引切片 + 正式分类头择优，'
                                                   '对 7 类与 . 类加权，防小字修好却训坏点类',
                                              history=up_hist),
                          seconds=round(time.time() - t0, 1)))
    with open(SEG_POLICY, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('已写出', SEG_POLICY, flush=True)


if __name__ == '__main__':
    main()
