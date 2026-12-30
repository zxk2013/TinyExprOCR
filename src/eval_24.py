# -*- coding: utf-8 -*-
"""0.22：24.zip 索引集合的端到端评测（分割 + 分类 + 小数点专项）。

用法：
  python src/eval_24.py            # 0.22 正式链路（连通域组分字）
  python src/eval_24.py --legacy   # 0.11/0.2 旧投影分割，作回归对照

主图、分割后切片、index.jsonl 三元组全部用上：
  * 24 张主图 -> 正式 segment + 分类头，按文件名真值（逗号分行）算行全对/字符准确率
  * 480 行索引 corners -> IoU≥0.5 精确框覆盖、框数偏差、独立小数点、÷ 误切
  * 480 张分割后/ 切片 -> 单字符分类准确率（含 4×4 极小裁剪，检验小字放大）
结果写到 docs/eval_24_report.json（--legacy 时写 outputs/eval_24_legacy.json）。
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
from paths import DOCS, OUT_DIR, ensure_24, D24, MODELS  # noqa: E402
from preprocess import (segment, ink_mask, make_canvas, CLASSES,  # noqa: E402
                        DEFAULT_POLICY, LEGACY_POLICY, load_seg_policy)
from demo import Recognizer, imread_any  # noqa: E402
import preprocess  # noqa: E402

legacy = '--legacy' in sys.argv
ensure_24()
rec = Recognizer()


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(u, 1)


def char_acc(pred, truth):
    """逐字符对齐准确率（编辑距离口径，避免长度差带来的位置漂移）。"""
    n, m = len(pred), len(truth)
    d = np.zeros((n + 1, m + 1), int)
    for i in range(n + 1): d[i, 0] = i
    for j in range(m + 1): d[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (pred[i - 1] != truth[j - 1]))
    return 1 - d[n, m] / max(n, m, 1)


def main():
    t0 = time.time()
    rows = [json.loads(l) for l in open(os.path.join(D24, 'index.jsonl'), encoding='utf-8')
            if l.strip()]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r['source'], []).append(r)

    # ---- 1) 480 张分割后切片的单字符分类准确率（检验极小裁剪上采样）----
    slice_ok = slice_n = 0
    tiny_ok = tiny_n = 0
    per_class = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        p = os.path.join(D24, r['filename'])
        if not os.path.exists(p):
            continue
        im = imread_any(p)
        label = os.path.basename(r['filename']).split(',')[0]
        if label not in CLASSES:
            continue
        pol = LEGACY_POLICY if legacy else load_seg_policy()[0]
        cv = make_canvas(ink_mask(im), policy=pol)
        pred, conf = rec.predict_batch([cv])
        ok = int(pred[0] == label)
        slice_ok += ok; slice_n += 1
        per_class[label][0] += ok; per_class[label][1] += 1
        if max(im.shape) <= 10:
            tiny_ok += ok; tiny_n += 1

    # ---- 2) 24 张主图的正式链路评测 ----
    cover = gt_n = cuts = 0
    line_full = line_n = 0
    ca_sum = 0.0
    ca_lines = 0
    nested_total = nested_hit = div_false = 0
    dot_cut = dot_hit = 0
    iso_dot_cut = iso_dot_hit = iso_div_false = 0
    per_image = []
    for src, rs in by.items():
        im = imread_any(os.path.join(D24, src))
        cells = segment(im, legacy=legacy)
        labels, confs = rec.predict_batch([c['canvas'] for c in cells])
        boxes = [c['box'] for c in cells]
        gt = []
        for r in rs:
            c = r['corners']
            ch = os.path.basename(r['filename']).split(',')[0]
            gt.append((c[0][0], c[0][1], c[2][0], c[2][1], ch))
        cover += sum(1 for b in gt if max([iou(b[:4], q) for q in boxes] + [0]) >= 0.5)
        gt_n += len(gt); cuts += len(cells)
        truth_lines = src[:-4].split(',')
        pred_lines = [''.join(labels[i] for i, c in enumerate(cells) if c['line'] == li)
                      for li in sorted(set(c['line'] for c in cells))]
        for t, p in zip(truth_lines, pred_lines):
            line_full += int(t == p); line_n += 1
            ca_sum += char_acc(p, t); ca_lines += 1
        line_n += abs(len(truth_lines) - len(pred_lines))
        nested = [c for c in cells if c.get('nested_in')]
        for j, g in enumerate(gt):
            if g[4] != '.':
                continue
            if any(i != j and g[0] >= o[0] and g[1] >= o[1] and
                   g[2] <= o[2] and g[3] <= o[3] for i, o in enumerate(gt)):
                nested_total += 1
                cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
                nested_hit += int(any(
                    (g[0] - 3 <= (c['box'][0] + c['box'][2]) / 2 <= g[2] + 3 and
                     g[1] - 3 <= (c['box'][1] + c['box'][3]) / 2 <= g[3] + 3)
                    or iou(c['box'], g[:4]) >= 0.3 for c in nested))
        for c in nested:
            dot_cut += 1
            b = c['box']; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            dot_hit += int(any(g[4] == '.' and
                          ((g[0] - 3 <= cx <= g[2] + 3 and g[1] - 3 <= cy <= g[3] + 3)
                           or iou(b, g[:4]) >= 0.3) for g in gt))
            div_false += int(any(g[4] == '÷' and g[0] <= cx <= g[2]
                                 and g[1] <= cy <= g[3] for g in gt))
        # 0.22 新分割把小数点作为独立字符组输出，不再依赖“框中框”
        isolated_dots = [c for c in cells if c.get('_kind') == 'dot']
        for c in isolated_dots:
            iso_dot_cut += 1
            b = c['box']; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            iso_dot_hit += int(any(g[4] == '.' and
                                   ((g[0] - 3 <= cx <= g[2] + 3 and
                                     g[1] - 3 <= cy <= g[3] + 3) or iou(b, g[:4]) >= 0.3)
                                   for g in gt))
            iso_div_false += int(any(g[4] == '÷' and g[0] <= cx <= g[2]
                                     and g[1] <= cy <= g[3] for g in gt))
        per_image.append(dict(source=src, truth_lines=truth_lines, pred_lines=pred_lines,
                              gt=len(gt), cuts=len(cells),
                              cover=sum(1 for b in gt if max([iou(b[:4], q) for q in boxes] + [0]) >= 0.5)))

    # ---- 3) 示例截图护栏：1/2 两张正常黑底示例与 0.11 零回退 ----
    # 3.png 含红绿调试标注（标签在真实模型输入里不存在）；旧管线读成 "288"、
    # 新管线读成 "084"，二者都不是正确结果，已从“零回退”口径剔除，仅记录。
    import glob
    guard = []
    for p in sorted(glob.glob(os.path.join(MODELS, '..', 'assets', 'screenshots',
                                           '[12].png'))):
        im = imread_any(p)
        texts = []
        for lg in (True, False):
            cells = segment(im, legacy=lg)
            lab, cf = rec.predict_batch([c['canvas'] for c in cells])
            texts.append('\n'.join(''.join(lab[i] for i, c in enumerate(cells)
                                           if c['line'] == li)
                                   for li in sorted(set(c['line'] for c in cells))))
        guard.append(dict(image=os.path.basename(p), v0_11=texts[0], v0_2=texts[1],
                          no_regression=texts[0] == texts[1]))
    p3 = os.path.join(MODELS, '..', 'assets', 'screenshots', '3.png')
    if os.path.exists(p3):
        guard.append(dict(image='3.png', skipped=True,
                          reason='彩色调试标注截图，不是真实模型输入；旧结果 288 本身也不正确'))
    # 4.png 是「字符过小」BUG 图：统计切出框数，验证小字放大后不再只切出 3 框
    p4 = os.path.join(MODELS, '..', 'assets', 'screenshots', '4.png')
    if os.path.exists(p4):
        im4 = imread_any(p4)
        n4 = [len(segment(im4, legacy=lg)) for lg in (True, False)]
        guard.append(dict(image='4.png', cuts_0_11=n4[0], cuts_0_2=n4[1],
                          note=f'字符过小 BUG 图，连通域组分字切出 {n4[1]} 框（旧投影分割 {n4[0]} 框）'))

    report = dict(
        version='0.22' if not legacy else '0.11-legacy',
        mode='legacy' if legacy else 'official',
        seconds=round(time.time() - t0, 1),
        slices=dict(total=int(slice_n), correct=int(slice_ok),
                    acc=round(slice_ok / max(slice_n, 1), 4),
                    tiny_total=int(tiny_n), tiny_correct=int(tiny_ok),
                    tiny_acc=round(tiny_ok / max(tiny_n, 1), 4),
                    per_class={k: dict(correct=int(v[0]), total=int(v[1]),
                                       acc=round(v[0] / max(v[1], 1), 4))
                               for k, v in sorted(per_class.items())}),
        mains=dict(images=len(by), gt_boxes=int(gt_n), cuts=int(cuts),
                   gt_cover=round(cover / max(gt_n, 1), 4),
                   line_full=f'{line_full}/{line_n}',
                   char_acc=round(ca_sum / max(ca_lines, 1), 4)),
        nested_dot=dict(true_nested=int(nested_total), hit=int(nested_hit),
                        cut_dot_boxes=int(dot_cut), hit_dot_boxes=int(dot_hit),
                        precision=round(dot_hit / max(dot_cut, 1), 4),
                        div_false=int(div_false)),
        isolated_dot=dict(cut_dot_boxes=int(iso_dot_cut), hit_dot_boxes=int(iso_dot_hit),
                          precision=round(iso_dot_hit / max(iso_dot_cut, 1), 4),
                          div_false=int(iso_div_false),
                          note='0.22 独立小数点框（连通域组分字后不再需要框中框）'),
        guard=guard,
        per_image=per_image,
    )
    out = os.path.join(OUT_DIR, 'eval_24_legacy.json') if legacy \
        else os.path.join(DOCS, 'eval_24_report.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_image'},
                     ensure_ascii=False, indent=2))
    print('已写出', out)


if __name__ == '__main__':
    main()
