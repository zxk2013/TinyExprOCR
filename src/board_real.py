# -*- coding: utf-8 -*-
"""把 Web 控制台截图中暴露问题的画板裁成自包含回归集 board_real/。

来源：用户提供的 6 张截图。抹掉绿色分割框与红色序号标记后只留墨迹，
真值按人工可读内容标注；`certain` 表示真值确定（计入硬指标），
`qualitative` 表示只作定性观察（位置歧义，不计入硬指标）。
用法：python board_real.py [--src 原始截图目录]，默认 data/training_data/raw_screenshots/
"""
import os, json, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

SRC = os.path.join(DATA_DIR, 'raw_screenshots')
OUT = os.path.join(DATA_DIR, 'board_real')
# (文件名, 真值行列表, 是否计入硬指标, 备注)
CASES = [
    ('image_5fe760d5.png', ['1234'], True, '单行 1234，正常'),
    ('image_1ee23061.png', ['1234', '5'], True, '上行 1234 + 下行 5，零投影谷'),
    ('image_f6ca0919.png', ['1234', '567'], True, '两行，谷仅 6px 临界'),
    ('image_cf6ddc1e.png', ['1+2-3.4'], True, '黑底白字单行 1+2-3.4'),
    ('image_5774cbd1.png', ['13', '24'], False, '叠字零谷，真值行归属有歧义，定性观察'),
    ('image_9efcde80.png', ['13', '24'], True, '两行 13/24，谷 15px，正确分行'),
]


def crop_board(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None: return None
    # 同时找纯黑画板与近白画板
    black = np.all(im < 12, axis=2).astype(np.uint8) * 255
    white = np.all(im > 235, axis=2).astype(np.uint8) * 255
    best = None
    for m in (black, white):
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        cs = [s for s in st[1:] if s[4] > 15000 and s[2] > 180 and s[3] > 90]
        for s in cs:
            if best is None or s[4] > best[4]: best = s
    if best is None: return None
    x, y, w, h, _ = best
    c = im[y:y+h, x:x+w].copy()
    b, g, r = cv2.split(c)
    green = (g > 110) & (g > r * 1.35) & (g > b * 1.15)
    red = (r > 110) & (r > g * 1.35) & (r > b * 1.2)
    # 用邻近像素填掉彩色标注（避免留下黑边被当墨迹）
    c[green | red] = 0 if np.median(c) < 128 else 255
    return cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)


def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--src", default=SRC)
    a=ap.parse_args(); SRC=a.src
    os.makedirs(OUT, exist_ok=True)
    meta = {}
    for fn, truth, certain, note in CASES:
        p = os.path.join(SRC, fn)
        if not os.path.exists(p): print('缺', fn); continue
        g = crop_board(p)
        if g is None: print('画板未定位', fn); continue
        name = fn.replace('image_', 'real_')
        cv2.imencode('.png', g)[1].tofile(os.path.join(OUT, name))
        meta[name] = dict(truth=truth, certain=certain, note=note, shape=[g.shape[1], g.shape[0]])
        print(name, g.shape[1], 'x', g.shape[0], truth, 'certain' if certain else 'qualitative')
    json.dump(meta, open(os.path.join(OUT, 'labels.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('共', len(meta), '张 ->', OUT)


if __name__ == '__main__': main()
