# -*- coding: utf-8 -*-
"""分行增强原型：连通域 y 中心二次分行 + 框尺度守卫。

独立模块，不直接改 preprocess.py；由 calib_board.py 注入 demo.segment 做择优，
验证通过后再写回主线。

动机：Web 画板自由书写时上下行可能没有垂直投影空白谷（zero_gap / overlap 场景），
水平投影分行会把两行并成一条，进而在列投影里把上下叠字合成竖长巨框。
"""
import cv2, numpy as np
from preprocess import (ink_mask, to_white_bg, _runs, make_canvas,
                        segment as BASE_SEG)


def _y_centers(band):
    """行带内连通域的 (y中心, 高度, 面积)，过滤噪点与 ÷ 的小圆点。"""
    n, lab, st, cent = cv2.connectedComponentsWithStats((band > 0).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 6 or h < 3: continue
        out.append((cent[i][1], h, a, x, w))
    return out


def _split_band(band, p):
    """判断一条行带是否应二次分行，返回切分点列表（行带内 y 坐标）。

    只用「主笔画连通域」的高度≥行带高的 main_h 倍者参与聚类：
    ÷ 的圆点、= 的两横、小数点这些部件 y 中心天然偏离，若把它们算进去，
    正常单行也会被误判成两行。这是第一版二次分行把字符准确率打崩的原因。
    """
    bh = band.shape[0]
    cs = _y_centers(band)
    main = [c for c in cs if c[1] >= p['main_h'] * bh]
    if len(main) < p['min_cc']: return []
    hmed = float(np.median([c[1] for c in main]))
    if hmed <= 0 or bh < p['tall_ratio'] * hmed:
        return []   # 行带高度与单字高度相当 -> 本来就是一行
    ys = sorted(c[0] for c in main)
    gaps = [(ys[i+1] - ys[i], i) for i in range(len(ys)-1)]
    cut = [ys[i] + (ys[i+1]-ys[i])/2 for g, i in gaps
           if g > p['gap_ratio'] * hmed]
    if not cut: return []
    edges = [0] + cut + [bh]
    counts = [sum(1 for y in ys if edges[j] <= y < edges[j+1]) for j in range(len(edges)-1)]
    if sum(c >= p['min_per_cluster'] for c in counts) < 2: return []
    return [int(round(c)) for c in cut]


def make_segment(p):
    """返回强化版 segment(gray) -> list of dict，接口与 preprocess.segment 完全一致。"""
    def seg(gray):
        ink = ink_mask(to_white_bg(gray))
        h, w = ink.shape
        ys0, xs0 = np.where(ink > 0)
        if len(xs0) == 0: return []
        pad = max(4, int(0.02 * max(h, w)))
        ry0, ry1 = max(0, ys0.min()-pad), min(h, ys0.max()+1+pad)
        rx0, rx1 = max(0, xs0.min()-pad), min(w, xs0.max()+1+pad)
        roi = ink[ry0:ry1, rx0:rx1]
        rh, rw = roi.shape
        row_proj = (roi > 0).sum(axis=1)
        lines = _runs(row_proj > max(1, 0.08 * row_proj.max()),
                      min_len=max(4, int(0.03 * rh)),
                      max_gap=max(2, int(0.01 * rh)))
        # ---- 二次分行：对过高的行带用连通域 y 中心再切 ----
        bands = []
        for y0, y1 in lines:
            cuts = _split_band(roi[y0:y1], p) if p['enable'] else []
            if cuts:
                edges = [y0] + [y0 + c for c in cuts] + [y1]
                bands += list(zip(edges[:-1], edges[1:]))
            else:
                bands.append((y0, y1))
        result = []
        for li, (y0, y1) in enumerate(bands):
            band = roi[y0:y1]
            col_proj = (band > 0).sum(axis=0)
            bh = y1 - y0
            cols = _runs(col_proj > max(1, int(0.01 * bh)),
                         min_len=max(2, int(0.008 * bh)), max_gap=0)
            def seg_h(aa, bb):
                yy = np.where(band[:, aa:bb] > 0)[0]
                return (yy.max() - yy.min() + 1) if len(yy) else 0
            small_ok = []
            for a, b in cols:
                if b - a >= 3: small_ok.append((a, b)); continue
                yy, xx = np.where(band[:, a:b] > 0)
                if len(yy) and yy.mean() > 0.42 * bh: small_ok.append((a, b))
            cols = small_ok
            merged = []
            for a, b in cols:
                if merged:
                    pa, pb = merged[-1]
                    if a - pb <= max(2, int(0.22 * bh)) and seg_h(pa, pb) < 0.4 * bh \
                            and seg_h(a, b) < 0.4 * bh:
                        merged[-1] = (pa, b); continue
                merged.append((a, b))
            cols = merged
            widths = [b - a for a, b in cols]
            med = float(np.median(widths)) if widths else 0
            if med > 0:
                split = []
                for a, b in cols:
                    hh = seg_h(a, b)
                    is_flat = (b - a) > 1.6 * max(hh, 1)
                    if b - a > 1.6 * med and not is_flat:
                        proj = (band[:, a:b] > 0).sum(axis=0)
                        low = proj <= 1
                        valleys = _runs(low, min_len=2, max_gap=0)
                        cuts = [a + (v0 + v1)//2 for v0, v1 in valleys
                                if 0.18*(b-a) < v0 and v1 < 0.82*(b-a)]
                        if cuts:
                            edges = [a] + cuts + [b]
                            split += list(zip(edges[:-1], edges[1:])); continue
                    split.append((a, b))
                cols = split
            for x0, x1 in cols:
                sub = band[:, x0:x1]
                ys, xs = np.where(sub > 0)
                if len(xs) < 4: continue
                cy0, cy1 = y0 + ys.min(), y0 + ys.max() + 1
                pp = 2
                ca, cb = max(0, cy0-pp), min(rh, cy1+pp)
                pa, pb = max(0, x0-pp), min(rw, x1+pp)
                crop = roi[ca:cb, pa:pb]
                result.append({"line": li,
                               "box": (int(rx0+pa), int(ry0+ca), int(rx0+pb), int(ry0+cb)),
                               "canvas": make_canvas(crop)})
        # ---- v0.10 过切框合并（原样保留） ----
        NARROW_W, MERGED_MAX_W, TRIGGER = 25.2, 72.0, 10
        merged_result = []
        for li in sorted(set(c["line"] for c in result)):
            bs = sorted([c for c in result if c["line"] == li], key=lambda c: c["box"][0])
            if len(bs) <= TRIGGER: merged_result += bs; continue
            changed = True
            while changed:
                changed = False
                for i in range(len(bs)-1):
                    a, b = bs[i], bs[i+1]
                    x0a, _, x1a, _ = a["box"]; x0b, _, x1b, _ = b["box"]
                    gap, nw = x0b-x1a, x1b-x0a
                    if gap <= 0 and (min(x1a-x0a, x1b-x0b) <= NARROW_W or nw <= MERGED_MAX_W):
                        nb = (a["box"][0], min(a["box"][1], b["box"][1]),
                              b["box"][2], max(a["box"][3], b["box"][3]))
                        x0, y0, x1, y1 = nb
                        crop = ink[max(0,y0):min(h,y1), max(0,x0):min(w,x1)]
                        bs = bs[:i] + [{"line": li, "box": nb,
                                        "canvas": make_canvas(crop)}] + bs[i+2:]
                        changed = True; break
            merged_result += bs
        out = sorted(merged_result, key=lambda c: (c["line"], c["box"][0]))
        # ---- 框尺度守卫：拦下异常竖长框 / 近空框 ----
        if p['enable_guard']:
            kept = []
            for c in out:
                x0, y0, x1, y1 = c['box']
                bw, bh = x1-x0, y1-y0
                ar = bw / max(bh, 1)
                dens = float(c['canvas'].mean())
                if ar < p['min_ar'] or ar > p['max_ar'] or dens < p['min_dens']:
                    continue
                kept.append(c)
            out = kept
        return out
    return seg


DEFAULT = dict(enable=True, main_h=0.45, tall_ratio=1.35, gap_ratio=0.75,
               min_cc=4, min_per_cluster=2, enable_guard=True,
               min_ar=0.0, max_ar=99.0, min_dens=0.0)
