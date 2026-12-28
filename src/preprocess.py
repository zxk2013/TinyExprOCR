# -*- coding: utf-8 -*-
"""共享预处理：类别表、单字符归一化、多字符分割。
训练脚本 train.py 与部署脚本 demo.py 都引用本文件，保证训练/推理完全一致。
输入约定：白底黑字（背景亮、墨迹暗）；墨迹在内部一律用 1.0 表示。
"""
import cv2
import numpy as np

CLASSES = list("0123456789") + ["+", "-", "×", "÷", "=", "."]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 32
MARGIN = 3


def to_white_bg(gray: np.ndarray) -> np.ndarray:
    """统一成白底黑字。黑底白字（如截图/黑背景）自动反相。"""
    g = np.asarray(gray, dtype=np.uint8)
    h, w = g.shape
    k = max(2, min(h, w) // 20)
    border = np.concatenate([g[:k].ravel(), g[-k:].ravel(),
                             g[:, :k].ravel(), g[:, -k:].ravel()])
    if float(border.mean()) < 128:
        g = 255 - g
    return g


def ink_mask(white_bg: np.ndarray) -> np.ndarray:
    """白底黑字 -> 墨迹二值图 (0/255)。"""
    g = to_white_bg(white_bg)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # 只按连通域面积去孤立噪点，不做形态学开闭：保护 '-'、'=' 的细横杠
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    clean = np.zeros_like(ink)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 2:
            clean[lab == i] = 255
    return clean


def make_canvas(mask: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """字符墨迹 mask -> 等比缩放居中到 size×size 的 float32 [0,1] 模型输入。"""
    mask = np.asarray(mask)
    if mask.max() > 1:
        mask = (mask > 127).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.zeros((size, size), np.float32)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    box = size - 2 * MARGIN
    scale = min(box / max(h, 1), box / max(w, 1))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = cv2.resize(crop.astype(np.uint8), (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size), np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small.astype(np.float32) / 255.0
    return canvas


def _main_y_centers(band: np.ndarray, main_h: float):
    """行带内「主笔画」连通域的 y 中心，用于零投影谷时二次分行。

    只保留高度 >= main_h * 行带高的连通域：÷ 的圆点、= 的两横、小数点
    这些部件 y 中心天然偏离，若参与聚类会把正常单行误判成两行。
    """
    n, lab, st, cent = cv2.connectedComponentsWithStats((band > 0).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 6 or h < 3 or h < main_h * band.shape[0]:
            continue
        out.append((float(cent[i][1]), h))
    return out


def _extra_line_cuts(band: np.ndarray, p: dict):
    """判断一条行带是否应二次分行，返回行带内 y 切点列表。"""
    bh = band.shape[0]
    cs = _main_y_centers(band, p['main_h'])
    if len(cs) < p['min_cc']:
        return []
    hmed = float(np.median([c[1] for c in cs]))
    if hmed <= 0 or bh < p['tall_ratio'] * hmed:
        return []   # 行带高度与单字高度相当，本来就是一行
    ys = sorted(c[0] for c in cs)
    cut = [ys[i] + (ys[i + 1] - ys[i]) / 2 for i in range(len(ys) - 1)
           if ys[i + 1] - ys[i] > p['gap_ratio'] * hmed]
    if not cut:
        return []
    edges = [0] + cut + [bh]
    counts = [sum(1 for y in ys if edges[j] <= y < edges[j + 1])
              for j in range(len(edges) - 1)]
    if sum(c >= p['min_per_cluster'] for c in counts) < 2:
        return []
    return [int(round(c)) for c in cut]


# 由 898 张画板域合成样本（11752 个字符精确框）+ 7 张真实截图护栏择优
EXTRA_SPLIT = dict(main_h=0.45, tall_ratio=1.35, gap_ratio=0.45,
                   min_cc=2, min_per_cluster=1)


def _runs(on: np.ndarray, min_len: int, max_gap: int):
    """布尔序列 -> 连续段 [(start, end)]，允许合并极短间隔。"""
    segs, i, n = [], 0, len(on)
    while i < n:
        if not on[i]:
            i += 1
            continue
        j = i
        while j < n and (on[j] or (j + max_gap < n and on[j:j + max_gap + 1].any())):
            j += 1
        segs.append((i, j))
        i = j
    return [(a, b) for a, b in segs if b - a >= min_len]


def segment(gray: np.ndarray):
    """把整张图（可含多行、多个字符）切成字符画布。
    返回 list of dict: {line, box:(x0,y0,x1,y1), canvas: 32x32 float32}
    采用「墨迹 ROI 裁剪 → 水平投影分行 → 垂直投影分列」，天然兼容 ÷、=、+ 这类多部件符号。

    行带/列段阈值取投影自身峰值的相对比例，且只在墨迹外接框内计算：
    避免大面积留白把阈值按整图宽度抬高，导致细笔画/手写体的行带被截成「半截字」。
    这一先验来自人工整行素材（每图 8 字符、单行/双行/单字重复）的结构统计。
    """
    ink = ink_mask(gray)
    h, w = ink.shape
    result = []
    ys0, xs0 = np.where(ink > 0)
    if len(xs0) == 0:
        return result
    pad = max(4, int(0.02 * max(h, w)))
    ry0, ry1 = max(0, ys0.min() - pad), min(h, ys0.max() + 1 + pad)
    rx0, rx1 = max(0, xs0.min() - pad), min(w, xs0.max() + 1 + pad)
    roi = ink[ry0:ry1, rx0:rx1]
    rh, rw = roi.shape

    row_proj = (roi > 0).sum(axis=1)
    lines = _runs(row_proj > max(1, 0.08 * row_proj.max()),
                  min_len=max(4, int(0.03 * rh)), max_gap=max(2, int(0.01 * rh)))

    # ---- 二次分行：水平投影无谷时，用主笔画连通域 y 中心把叠在一起的两行分开 ----
    # 画板自由书写的上下行可能没有垂直空白谷（zero_gap / overlap 场景），
    # 只靠投影会把两行并成一条，再在列投影里把上下叠字合成竖长巨框。
    bands = []
    for y0, y1 in lines:
        cuts = _extra_line_cuts(roi[y0:y1], EXTRA_SPLIT)
        if cuts:
            edges = [y0] + [y0 + c for c in cuts] + [y1]
            bands += list(zip(edges[:-1], edges[1:]))
        else:
            bands.append((y0, y1))

    for li, (y0, y1) in enumerate(bands):
        band = roi[y0:y1]
        col_proj = (band > 0).sum(axis=0)
        bh = y1 - y0
        cols = _runs(col_proj > max(1, int(0.01 * bh)),
                     min_len=max(2, int(0.008 * bh)), max_gap=0)
        def seg_h(aa, bb):
            yy = np.where(band[:, aa:bb] > 0)[0]
            return (yy.max() - yy.min() + 1) if len(yy) else 0

        # 极小列段（某些字体的句点只有 2px 宽）保留为小数点候选，
        # 但必须落在行带下半部（基线附近），否则按噪点丢弃。
        small_ok = []
        for a, b in cols:
            if b - a >= 3:
                small_ok.append((a, b)); continue
            yy, xx = np.where(band[:, a:b] > 0)
            if len(yy) and yy.mean() > 0.42 * bh:
                small_ok.append((a, b))
        cols = small_ok

        # 合并被拆开的多部件符号（÷ 的点与横线、= 的两横错开等）
        merged = []
        for a, b in cols:
            if merged:
                pa, pb = merged[-1]
                # 两段都得是「扁部件」（÷ 的点/横线、= 的两横），避免 '-' 被吞进相邻数字
                if a - pb <= max(2, int(0.22 * bh)) and seg_h(pa, pb) < 0.4 * bh \
                        and seg_h(a, b) < 0.4 * bh:
                    merged[-1] = (pa, b)
                    continue
            merged.append((a, b))
        cols = merged

        # 过宽段只按真实投影「谷」切分粘连字符，绝不按比例硬切
        widths = [b - a for a, b in cols]
        med = float(np.median(widths)) if widths else 0
        if med > 0:
            split = []
            for a, b in cols:
                hh = seg_h(a, b)
                is_flat = (b - a) > 1.6 * max(hh, 1)  # -、= 等横杠符号不参与粘连切分
                if b - a > 1.6 * med and not is_flat:
                    proj = (band[:, a:b] > 0).sum(axis=0)
                    low = proj <= 1  # 只认真正的空白列，细横杠笔画不能当粘连间隙
                    valleys = _runs(low, min_len=2, max_gap=0)
                    cuts = [a + (v0 + v1) // 2 for v0, v1 in valleys
                            if 0.18 * (b - a) < v0 and v1 < 0.82 * (b - a)]
                    if cuts:
                        edges = [a] + cuts + [b]
                        split += list(zip(edges[:-1], edges[1:]))
                        continue
                split.append((a, b))
            cols = split
        for x0, x1 in cols:
            sub = band[:, x0:x1]
            ys, xs = np.where(sub > 0)
            if len(xs) < 4:
                continue
            cy0, cy1 = y0 + ys.min(), y0 + ys.max() + 1
            pp = 2
            ca, cb = max(0, cy0 - pp), min(rh, cy1 + pp)
            pa, pb = max(0, x0 - pp), min(rw, x1 + pp)
            crop = roi[ca:cb, pa:pb]
            result.append({"line": li,
                           "box": (int(rx0 + pa), int(ry0 + ca),
                                   int(rx0 + pb), int(ry0 + cb)),
                           "canvas": make_canvas(crop)})

    # ---- 过切框合并（由 10x2 的 640 个精确框校准）----
    # 实测：GT 框宽中位 72px，投影切分框宽中位仅 44px，40.3% 的切出框宽度
    # 不到 GT 中位一半，即大量单字符被切成 2~3 个窄框。把「相接/重叠且窄」
    # 的相邻框合回去，重新从原图墨迹裁 canvas，再交给原分类头（权重不变）。
    # 阈值 = GT 中位宽的 0.35 / 1.0 倍（25.2 / 72 px），由 32 张 10x2 主图
    # 网格搜索 + 15 示例/48 变体回归护栏择优得到。
    # 仅在该行切出 > 10 个框时启用：短串、示例图、合成算式行不会触发。
    # 0.11 画板域二次校准：GT 框宽中位 58px（10x2 是 72px），
    # 由 898 张画板域样本 + 7 张真实截图护栏择优（过切 3446→3016，护栏不回退）
    NARROW_W, MERGED_MAX_W, TRIGGER = 32.0, 58.0, 7
    merged_result = []
    for li in sorted(set(c["line"] for c in result)):
        bs = sorted([c for c in result if c["line"] == li], key=lambda c: c["box"][0])
        if len(bs) <= TRIGGER:
            merged_result += bs
            continue
        changed = True
        while changed:
            changed = False
            for i in range(len(bs) - 1):
                a, b = bs[i], bs[i + 1]
                x0a, _, x1a, _ = a["box"]
                x0b, _, x1b, _ = b["box"]
                gap = x0b - x1a
                nw = x1b - x0a
                if gap <= 0 and (min(x1a - x0a, x1b - x0b) <= NARROW_W or nw <= MERGED_MAX_W):
                    nb = (a["box"][0], min(a["box"][1], b["box"][1]),
                          b["box"][2], max(a["box"][3], b["box"][3]))
                    x0, y0, x1, y1 = nb
                    crop = ink[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
                    bs = bs[:i] + [{"line": li, "box": nb,
                                    "canvas": make_canvas(crop)}] + bs[i + 2:]
                    changed = True
                    break
        merged_result += bs
    return sorted(merged_result, key=lambda c: (c["line"], c["box"][0]))
