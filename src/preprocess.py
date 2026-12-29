# -*- coding: utf-8 -*-
"""共享预处理：类别表、单字符归一化、多字符分割。
训练脚本 train.py / finetune.py 与部署脚本 demo.py 都引用本文件，保证训练/推理完全一致。
输入约定：白底黑字（背景亮、墨迹暗）；墨迹在内部一律用 1.0 表示。

0.2 迭代（对应 24.zip 索引集合的五个针对性问题）：
  1. make_canvas 增加「小字上采样」：几像素×几像素的裁剪先放大到合适大小再进模型。
  3. segment 的框完整性扩张由索引策略给出：宁可波及邻字，也要框完整一个字符。
  4. 框中框切分：落在别的字符矩形内的小数点，用索引训练的点判别器单独切出，
     并带「除号结构硬保护」，绝不把 ÷ 的上下点当小数点。
  5. 行带/列段阈值全部改为尺度自适应，由 index.jsonl 的 480 个精确框训练得到，
     修掉原固定像素阈值在多行/小字图上的切框 BUG。
策略文件 models/seg_index.json 由 src/seg_train.py 用索引训练产出；
读不到时回退到内置默认策略；legacy=True 可复现 0.11 分割（评测基线用）。
"""
import json
import os
import cv2
import numpy as np

CLASSES = list("0123456789") + ["+", "-", "×", "÷", "=", "."]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 32
MARGIN = 3

_HERE = os.path.dirname(os.path.abspath(__file__))
SEG_POLICY_PATH = os.path.join(os.path.dirname(_HERE), "models", "seg_index.json")
_POLICY_CACHE = None

# 0.11 的固定参数（legacy 基线 / 策略文件缺失时的保守回退）
LEGACY_POLICY = dict(
    row_th=0.08, row_min_len=4, row_min_ratio=0.03, row_max_gap_ratio=0.01,
    col_th=0.01, col_min_px=1, col_min_len=2, col_min_ratio=0.008, col_max_gap=0,
    small_baseline=0.42, flat_gap_ratio=0.22, flat_seg_ratio=0.4,
    wide_ratio=1.6, split_low=1, valley_min=2,
    main_h=0.45, tall_ratio=1.35, gap_ratio=0.45, min_cc=2, min_per_cluster=1,
    pad=2, pad_ratio=0.0, completeness=0,
    narrow_w=32.0, merged_max_w=58.0, trigger=7,
    min_ink_upscale=0, upscale_target=0,
    dot=dict(enabled=False, thresh=0.5, div_guard=True),
)

# 0.2 默认策略（seg_train.py 训练后会覆盖为索引择优值）
DEFAULT_POLICY = dict(LEGACY_POLICY)
DEFAULT_POLICY.update(dict(
    row_th=0.06, row_min_len=3, row_min_ratio=0.02,
    col_th=0.004, col_min_px=0, col_min_len=1, col_min_ratio=0.004,
    main_h=0.40, tall_ratio=1.20, gap_ratio=0.38,
    pad=2, pad_ratio=0.02, completeness=1,
    narrow_ratio=0.55, merged_max_ratio=1.05,
    min_ink_upscale=14, upscale_target=22,
    dot=dict(enabled=True, thresh=0.50, div_guard=True),
))


def load_seg_policy():
    """加载索引训练出的分割策略；文件缺失/损坏时回退默认策略。"""
    global _POLICY_CACHE
    if _POLICY_CACHE is not None:
        return _POLICY_CACHE
    p = dict(DEFAULT_POLICY)
    dot = dict(DEFAULT_POLICY['dot'])
    try:
        with open(SEG_POLICY_PATH, encoding='utf-8') as f:
            trained = json.load(f)
        for k, v in trained.get('policy', {}).items():
            if k == 'dot' and isinstance(v, dict):
                dot.update(v)
            else:
                p[k] = v
        p['dot'] = dot
    except (OSError, ValueError, TypeError):
        pass
    _POLICY_CACHE = (p, dot)
    return _POLICY_CACHE


def _resolve_policy(policy, legacy=False):
    if legacy:
        return dict(LEGACY_POLICY), dict(LEGACY_POLICY['dot'])
    base, dot = load_seg_policy()
    p = dict(base)
    d = dict(dot)
    if policy:
        for k, v in policy.items():
            if k == 'dot' and isinstance(v, dict):
                d.update(v)
            else:
                p[k] = v
    return p, d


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


def make_canvas(mask: np.ndarray, size: int = IMG_SIZE, policy=None) -> np.ndarray:
    """字符墨迹 mask -> 等比缩放居中到 size×size 的 float32 [0,1] 模型输入。

    0.2：墨迹外接框小于 min_ink_upscale 时，先按三次插值放大到 upscale_target，
    再做轻度平滑恢复笔画，之后才走常规等比归一化。几像素×几像素的裁剪
    （24.zip 里最小 4×4）不会以「1px 细线」的形态直接喂给分类头。
    """
    mask = np.asarray(mask)
    if mask.max() > 1:
        mask = (mask > 127).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.zeros((size, size), np.float32)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if policy is None:
        try:
            policy = _resolve_policy(None)[0]
        except Exception:
            policy = DEFAULT_POLICY
    up_min = float(policy.get('min_ink_upscale', 0) or 0)
    up_to = float(policy.get('upscale_target', 0) or 0)
    h, w = crop.shape
    if up_min > 0 and up_to > up_min and max(h, w) < up_min:
        s = min(4.0, up_to / max(h, w))
        crop = cv2.resize(crop.astype(np.uint8), None, fx=s, fy=s,
                          interpolation=cv2.INTER_CUBIC)
        crop = cv2.GaussianBlur(crop, (3, 3), 0)
        crop = (crop > 96).astype(np.uint8) * 255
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
    """判断一条行带是否应二次分行，返回行带内 y 切点列表（0.2 参数由索引训练）。"""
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


# ---------------------------------------------------------------------------
# 0.2 框中框：小数点判别器（由 src/seg_train.py 用 index.jsonl + 分割后/ 训练）
# ---------------------------------------------------------------------------
DOT_FEATURE_NAMES = [
    'cc_w_rel', 'cc_h_rel', 'cc_y_rel', 'cc_x_rel', 'mid_bar',
    'paired_dot', 'cc_area_rel', 'bottom_dist_rel', 'box_aspect', 'cc_bottom_bias',
    'cc_aspect', 'cc_solidity', 'n_small_cc', 'upper_small_cc',
]


def _dot_features(cc, box, inner_ink):
    """候选小连通域 + 外框 -> 判别特征。内框墨迹为 0/255 二值图。"""
    x, y, w, h, area = cc
    # cc 坐标是相对 inner_ink 的局部坐标；所有特征用内框尺寸归一，不受全局平移影响
    bw, bh = inner_ink.shape[1], inner_ink.shape[0]
    cx, cy = x + w / 2, y + h / 2
    # 外框中部是否有长横杠（÷ 的中间横、= 的一横）
    mid = inner_ink[int(0.38 * bh):int(0.62 * bh), :]
    row_cov = (mid > 0).sum(axis=1) / bw if mid.size else np.zeros(1)
    mid_bar = 1.0 if row_cov.size and row_cov.max() > 0.52 else 0.0
    # 外框内是否存在与候选 x 接近的「上方小点」（÷ 的成对点结构）
    upper = inner_ink[:int(0.45 * bh), :]
    paired = 0.0
    nsmall = 0
    nupper = 0
    if upper.size:
        n, lab, st, cent = cv2.connectedComponentsWithStats((upper > 0).astype(np.uint8), 8)
        for i in range(1, n):
            ux, uy, uw, uh, ua = st[i]
            if uw <= 0.3 * bw and uh <= 0.3 * bh and ua >= 2:
                nupper += 1
                if abs((cent[i][0]) - cx) <= 0.28 * bw:
                    paired = 1.0
    # 全框内的小连通域数量（÷ 通常有上下两点，普通字符框内多为 0）
    ncc, lcc, scc, ccc = cv2.connectedComponentsWithStats((inner_ink > 0).astype(np.uint8), 8)
    for i in range(1, ncc):
        if scc[i, 2] <= 0.3 * bw and scc[i, 3] <= 0.3 * bh and scc[i, 4] >= 2:
            nsmall += 1
    return [
        w / bh, h / bh, cy / bh, cx / bw, mid_bar, paired,
        area / (bh * bh), (bh - cy) / bh, bw / bh,
        1.0 if cy > 0.62 * bh else 0.0,
        w / max(h, 1), area / max(w * h, 1), float(nsmall), float(nupper),
    ]


def _dot_score(feat, dot_policy):
    coef = dot_policy.get('coef')
    if not coef:
        # 未训练时的保守规则：仅接受基线附近、无横杠、无成对点的小墨块
        return 1.0 if (feat[2] > 0.68 and feat[4] < 0.5 and feat[5] < 0.5
                       and feat[0] < 0.30 and feat[1] < 0.30) else 0.0
    z = float(np.dot(np.asarray(coef, np.float64), np.asarray(feat, np.float64))
              + float(dot_policy.get('intercept', 0.0)))
    return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, z))))


def _nested_dots(ink, cells, p, dot):
    """在已切字符框内找「框中框」小数点，追加独立点框并把点墨迹从外框挖掉。

    除号保护（用户强调的细活）：中部有横杠且上方存在成对小点 => 整个 ÷ 结构
    不参与点切分，无论判别器打分多高。避免「解决了嵌套点，却把 ÷ 的上下点
    当成小数点」。
    """
    if not dot.get('enabled'):
        return cells
    thresh = float(dot.get('thresh', 0.5))
    guard = bool(dot.get('div_guard', True))
    max_per_box = int(dot.get('max_per_box', 1))
    aspect_lo = float(dot.get('aspect_lo', 0.45))
    aspect_hi = float(dot.get('aspect_hi', 2.20))
    solidity_min = float(dot.get('solidity_min', 0.35))
    h, w = ink.shape
    out = []
    for c in cells:
        x0, y0, x1, y1 = c['box']
        sub = ink[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if sub.size == 0:
            out.append(c)
            continue
        bw, bh = sub.shape[1], sub.shape[0]
        n, lab, st, cent = cv2.connectedComponentsWithStats((sub > 0).astype(np.uint8), 8)
        cand = []
        small_all = []
        for i in range(1, n):
            x, y, cw, ch, area = st[i]
            if cw > 0.30 * bw or ch > 0.30 * bh or area < 2:
                continue
            small_all.append((i, (x, y, cw, ch, area)))
            cy = y + ch / 2
            if cy < 0.50 * bh:      # 小数点只在基线附近
                continue
            # 形态硬约束：近圆/近方的实心墨块，排除细竖笔画、横杠碎片
            aspect = cw / max(ch, 1)
            solidity = area / max(cw * ch, 1)
            if not (aspect_lo <= aspect <= aspect_hi and solidity >= solidity_min):
                continue
            # 框中框要求外框明显大于点，避免「点里再切点」
            if bw < 3 * cw or bh < 3 * ch:
                continue
            cand.append((i, (x, y, cw, ch, area)))
        if not cand:
            out.append(c)
            continue
        # ---- ÷ 结构硬保护：中部横杠 / 上下成对小点，整框跳过 ----
        if guard:
            mid = sub[int(0.38 * bh):int(0.62 * bh), :]
            row_cov = (mid > 0).sum(axis=1) / max(1, bw) if mid.size else np.zeros(1)
            has_mid_bar = bool(row_cov.size and row_cov.max() > 0.52)
            upper_small = sum(1 for i, cc in small_all
                              if cc[1] + cc[3] / 2 < 0.45 * bh)
            lower_small = sum(1 for i, cc in small_all
                              if cc[1] + cc[3] / 2 > 0.55 * bh)
            paired = upper_small >= 1 and lower_small >= 1
            if has_mid_bar or paired:
                out.append(c)
                continue
        scored = []
        for i, cc in cand:
            feat = _dot_features(cc, c['box'], sub)
            # 只排除「中部横杠」与「成对上方点」两种 ÷ 特征；
            # 大字符框上半部有零散小墨块很常见，不能一刀切禁掉真嵌套点
            if guard and (feat[4] > 0.5 or feat[5] > 0.5):
                continue
            s = _dot_score(feat, dot)
            if s >= thresh:
                scored.append((s, i, cc, feat))
        if not scored:
            out.append(c)
            continue
        scored.sort(key=lambda t: -t[0])
        picked = scored[:max_per_box]
        # 外框挖掉点墨迹后重做 canvas；点自己作为框中框追加
        clean = sub.copy()
        for s, i, cc, feat in picked:
            clean[lab == i] = 0
        outer = dict(c)
        outer['canvas'] = make_canvas(clean, policy=p)
        out.append(outer)
        for s, i, cc, feat in picked:
            x, y, cw, ch, area = cc
            pp = 1
            db = (int(x0 + max(0, x - pp)), int(y0 + max(0, y - pp)),
                  int(x0 + min(bw, x + cw + pp)), int(y0 + min(bh, y + ch + pp)))
            dcrop = ink[max(0, db[1]):min(h, db[3]), max(0, db[0]):min(w, db[2])]
            out.append({"line": c['line'], "box": db,
                        "canvas": make_canvas(dcrop, policy=p),
                        "nested_in": c['box']})
    return sorted(out, key=lambda c: (c['line'], c['box'][0], c['box'][1]))


def segment(gray: np.ndarray, policy=None, legacy=False):
    """把整张图（可含多行、多个字符）切成字符画布。
    返回 list of dict: {line, box:(x0,y0,x1,y1), canvas: 32x32 float32}

    采用「墨迹 ROI 裁剪 → 水平投影分行 → 垂直投影分列」，天然兼容 ÷、=、+ 这类多部件符号。
    0.2：所有阈值改为按行带高度自适应（不再用固定像素），由 24.zip 的
    index.jsonl 精确框训练得到，见 models/seg_index.json / src/seg_train.py。
    """
    p, dot = _resolve_policy(policy, legacy)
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
    lines = _runs(row_proj > max(1, p['row_th'] * row_proj.max()),
                  min_len=max(p['row_min_len'], int(p['row_min_ratio'] * rh)),
                  max_gap=max(2, int(p['row_max_gap_ratio'] * rh)))

    # ---- 二次分行：水平投影无谷时，用主笔画连通域 y 中心把叠在一起的两行分开 ----
    bands = []
    for y0, y1 in lines:
        cuts = _extra_line_cuts(roi[y0:y1], p)
        if cuts:
            edges = [y0] + [y0 + c for c in cuts] + [y1]
            bands += list(zip(edges[:-1], edges[1:]))
        else:
            bands.append((y0, y1))

    band_heights = []
    for li, (y0, y1) in enumerate(bands):
        band = roi[y0:y1]
        col_proj = (band > 0).sum(axis=0)
        bh = y1 - y0
        band_heights.append(bh)
        cols = _runs(col_proj > max(p['col_min_px'], int(p['col_th'] * bh)),
                     min_len=max(p['col_min_len'], int(p['col_min_ratio'] * bh)),
                     max_gap=p['col_max_gap'])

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
            if len(yy) and yy.mean() > p['small_baseline'] * bh:
                small_ok.append((a, b))
        cols = small_ok

        # 合并被拆开的多部件符号（÷ 的点与横线、= 的两横错开等）
        merged = []
        for a, b in cols:
            if merged:
                pa, pb = merged[-1]
                if a - pb <= max(2, int(p['flat_gap_ratio'] * bh)) \
                        and seg_h(pa, pb) < p['flat_seg_ratio'] * bh \
                        and seg_h(a, b) < p['flat_seg_ratio'] * bh:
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
                is_flat = (b - a) > p['wide_ratio'] * max(hh, 1)
                if b - a > p['wide_ratio'] * med and not is_flat:
                    proj = (band[:, a:b] > 0).sum(axis=0)
                    low = proj <= p['split_low']
                    valleys = _runs(low, min_len=p['valley_min'], max_gap=0)
                    cuts = [a + (v0 + v1) // 2 for v0, v1 in valleys
                            if 0.18 * (b - a) < v0 and v1 < 0.82 * (b - a)]
                    if cuts:
                        edges = [a] + cuts + [b]
                        split += list(zip(edges[:-1], edges[1:]))
                        continue
                split.append((a, b))
            cols = split
        # 框完整性扩张：宁可让邻字被波及，也要把字符整个框进来（索引训练出的比例）
        pp = int(p['pad']) + int(p['pad_ratio'] * bh) if p.get('completeness') else int(p['pad'])
        for x0, x1 in cols:
            sub = band[:, x0:x1]
            ys, xs = np.where(sub > 0)
            if len(xs) < 4:
                continue
            cy0, cy1 = y0 + ys.min(), y0 + ys.max() + 1
            ca, cb = max(0, cy0 - pp), min(rh, cy1 + pp)
            pa, pb = max(0, x0 - pp), min(rw, x1 + pp)
            crop = roi[ca:cb, pa:pb]
            result.append({"line": li,
                           "box": (int(rx0 + pa), int(ry0 + ca),
                                   int(rx0 + pb), int(ry0 + cb)),
                           "canvas": make_canvas(crop, policy=p)})

    # ---- 过切框合并：阈值按行带高度缩放（0.11 的固定 32/58px 会吞掉小字图的框）----
    bhm = float(np.median(band_heights)) if band_heights else 1.0
    NARROW_W = p.get('narrow_ratio', 0) * bhm if p.get('narrow_ratio') else p['narrow_w']
    MERGED_MAX_W = p.get('merged_max_ratio', 0) * bhm if p.get('merged_max_ratio') else p['merged_max_w']
    TRIGGER = p['trigger']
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
                narrow = min(x1a - x0a, x1b - x0b) <= NARROW_W
                # completeness=1 时只在「至少一个窄框」才合并，不吞完整字符
                cond = narrow if p.get('completeness') else (narrow or nw <= MERGED_MAX_W)
                if gap <= 0 and cond:
                    nb = (a["box"][0], min(a["box"][1], b["box"][1]),
                          b["box"][2], max(a["box"][3], b["box"][3]))
                    x0, y0, x1, y1 = nb
                    crop = ink[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
                    bs = bs[:i] + [{"line": li, "box": nb,
                                    "canvas": make_canvas(crop, policy=p)}] + bs[i + 2:]
                    changed = True
                    break
        merged_result += bs
    merged_result = sorted(merged_result, key=lambda c: (c["line"], c["box"][0]))
    return _nested_dots(ink, merged_result, p, dot)
