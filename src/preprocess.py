# -*- coding: utf-8 -*-
"""共享预处理：类别表、单字符归一化、多字符分割。
训练脚本 train.py / finetune.py 与部署脚本 demo.py 都引用本文件，保证训练/推理完全一致。
输入约定：白底黑字（背景亮、墨迹暗）；墨迹在内部一律用 1.0 表示。

0.22 分割（默认，segment(new)）:
  * 连通域组分字：先按连通域识别笔画部件，再合并同一字符的部件、拆开共用列范围
    的不同字符；小数点和除号上下点单独处理，绝不把邻字墨迹切进识别 canvas。
  * 字符框紧贴真实墨迹：去掉 0.2 的 completeness 膨胀，根治「小数点被数字框吞掉」
    后又靠框中框判别器补救带来的漏检/重复框。
  * 行边界不再切穿连通域；靠近行界的断笔部件（7 的顶横、横线、小数点）按同列
    主笔画归属，修掉「一个 7 被切成 7 + 1 / - + -」。
  * ÷ 结构重组：被行带拆开的上点/横线/下点，按「点-横线中心距 ≤ 1.0×横线宽」
    重新合成 ÷；只有行距/字符间距明显更大时才保留为两个小数点和减号。
  * 小图增强：最长边 ≤ 400px 且字高 < 128px 的低分辨率图，先放大 2~6 倍并用
    0.55×Otsu 的严格阈值分离粘连，再切字；框会除回原图坐标。
  * legacy=True 保留 0.2/0.11 投影分割，用于回归对照与复现旧评测。

0.2 迭代（旧版投影分割，对应 24.zip 索引集合的五个针对性问题）：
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


def _segment_legacy(gray: np.ndarray, policy=None, legacy=False):
    """0.2/0.11 旧投影分割（legacy 路径）。把整张图切成字符画布。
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


# ---------------------------------------------------------------------------
# 0.22：连通域组分字（默认分割）
# ---------------------------------------------------------------------------
class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _v22_gap(a0, a1, b0, b1):
    return max(0, b0 - a1, a0 - b1)


def _v22_ov(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def _v22_bbox(members, ccs):
    return (min(ccs[i]['x'] for i in members), min(ccs[i]['y'] for i in members),
            max(ccs[i]['x'] + ccs[i]['w'] for i in members),
            max(ccs[i]['y'] + ccs[i]['h'] for i in members))


def _v22_split_cluster(sub, H, policy):
    """把一个投影列段拆成完整的字符组，返回每组专属墨迹 mask。

    解决的正是投影法无解的几类情况：
      * 同一个字符的多个连通域（分离的 7 顶横/横线、= 两横、÷ 横+两点）合成一组；
      * 列范围重叠但实际独立的字符（例如 1 和 2）按连通域拆开；
      * 小数点从数字列段里独立出来，数字 canvas 不再带点。
    """
    n, lab, st, cent = cv2.connectedComponentsWithStats((sub > 0).astype(np.uint8), 8)
    ccs = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in st[i]]
        if area < 4 or max(w, h) < 3:
            continue
        ccs.append(dict(id=len(ccs), label=i, x=x, y=y, w=w, h=h, area=area,
                        cx=float(cent[i][0]), cy=float(cent[i][1])))
    if not ccs:
        return []

    def is_dot(c):
        m = max(c['w'], c['h'])
        if m > 0.30 * H or m < 2:
            return False
        aspect = c['w'] / max(c['h'], 1)
        solid = c['area'] / max(c['w'] * c['h'], 1)
        return 0.40 <= aspect <= 2.5 and solid >= 0.42 and c['area'] >= 4

    for c in ccs:
        c['dot'] = is_dot(c)
        c['body'] = (not c['dot']) and c['h'] >= 0.48 * H

    # 1) 同一字符被抬笔分开的高笔画（8 的上下圈、断开的 7 竖撇）：
    #    只有 x 中心几乎重合时才合并，避免把相邻的 1 和 2 并成一个字。
    uf = _DSU(len(ccs))
    bodies = [i for i, c in enumerate(ccs) if c['body']]
    for ii, i in enumerate(bodies):
        a = ccs[i]
        for j in bodies[ii + 1:]:
            b = ccs[j]
            if _v22_gap(a['y'], a['y'] + a['h'], b['y'], b['y'] + b['h']) > 0.10 * H:
                continue
            dx = abs(a['cx'] - b['cx'])
            ovx = _v22_ov(a['x'], a['x'] + a['w'], b['x'], b['x'] + b['w'])
            if dx > 0.32 * max(a['w'], b['w']):
                continue
            if ovx <= 0 and dx > 0.10 * H:
                continue
            if max(a['x'] + a['w'], b['x'] + b['w']) - min(a['x'], b['x']) > 1.05 * H:
                continue
            uf.union(i, j)
    seed_groups = {}
    for i in bodies:
        seed_groups.setdefault(uf.find(i), []).append(i)
    groups = [dict(members=list(v), units=len(v)) for v in seed_groups.values()]
    for g in groups:
        g['box'] = _v22_bbox(g['members'], ccs)

    # 2) 无高笔画的小部件：先按同列邻域组合（= 两横、+ 的横竖、断笔顶横）。
    pieces = [i for i, c in enumerate(ccs) if not c['dot'] and not c['body']]

    def wide_bar(c):
        return c['w'] >= 1.8 * max(c['h'], 1) and c['w'] >= 0.22 * H

    puf = _DSU(len(ccs))
    for ii, i in enumerate(pieces):
        a = ccs[i]
        for j in pieces[ii + 1:]:
            b = ccs[j]
            vgap = _v22_gap(a['y'], a['y'] + a['h'], b['y'], b['y'] + b['h'])
            max_vgap = 0.22 * H
            if wide_bar(a) and wide_bar(b):
                # 等号两横可以分得很开；两横 x 重叠且宽度相近时仍属同一符号。
                if abs(a['w'] - b['w']) <= 0.45 * max(a['w'], b['w']):
                    max_vgap = 0.42 * H
            if vgap > max_vgap:
                continue
            ovx = _v22_ov(a['x'], a['x'] + a['w'], b['x'], b['x'] + b['w'])
            dx = abs(a['cx'] - b['cx'])
            if ovx <= 0 and dx > 0.12 * H:
                continue
            if max(a['x'] + a['w'], b['x'] + b['w']) - min(a['x'], b['x']) > 0.9 * H:
                continue
            if max(a['y'] + a['h'], b['y'] + b['h']) - min(a['y'], b['y']) > 0.9 * H:
                continue
            puf.union(i, j)
    piece_groups = {}
    for i in pieces:
        piece_groups.setdefault(puf.find(i), []).append(i)
    for members in piece_groups.values():
        groups.append(dict(members=list(members), units=0))
    for g in groups:
        g['box'] = _v22_bbox(g['members'], ccs)
        g['guarded'] = False

    # 3) 两横等号：保持独立，不吸附到旁边的数字。
    for g in groups:
        if g['units']:
            continue
        bars = [ccs[i] for i in g['members'] if wide_bar(ccs[i])]
        if len(bars) >= 2 and all(abs(bars[0]['w'] - b['w']) <= 0.5 * max(bars[0]['w'], b['w'])
                                  for b in bars[1:]):
            g['guarded'] = True

    # 4) 除号：横线 + 正上方一点 + 正下方一点。必须在「吸附到数字」之前识别，
    #    否则紧挨着 4 的 ÷ 横线会被算进 4。
    guard_dots = set()
    for g in groups:
        if g['units']:
            continue
        x0, y0, x1, y1 = g['box']
        if x1 - x0 < 2.0 * max(1, y1 - y0) or y1 - y0 > 0.42 * H:
            continue
        bcx, bcy = (x0 + x1) / 2, (y0 + y1) / 2
        above, below = [], []
        for i, c in enumerate(ccs):
            if not c['dot'] or i in guard_dots:
                continue
            if abs(c['cx'] - bcx) > max(0.35 * (x1 - x0), 0.16 * H):
                continue
            d = c['cy'] - bcy
            if 0.08 * H <= d <= 0.55 * H:
                below.append(i)
            elif -0.55 * H <= d <= -0.08 * H:
                above.append(i)
        if above and below:
            da = min(above, key=lambda i: abs(ccs[i]['cy'] - bcy))
            db = min(below, key=lambda i: abs(ccs[i]['cy'] - bcy))
            g['members'] += [da, db]
            guard_dots.update([da, db])
            g['guarded'] = True
            g['box'] = _v22_bbox(g['members'], ccs)

    # 5) 把断笔顶横/横线/分离笔画吸附到同列主笔画；横杠只有中心落在主笔画
    #    列范围内才吸附，独立减号/等号保持自己的框。
    seeds = [g for g in groups if g['units'] > 0]
    loose = [g for g in groups if g['units'] == 0 and not g['guarded']]
    for g in loose:
        x0, y0, x1, y1 = g['box']
        if x1 - x0 > 0.85 * H:
            continue
        g_is_bar = any(wide_bar(ccs[i]) for i in g['members'])
        best = None
        for s in seeds:
            sx0, sy0, sx1, sy1 = s['box']
            vgap = _v22_gap(y0, y1, sy0, sy1)
            ovx = _v22_ov(x0, x1, sx0, sx1)
            xgap = _v22_gap(x0, x1, sx0, sx1)
            if g_is_bar:
                # 7 的顶横 / 横线在与主笔画的列范围内才属于该字；
                # 数字旁边的减号、等号中心不在主笔画列内，不能被吞掉。
                if not (sx0 - 0.05 * (sx1 - sx0) <= (x0 + x1) / 2
                        <= sx1 + 0.05 * (sx1 - sx0)):
                    continue
                if y0 > sy1 + 0.02 * H or y1 < sy0 - 0.28 * H:
                    continue
                if vgap > 0.25 * H:
                    continue
            else:
                if vgap > 0.22 * H:
                    continue
                if ovx <= 0 and xgap > 0.10 * H:
                    continue
            if max(sx1, x1) - min(sx0, x0) > 1.15 * max(sx1 - sx0, 0.9 * H):
                continue
            cost = xgap + (0 if ovx > 0 else 0.15 * H) + 0.7 * vgap \
                + 0.15 * abs((x0 + x1) / 2 - (sx0 + sx1) / 2)
            if best is None or cost < best[0]:
                best = (cost, s)
        if best is not None:
            best[1]['members'] += g['members']
            g['members'] = []
    groups = [g for g in groups if g['members']]
    for g in groups:
        g['box'] = _v22_bbox(g['members'], ccs)

    # 6) 剩下的点：被主笔画列范围包住的点（例如 4 左下角的小数点）作为
    #    独立字符放在主笔画之后；不重复、不污染数字 canvas。
    dot_ids = [i for i, c in enumerate(ccs) if c['dot']]
    used = set(guard_dots)
    for i in dot_ids:
        if i not in used:
            groups.append(dict(members=[i], units=0))
    for g in groups:
        g['box'] = _v22_bbox(g['members'], ccs)
        g['dot'] = all(ccs[i]['dot'] for i in g['members'])
        g['body'] = (not g['dot']) and (g['box'][3] - g['box'][1]) >= 0.48 * H

    solids = sorted([g for g in groups if not g['dot']], key=lambda g: g['box'][0])
    dots = sorted([g for g in groups if g['dot']], key=lambda g: g['box'][0])
    for d in dots:
        dx0, dx1 = d['box'][0], d['box'][2]
        host, best = None, None
        for h in solids:
            ov = _v22_ov(dx0, dx1, h['box'][0], h['box'][2])
            if ov <= 0:
                continue
            dist = abs((dx0 + dx1) / 2 - (h['box'][0] + h['box'][2]) / 2)
            if best is None or dist < best:
                best, host = dist, h
        d['_key'] = (host['box'][0] + 0.001 * H) if host is not None else d['box'][0]
    for g in solids:
        g['_key'] = g['box'][0]
    groups = sorted(solids + dots, key=lambda g: (g['_key'], g['box'][0]))

    for g in groups:
        mask = np.zeros_like(sub)
        for i in g['members']:
            mask[lab == ccs[i]['label']] = 255
        g['mask'] = mask
    return groups


def _segment_v22(gray, policy=None, debug=False):
    """0.22 默认分割：行投影定大行，连通域组分字 + 除法符号重组。"""
    p, _ = _resolve_policy(policy, False)
    ink = ink_mask(gray)
    h, w = ink.shape
    ys0, xs0 = np.where(ink > 0)
    if len(xs0) == 0:
        return []
    pad = max(4, int(0.02 * max(h, w)))
    ry0, ry1 = max(0, ys0.min() - pad), min(h, ys0.max() + 1 + pad)
    rx0, rx1 = max(0, xs0.min() - pad), min(w, xs0.max() + 1 + pad)
    roi = ink[ry0:ry1, rx0:rx1]
    rh, rw = roi.shape

    ncc, lab, st, _ = cv2.connectedComponentsWithStats((roi > 0).astype(np.uint8), 8)
    comp_h = [st[i, cv2.CC_STAT_HEIGHT] for i in range(1, ncc) if st[i, cv2.CC_STAT_AREA] >= 4]
    Hg = float(np.percentile(comp_h, 90)) if comp_h else float(rh)
    Hg = max(Hg, 4.0)

    row_proj = (roi > 0).sum(axis=1)
    lines = _runs(row_proj > max(1, p['row_th'] * row_proj.max()),
                  min_len=max(p['row_min_len'], int(p['row_min_ratio'] * rh)),
                  max_gap=max(2, int(p['row_max_gap_ratio'] * rh)))
    bands = []
    if p.get('extra_line_split', 1):
        for y0, y1 in lines:
            cuts = _extra_line_cuts(roi[y0:y1], p)
            edges = [y0] + [y0 + c for c in cuts] + [y1]
            bands += list(zip(edges[:-1], edges[1:]))
    else:
        bands = list(lines)

    def band_hmax(y0, y1):
        hs = []
        for i in range(1, ncc):
            x, y, cw, ch, a = st[i]
            if ch < 3:
                continue
            if min(y1, y + ch) - max(y0, y) > 0.5 * ch:
                hs.append(ch)
        return max(hs) if hs else 0

    # 断笔形成的小行带（例如 7 的顶横）没有完整字高，合并到最近的真实行，
    # 不允许它单独变成一行、多出 '-' 或 '.'。
    if len(bands) > 1:
        stats = [(b, band_hmax(*b)) for b in bands]
        main = [b for b, hm in stats if hm >= 0.50 * Hg]
        if main and len(main) < len(bands):
            merged = {b: [] for b in main}
            for b, hm in stats:
                if b in merged:
                    merged[b].append(b)
                else:
                    target = min(main, key=lambda mb: _v22_gap(b[0], b[1], mb[0], mb[1]))
                    merged[target].append(b)
            bands = []
            for mb in main:
                parts = merged[mb]
                bands.append((min(a for a, _ in parts), max(c for _, c in parts)))
            bands.sort()

    # 每个连通域只归属一个行带。行界绝不把字形切成两半。
    band_members = [[] for _ in bands]
    cc_info = {}
    for i in range(1, ncc):
        x, y, cw, ch, a = [int(v) for v in st[i]]
        if a < 4 or max(cw, ch) < 3:
            continue
        m = max(cw, ch)
        aspect = cw / max(ch, 1)
        solid = a / max(cw * ch, 1)
        is_dot = (m <= 0.30 * Hg and 0.40 <= aspect <= 2.5
                  and solid >= 0.42 and a >= 4)
        cc_info[i] = dict(x=x, y=y, w=cw, h=ch, a=a, dot=is_dot,
                          body=(not is_dot) and ch >= 0.45 * Hg)
        best, best_ov = 0, -1
        for bi, (b0, b1) in enumerate(bands):
            ov = min(b1, y + ch) - max(b0, y)
            if ov > best_ov:
                best, best_ov = bi, ov
        band_members[best].append(i)

    # 紧贴行界的短部件（7 顶横等）跟着同列主笔画走，而不是跟着它碰巧
    # 落入的行带走。这是修「多框笔画」的关键一步。
    if len(bands) > 1:
        body_boxes = [[] for _ in bands]
        for bi, ids in enumerate(band_members):
            for i in ids:
                c = cc_info[i]
                if c['body']:
                    body_boxes[bi].append((c['x'], c['x'] + c['w'], c['y'],
                                           c['y'] + c['h'], c['x'] + c['w'] / 2))
        for i, c in cc_info.items():
            if c['body'] or c['dot']:
                continue
            near = min(min(abs(c['y'] - b0), abs(c['y'] + c['h'] - b0),
                           abs(c['y'] - b1), abs(c['y'] + c['h'] - b1))
                       for b0, b1 in bands)
            if near > 0.18 * Hg:
                continue
            own = next(bi for bi, ids in enumerate(band_members) if i in ids)
            best_bi, best_cost = own, None
            for bi, boxes in enumerate(body_boxes):
                if not boxes:
                    continue
                if bi != own:
                    vg = min(_v22_gap(c['y'], c['y'] + c['h'], b[2], b[3]) for b in boxes)
                    if vg > 0.20 * Hg:
                        continue
                else:
                    vg = 0.0
                best_ov, best_cd = 0.0, 1e9
                for bx0, bx1, by0, by1, bcx in boxes:
                    ov = _v22_ov(c['x'], c['x'] + c['w'], bx0, bx1)
                    if ov / max(c['w'], 1) > best_ov:
                        best_ov = ov / max(c['w'], 1)
                    best_cd = min(best_cd, abs((c['x'] + c['w'] / 2) - bcx))
                cost = 0.5 * vg + 0.35 * Hg * (1.0 - best_ov) + 0.1 * best_cd
                if best_cost is None or cost < best_cost:
                    best_bi, best_cost = bi, cost
            if best_bi != own:
                band_members[own].remove(i)
                band_members[best_bi].append(i)

    result = []
    for li, (y0, y1) in enumerate(bands):
        members = band_members[li]
        if not members:
            continue
        band = np.zeros_like(roi)
        for i in members:
            band[lab == i] = 255
        ys, xs = np.where(band > 0)
        btop, bbot = int(ys.min()), int(ys.max()) + 1
        bh = max(1, bbot - btop)
        col_proj = (band > 0).sum(axis=0)
        cols = _runs(col_proj > max(p['col_min_px'], int(p['col_th'] * bh)),
                     min_len=max(p['col_min_len'], int(p['col_min_ratio'] * bh)),
                     max_gap=p['col_max_gap'])

        def seg_h(aa, bb):
            yy = np.where(band[:, aa:bb] > 0)[0]
            return (yy.max() - yy.min() + 1) if len(yy) else 0

        small_ok = []
        for a, b in cols:
            if b - a >= 3:
                small_ok.append((a, b)); continue
            yy, xx = np.where(band[:, a:b] > 0)
            if len(yy) and yy.mean() > p['small_baseline'] * bh:
                small_ok.append((a, b))
        cols = small_ok

        merged = []
        for a, b in cols:
            if merged:
                pa, pb = merged[-1]
                if a - pb <= max(2, int(p['flat_gap_ratio'] * bh)) \
                        and seg_h(pa, pb) < p['flat_seg_ratio'] * bh \
                        and seg_h(a, b) < p['flat_seg_ratio'] * bh:
                    merged[-1] = (pa, b); continue
            merged.append((a, b))
        cols = merged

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
                        split += list(zip(edges[:-1], edges[1:])); continue
                split.append((a, b))
            cols = split

        hline_vals = sorted(st[i, cv2.CC_STAT_HEIGHT] for i in members
                            if st[i, cv2.CC_STAT_AREA] >= 4)
        Hline = float(np.percentile(hline_vals, 90)) if hline_vals else float(bh)
        Hline = max(Hline, 4.0)
        for a, b in cols:
            sub = band[:, a:b]
            groups = _v22_split_cluster(sub, Hline, p)
            for g in groups:
                gx0, gy0, gx1, gy1 = g['box']
                gm = g['mask'][gy0:gy1, gx0:gx1].copy()
                result.append(dict(
                    line=li,
                    box=(int(rx0 + a + gx0), int(ry0 + gy0),
                         int(rx0 + a + gx1), int(ry0 + gy1)),
                    canvas=make_canvas(g['mask'], policy=p),
                    _kind='dot' if g['dot'] else ('body' if g['body'] else 'piece'),
                    _mask=gm,
                ))

    result = _v22_group_divisions(result, p)
    result = _v22_reindex(result)

    # 小数点只应位于本行基线附近。行上方/下方多出来的点状碎屑（抬笔碎点、
    # 未清理的标签墨迹）不能多出 '.' 框。
    filtered = []
    for li in sorted(set(c['line'] for c in result)):
        line_cells = [c for c in result if c['line'] == li]
        solids = [c for c in line_cells if c['_kind'] != 'dot']
        if not solids:
            filtered += line_cells
            continue
        line_h = max(c['box'][3] - c['box'][1] for c in solids)
        top = min(c['box'][1] for c in solids)
        bottom = max(c['box'][3] for c in solids)
        mid = (top + bottom) / 2
        for c in line_cells:
            if c['_kind'] == 'dot':
                cy = (c['box'][1] + c['box'][3]) / 2
                if cy < mid - 0.05 * line_h or cy > bottom + 0.03 * line_h:
                    continue
            filtered.append(c)
    return _v22_reindex(filtered)


def _v22_group_divisions(cells, policy):
    """把被行带拆开的 ÷（上点 / 横线 / 下点）重新合成一个字符组。

    判据只看**相对间距**：以横线宽度为尺度，点中心到横线中心不得超过
    1.0×横线宽，两点中心距不得超过 1.8×横线宽；同时三点须在同一列范围。
    这正好对应「÷ 的上下点应该离横线近；若它是两个小数点加一个减号，
    行间/字符间距会明显更大」这一约束。行距很大时保持三个独立字符。
    """
    if len(cells) < 3:
        return cells
    used = set()
    added = []

    def dims(c):
        x0, y0, x1, y1 = c['box']
        return x1 - x0, y1 - y0

    def cxy(c):
        b = c['box']
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2

    def is_dotlike(c):
        w, h = dims(c)
        return 0.35 <= w / max(h, 1) <= 2.8

    bars = []
    for i, c in enumerate(cells):
        if c.get('_kind') == 'dot':
            continue
        w, h = dims(c)
        if w >= 1.8 * max(h, 1) and w >= 4:
            bars.append(i)

    for bi in bars:
        if bi in used:
            continue
        bar = cells[bi]
        bx0, by0, bx1, by1 = bar['box']
        bw, bh = bx1 - bx0, by1 - by0
        bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
        top_c, bot_c = [], []
        for j, c in enumerate(cells):
            if j == bi or j in used or not is_dotlike(c):
                continue
            w, h = dims(c)
            if max(w, h) > 0.45 * bw or max(w, h) < 2:
                continue
            cx, cy = cxy(c)
            if cy <= by0 and abs(cx - bcx) <= max(0.35 * bw, 0.7 * max(w, h)):
                if bcy - cy <= 1.0 * bw:
                    top_c.append((bcy - cy, j))
            elif cy >= by1 and abs(cx - bcx) <= max(0.35 * bw, 0.7 * max(w, h)):
                if cy - bcy <= 1.0 * bw:
                    bot_c.append((cy - bcy, j))
        if not top_c or not bot_c:
            continue
        top_c.sort()
        bot_c.sort()
        best = None
        for dt, ti in top_c:
            for db, bj in bot_c:
                tcy, bcy2 = cxy(cells[ti])[1], cxy(cells[bj])[1]
                if abs(bcy2 - tcy) > 1.80 * bw:
                    continue
                cost = dt + db + 0.2 * abs(cxy(cells[ti])[0] - cxy(cells[bj])[0])
                if best is None or cost < best[0]:
                    best = (cost, ti, bj)
        if best is None:
            continue
        _, ti, bj = best
        parts = [cells[ti], bar, cells[bj]]
        used.update([ti, bi, bj])
        ux0 = min(c['box'][0] for c in parts)
        uy0 = min(c['box'][1] for c in parts)
        ux1 = max(c['box'][2] for c in parts)
        uy1 = max(c['box'][3] for c in parts)
        mask = np.zeros((uy1 - uy0, ux1 - ux0), np.uint8)
        for c in parts:
            gm = c.get('_mask')
            if gm is None:
                continue
            x0, y0, x1, y1 = c['box']
            mh, mw = min(gm.shape[0], y1 - y0), min(gm.shape[1], x1 - x0)
            if mh <= 0 or mw <= 0:
                continue
            ty, tx = y0 - uy0, x0 - ux0
            mask[ty:ty + mh, tx:tx + mw] = np.maximum(
                mask[ty:ty + mh, tx:tx + mw], gm[:mh, :mw])
        added.append(dict(line=bar['line'], box=(int(ux0), int(uy0), int(ux1), int(uy1)),
                          canvas=make_canvas(mask, policy=policy),
                          _kind='divsign', _mask=mask))
    if not added:
        return cells
    return [c for i, c in enumerate(cells) if i not in used] + added


def _v22_reindex(cells):
    """按行、x 排序并把行号压成连续编号（合成除法符号后行号可能跳号）。"""
    cells = sorted(cells, key=lambda c: (c['line'], c['box'][0], c['box'][1]))
    line_map = {old: i for i, old in enumerate(sorted(set(c['line'] for c in cells)))}
    for c in cells:
        c['line'] = line_map[c['line']]
    return cells


def _v22_small_image_segment(gray, policy=None, debug=False):
    """0.22 小图增强：低分辨率整图先放大再切字，避免小数点被面积阈值/插值吞掉。

    只在图像最长边 <= 400px 且按连通域估出的字高 < 128px 时触发。先在原图
    估字高 H，放大 s=ceil(128/H) 倍（2~6 倍），用比 Otsu 更严格的阈值
    (0.55×Otsu) 分离本来只隔 1~2 个灰像素的点与数字，再走正式分割。
    返回的框会除回原图坐标，识别 canvas 仍保持放大后的细节。
    """
    wb = to_white_bg(gray)
    ink0 = ink_mask(wb)
    n, lab, st, _ = cv2.connectedComponentsWithStats((ink0 > 0).astype(np.uint8), 8)
    hs = [int(st[i, cv2.CC_STAT_HEIGHT]) for i in range(1, n)
          if st[i, cv2.CC_STAT_AREA] >= 4 and st[i, cv2.CC_STAT_HEIGHT] >= 3]
    if not hs:
        return None
    H = float(np.percentile(hs, 90))
    s = int(np.ceil(128.0 / max(H, 1.0)))
    if s < 2:
        return None
    s = min(s, 6)
    big = cv2.resize(wb, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    otsu, _ = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(1, int(otsu * 0.55))
    ink = cv2.threshold(big, thr, 255, cv2.THRESH_BINARY_INV)[1]
    cells = _segment_v22(255 - ink, policy=policy, debug=debug)
    if not cells:
        return None
    h0, w0 = gray.shape[:2]
    for c in cells:
        x0, y0, x1, y1 = c['box']
        c['box'] = (int(max(0, min(w0, int(np.floor(x0 / s))))),
                    int(max(0, min(h0, int(np.floor(y0 / s))))),
                    int(max(0, min(w0, int(np.ceil(x1 / s))))),
                    int(max(0, min(h0, int(np.ceil(y1 / s))))))
    return cells


def segment(gray: np.ndarray, policy=None, legacy=False, debug=False):
    """把整张图（可含多行、多个字符）切成字符画布。

    默认连通域组分字；小图先放大增强；legacy=True 走 0.2/0.11 旧投影分割。
    返回 list of dict: {line, box:(x0,y0,x1,y1), canvas: 32x32 float32}
    """
    if legacy:
        return _segment_legacy(gray, policy=policy, legacy=True)
    if max(gray.shape[:2]) <= 400:
        cells = _v22_small_image_segment(gray, policy=policy, debug=debug)
        if cells is not None:
            return cells
    return _segment_v22(gray, policy=policy, debug=debug)
