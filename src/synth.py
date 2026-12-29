# -*- coding: utf-8 -*-
"""合成训练数据：多字体渲染 + 手写形变/手绘运算符 + 整行算式图生成。
不依赖任何外部数据集，可完全离线复现训练。
"""
import hashlib
import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from preprocess import CLASSES, make_canvas

CHARS = "".join(CLASSES)
SYMBOLS = "+-×÷=."
RNG = np.random.default_rng
FONT_EXTS = (".ttf", ".otf", ".ttc")
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_PROJECT_FONT_DIR = os.path.join(_ROOT, "assets", "fonts")


def font_dirs():
    """跨平台字体目录：由系统变量/项目位置推导，不写死任何绝对路径。

    优先级（去重后只保留存在的目录）：
      1. 项目自带 assets/fonts/
      2. 环境变量 TINYEXPR_FONT_DIRS（多目录用 os.pathsep 分隔）
      3. 平台系统字体目录（Windows: %WINDIR%\\Fonts 等）
    """
    dirs = [_PROJECT_FONT_DIR]
    dirs += [d for d in os.environ.get("TINYEXPR_FONT_DIRS", "").split(os.pathsep) if d]
    if os.name == "nt" or sys.platform.startswith("win"):
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") \
                 or os.path.join(os.environ.get("SystemDrive", "C:"), "Windows")
        dirs.append(os.path.join(windir, "Fonts"))
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(os.path.join(local, "Microsoft", "Windows", "Fonts"))
    elif sys.platform == "darwin":
        dirs += ["/Library/Fonts", "/System/Library/Fonts",
                 os.path.expanduser("~/Library/Fonts")]
    else:
        dirs += ["/usr/share/fonts", "/usr/local/share/fonts",
                 os.path.expanduser("~/.fonts"), os.path.expanduser("~/.local/share/fonts")]
    seen, out = set(), []
    for d in dirs:
        d = os.path.abspath(os.path.expanduser(d))
        if d not in seen and os.path.isdir(d):
            seen.add(d)
            out.append(d)
    return out


def font_files(dirs):
    """扫描字体文件（大小写不敏感，含 .ttc 字体集合）。"""
    paths = [p for p in os.environ.get("TINYEXPR_FONTS", "").split(os.pathsep) if p]
    for d in dirs:
        for base, _, files in os.walk(d):
            for fn in files:
                if fn.lower().endswith(FONT_EXTS):
                    paths.append(os.path.join(base, fn))
    # 兜底：目录扫描为空时，借助 matplotlib 的跨平台字体发现（训练依赖中已含）
    if not paths:
        try:
            from matplotlib import font_manager
            paths += [p for p in font_manager.findSystemFonts()
                      if p.lower().endswith(FONT_EXTS)]
        except Exception:
            pass
    return sorted(set(os.path.abspath(p) for p in paths if os.path.isfile(p)))


def _no_font_hint():
    return ("Windows 上请确认 %%WINDIR%%\\Fonts 可读；也可把 .ttf/.otf/.ttc 字体放进 %s，"
            "或用环境变量 TINYEXPR_FONT_DIRS / TINYEXPR_FONTS 指定（多值用 '%s' 分隔）。"
            % (_PROJECT_FONT_DIR, os.pathsep))


def usable_fonts(limit=260):
    """扫描系统字体，挑出能完整渲染 16 个字符且字形互不相同的字体。"""
    dirs = font_dirs()
    paths = font_files(dirs)
    if not paths:
        raise RuntimeError("未找到任何字体文件（.ttf/.otf/.ttc）。已扫描目录：\n  %s\n%s"
                           % ("\n  ".join(dirs) or "(无)", _no_font_hint()))
    if len(paths) > 900:  # 固定种子抽样，保证可复现
        idx = np.random.default_rng(2026).choice(len(paths), 900, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    good = []
    for p in paths:
        try:
            f = ImageFont.truetype(p, 42)
            sig = [hashlib.md5(bytes(f.getmask(c))).hexdigest() for c in CHARS]
            if len(set(sig)) >= 14 and all(f.getbbox(c)[2] - f.getbbox(c)[0] > 3 for c in CHARS):
                good.append(p)
        except Exception:
            pass
        if len(good) >= limit:
            break
    if not good:
        raise RuntimeError(
            "扫描到 %d 个字体文件，但没有一个能完整渲染 16 类字符"
            "（需覆盖 0-9 及 + - ×(U+00D7) ÷(U+00F7) = .）。\n%s" % (len(paths), _no_font_hint()))
    return good


def split_fonts(fonts, val_ratio=0.2):
    """按路径 md5 稳定划分训练/验证字体，验证集字体不参与训练。"""
    if not fonts:
        raise RuntimeError("字体列表为空：请先确认 usable_fonts() 能找到合格字体")
    tr, va = [], []
    for p in fonts:
        h = int(hashlib.md5(p.encode()).hexdigest(), 16) % 1000
        (va if h < val_ratio * 1000 else tr).append(p)
    return tr or fonts[:1], va or fonts[-1:]


def _geom(mask, rng):
    s = mask.shape[0]
    ang = rng.uniform(-14, 14)
    sc = rng.uniform(0.86, 1.14)
    M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, sc)
    M[0, 1] += rng.uniform(-0.16, 0.16)
    M[:, 2] += rng.uniform(-3, 3, 2)
    out = cv2.warpAffine(mask, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)
    # 弹性形变：模拟书写抖动
    if rng.random() < 0.45:
        k, alpha = 5, rng.uniform(1.5, 5.0)
        dx = cv2.resize(rng.normal(0, 1, (k, k)).astype(np.float32), (s, s)) * alpha
        dy = cv2.resize(rng.normal(0, 1, (k, k)).astype(np.float32), (s, s)) * alpha
        dx, dy = cv2.GaussianBlur(dx, (0, 0), 1.2), cv2.GaussianBlur(dy, (0, 0), 1.2)
        gx, gy = np.meshgrid(np.arange(s, dtype=np.float32), np.arange(s, dtype=np.float32))
        out = cv2.remap(out, gx + dx, gy + dy, cv2.INTER_LINEAR, borderValue=0)
    return out


def _stroke_aug(mask, rng):
    r = rng.random()
    if r < 0.18:
        mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    elif r < 0.32:
        mask = cv2.erode(mask, np.ones((2, 2), np.uint8), iterations=1)
    if rng.random() < 0.25:
        mask = cv2.GaussianBlur(mask, (3, 3), 0)
    if rng.random() < 0.30:  # 断笔
        for _ in range(int(rng.integers(1, 3))):
            x, y = rng.integers(8, 62, 2)
            mask[y:y + int(rng.integers(2, 6)), x:x + int(rng.integers(2, 6))] = 0
    if rng.random() < 0.25:  # 少量墨点噪声
        ys, xs = rng.integers(6, 66, (2, int(rng.integers(1, 8))))
        mask[ys, xs] = 255
    return np.clip(mask, 0, 255).astype(np.uint8)


def render_font_char(ch, font_path, rng, s=72):
    img = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(font_path, int(rng.integers(40, 60)))
    bb = d.textbbox((0, 0), ch, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((s - tw) / 2 - bb[0] + rng.uniform(-3, 3),
            (s - th) / 2 - bb[1] + rng.uniform(-3, 3)),
           ch, font=f, fill=255, stroke_width=int(rng.integers(0, 2)))
    return _stroke_aug(_geom(np.array(img), rng), rng)


def draw_hand_symbol(ch, rng, s=72, augment=True):
    """手绘风格运算符（带抖动的线段/圆点），覆盖真实手写算式的笔画形态。
    augment=False 时不做断笔/擦除（用于生成整行示例图，避免破坏分割投影）。
    """
    img = np.zeros((s, s), np.uint8)
    c, spread = s // 2, rng.uniform(15, 23)
    lw = int(rng.integers(3, 5))

    def line(p1, p2):
        n, pts = 5, []
        tx, ty = np.linspace(p1[0], p2[0], n), np.linspace(p1[1], p2[1], n)
        for x, y in zip(tx, ty):
            # x 方向保持单调，只在垂直方向抖动，保证笔画投影连续
            if abs(p2[0] - p1[0]) < 2:
                pts.append([int(x + rng.normal(0, 0.6)), int(y)])
            else:
                pts.append([int(x), int(y + rng.normal(0, 1.2))])
        cv2.polylines(img, [np.array(pts, np.int32)], False, 255, lw, cv2.LINE_AA)

    def bar(y, half=None):
        half = half or spread
        line((c - half, y + rng.uniform(-1.5, 1.5)), (c + half, y + rng.uniform(-1.5, 1.5)))

    if ch == "+":
        bar(c); line((c, c - spread), (c, c + spread))
    elif ch == "-":
        bar(c, spread * 0.9)
    elif ch == "=":
        gap = rng.uniform(6, 9); bar(c - gap); bar(c + gap)
    elif ch == "×":
        line((c - spread * .8, c - spread * .8), (c + spread * .8, c + spread * .8))
        line((c - spread * .8, c + spread * .8), (c + spread * .8, c - spread * .8))
    elif ch == "÷":
        bar(c)
        for dy in (-rng.uniform(11, 15), rng.uniform(11, 15)):
            cv2.circle(img, (int(c + rng.normal(0, 1.5)), int(c + dy)),
                       int(rng.integers(2, 4)), 255, -1, cv2.LINE_AA)
    elif ch == ".":
        # 小数点：实心小墨点，覆盖圆点/椭圆/短横/带小尾巴的逗号形
        r = int(rng.integers(2, 6))
        px, py = int(c + rng.normal(0, 2)), int(c + rng.uniform(9, 15))
        kind = rng.integers(0, 4)
        if kind == 0:
            cv2.circle(img, (px, py), r, 255, -1, cv2.LINE_AA)
        elif kind == 1:
            cv2.ellipse(img, (px, py), (r + int(rng.integers(0, 3)), r),
                        0, 0, 360, 255, -1, cv2.LINE_AA)
        elif kind == 2:
            cv2.rectangle(img, (px - r, py - max(1, r // 2)),
                          (px + r, py + max(1, r // 2)), 255, -1)
        else:
            cv2.circle(img, (px, py), r, 255, -1, cv2.LINE_AA)
            cv2.line(img, (px, py), (px + int(rng.integers(-2, 2)), py + r + 2),
                     255, max(1, r - 1), cv2.LINE_AA)
    if not augment:
        return img
    warped = _geom(img, rng)
    if ch == ".":
        # 小数点墨迹极小，禁用断笔/椒盐（否则会被整块抹掉造成脏标签），只做粗细扰动
        r = rng.random()
        if r < 0.25:
            warped = cv2.dilate(warped, np.ones((2, 2), np.uint8), iterations=1)
        elif r < 0.40:
            warped = cv2.GaussianBlur(warped, (3, 3), 0)
        return warped
    return _stroke_aug(warped, rng)


def draw_crossbar_7(font_path, rng, s=72):
    """0.2：欧陆式「带横线的 7」变体。

    24.zip 主图里出现的 7 在竖撇中部多一横，原训练池（系统字体 + 手绘运算符）
    没有这种写法，会被识别成 1/2/-。这里在字体 7 上叠一条抖动横线，
    复用与正式渲染相同的几何/笔画增强，作为第 17 类形态而非新类别。
    """
    img = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(font_path, int(rng.integers(40, 60)))
    bb = d.textbbox((0, 0), "7", font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = (s - tw) / 2 - bb[0], (s - th) / 2 - bb[1]
    d.text((px, py), "7", font=f, fill=255, stroke_width=int(rng.integers(0, 2)))
    base = np.array(img)
    # 横线穿过竖撇中下部，长度随字形宽度变化，端点带轻微抖动
    cy = int(py + th * rng.uniform(0.48, 0.68))
    half = tw * rng.uniform(0.34, 0.52)
    x0, x1 = int(px + tw / 2 - half), int(px + tw / 2 + half)
    pts = [[int(x), int(cy + rng.normal(0, 1.0))]
           for x in np.linspace(x0, x1, 6)]
    cv2.polylines(base, [np.array(pts, np.int32)], False, 255,
                  int(rng.integers(3, 5)), cv2.LINE_AA)
    return _stroke_aug(_geom(base, rng), rng)


def synth_char(ch, fonts, rng, hand_prob=0.35, crossbar7_prob=0.30):
    if not fonts:
        raise RuntimeError("字体列表为空，无法合成字符。%s" % _no_font_hint())
    if ch in SYMBOLS and rng.random() < hand_prob:
        mask = draw_hand_symbol(ch, rng)
    elif ch == '7' and rng.random() < crossbar7_prob:
        mask = draw_crossbar_7(str(rng.choice(fonts)), rng)
    else:
        mask = render_font_char(ch, str(rng.choice(fonts)), rng)
    x = make_canvas(mask)
    # 分割误差模拟：随机平移 ±1 px、整体墨色深浅
    dx, dy = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
    x = np.roll(np.roll(x, dy, axis=0), dx, axis=1)
    if dy > 0: x[:dy] = 0
    if dy < 0: x[dy:] = 0
    if dx > 0: x[:, :dx] = 0
    if dx < 0: x[:, dx:] = 0
    return (x * rng.uniform(0.8, 1.0)).astype(np.float32)


def synth_dataset(n_per_class, fonts, seed, hand_prob=0.35):
    rng = RNG(seed)
    X = np.zeros((n_per_class * len(CLASSES), 1, 32, 32), np.float32)
    y = np.zeros(n_per_class * len(CLASSES), np.int64)
    for ci, ch in enumerate(CLASSES):
        for k in range(n_per_class):
            X[ci * n_per_class + k, 0] = synth_char(ch, fonts, rng, hand_prob)
            y[ci * n_per_class + k] = ci
    order = rng.permutation(len(y))
    return X[order], y[order]


def render_glyph_clean(ch, font_path, rng, s=72):
    """示例图用：接近真实工整书写的轻量渲染（训练数据仍用强增强）。"""
    img = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(font_path, int(rng.integers(42, 54)))
    bb = d.textbbox((0, 0), ch, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((s - tw) / 2 - bb[0], (s - th) / 2 - bb[1]), ch, font=f, fill=255)
    arr = np.array(img)
    M = cv2.getRotationMatrix2D((s / 2, s / 2), rng.uniform(-5, 5), 1.0)
    arr = cv2.warpAffine(arr, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=0)
    if rng.random() < 0.3:
        arr = cv2.dilate(arr, np.ones((2, 2), np.uint8))
    return arr


def render_line(text, fonts, rng, height=48, noise=4):
    """渲染一整行算式（白底黑字灰度图），用于示例图与端到端测试。
    所有字符共用同一缩放系数（按字体 em 尺寸），避免 '-'/'=' 这类扁字符被拉成巨宽。
    """
    S = 72
    sc = height / 48.0
    size = int(round(S * sc))
    glyphs = []
    for ch in text:
        m = draw_hand_symbol(ch, rng, augment=False) if (ch in SYMBOLS and rng.random() < 0.3) \
            else render_glyph_clean(ch, str(rng.choice(fonts)), rng)
        g = cv2.resize(m, (size, size), interpolation=cv2.INTER_LINEAR)
        # 细笔画（尤其某些字体的 '-'）插值后墨色过淡会被 Otsu 漏掉，统一加深
        g = np.where(g > 40, 255, 0).astype(np.uint8)
        glyphs.append(g)
    if not glyphs:
        return np.full((80, 200), 255, np.uint8)
    step = int(round(size * rng.uniform(0.74, 0.84)))
    W = step * (len(glyphs) - 1) + size + 40
    H = size + 40
    ink = np.zeros((H, W), np.uint8)
    for i, g in enumerate(glyphs):
        x = 20 + i * step
        y = 20 + int(rng.integers(-3, 4))
        ink[y:y + g.shape[0], x:x + g.shape[1]] = np.maximum(
            ink[y:y + g.shape[0], x:x + g.shape[1]], g)
    gray = 255 - ink
    if noise > 0:
        gray = np.clip(gray.astype(np.float32) + rng.normal(0, noise, gray.shape), 0, 255)
    return gray.astype(np.uint8)
