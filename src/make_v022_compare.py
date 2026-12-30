# -*- coding: utf-8 -*-
"""生成 0.2 → 0.22 的受控对比图（README 用）。

before = 0.2 的投影分割 + assets/models/model_v0.2.onnx
after  = 0.22 的连通域分割 + models/model.onnx

用例来自 tests/test_v022.py，是对用户反馈现象的干净合成复现，不冒充用户原图。
用法：python src/make_v022_compare.py
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from demo import Recognizer  # noqa: E402
from preprocess import segment  # noqa: E402
from tests import test_v022 as t  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "assets", "screenshots")
OLD_MODEL = os.path.join(ROOT, "assets", "models", "model_v0.2.onnx")


def _font(size, bold=False):
    names = ["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for n in names:
        p = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", n)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _debug_panel(gray, cells, labels):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for c, ch in zip(cells, labels):
        x0, y0, x1, y1 = c["box"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 180, 0), 2)
        cv2.putText(vis, ch, (x0, max(14, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 220), 2)
    return Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))


def _fit(img, W, H):
    iw, ih = img.size
    s = min(W / iw, H / ih)
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    f = img.resize((nw, nh), Image.LANCZOS)
    out = Image.new("RGB", (W, H), "white")
    out.paste(f, ((W - nw) // 2, (H - nh) // 2))
    return out


def _run(im, rec, legacy):
    cells = segment(im, legacy=legacy)
    lab, _ = rec.predict_batch([c["canvas"] for c in cells])
    lines = []
    for li in sorted(set(c["line"] for c in cells)):
        lines.append("".join(ch for ch, c in zip(lab, cells) if c["line"] == li))
    return cells, lab, " | ".join(lines) if lines else "(empty)"


def _sheet(path, title, rows, old, new, footer):
    W, M, GAP, PW, PH, HH, TH = 1048, 32, 24, 480, 220, 28, 36
    f_title = _font(27, True)
    f_row = _font(19)
    f_head = _font(15, True)
    f_small = _font(14)
    heights = [TH + HH + PH + 18 for _ in rows]
    total_h = 24 + 44 + sum(heights) + 26 + 24
    img = Image.new("RGB", (W, total_h), (246, 247, 249))
    d = ImageDraw.Draw(img)
    d.text((M, 20), title, fill=(22, 26, 31), font=f_title)
    y = 74
    for (label, im), rh in zip(rows, heights):
        d.text((M, y), label, fill=(28, 34, 42), font=f_row)
        y += TH
        panels = []
        for legacy, rec, tag, col in (
            (True, old, "0.2", (96, 38, 38)),
            (False, new, "0.22", (24, 84, 50)),
        ):
            cells, lab, text = _run(im, rec, legacy)
            p = _debug_panel(im, cells, lab)
            panels.append((p, tag, text, len(cells), col))
        for k, (panel, tag, text, n, col) in enumerate(panels):
            x0 = M + k * (PW + GAP)
            d.rectangle([x0, y, x0 + PW, y + HH], fill=col)
            d.text((x0 + 10, y + 5), f"{tag}   {n} boxes   {text}",
                   fill=(245, 245, 245), font=f_head)
            fit = _fit(panel, PW, PH)
            img.paste(fit, (x0, y + HH))
            d.rectangle([x0, y + HH, x0 + PW - 1, y + HH + PH - 1],
                        outline=(205, 210, 216))
        y += HH + PH + 18
    d.text((M, y + 2), footer, fill=(95, 105, 115), font=f_small)
    img.save(path)
    print("saved", path, img.size)


def main():
    old = Recognizer(OLD_MODEL)
    new = Recognizer()
    im1, _ = t.case_dot_inside_4()
    im2, _ = t.case_dot_near_next_digit()
    im3, _ = t.case_overlapping_glyphs()
    im4, _ = t.case_broken_and_crossbar_7()
    im5, _ = t.case_gap_crossbar7()
    im6 = t.case_division_vertical(True)
    im7, _ = t.case_dot_near_next_digit()
    im7 = cv2.resize(im7, (217, 77), interpolation=cv2.INTER_AREA)
    im8 = t.case_division_vertical(False)

    rows_a = [
        ("1. Decimal inside 4's column — must still be its own '.'", im1),
        ("2. Decimal between 4 and 5 — must be framed once", im2),
        ("3. Overlapping 2 and 3 — must be two boxes", im3),
        ("4. Broken 7s across two lines — no extra '-', '1' boxes", im4),
        ("5. Cross-bar 7 with a pen gap — must stay one '7'", im5),
    ]
    rows_b = [
        ("6. Division sign — must be one '÷', not '.', '-', '.'", im6),
        ("7. Small image — decimal point must survive", im7),
        ("8. Control: genuinely far dot / minus / dot stays separate", im8),
    ]
    footer = ("Controlled reproductions (tests/test_v022.py). "
              "before = 0.2 projection segmenter + 0.2 ONNX; "
              "after = 0.22 segmenter + 0.22 ONNX.")
    _sheet(os.path.join(OUT, "v022_compare_a.png"),
           "TinyExpr 0.2 → 0.22: the five original framing issues",
           rows_a, old, new, footer)
    _sheet(os.path.join(OUT, "v022_compare_b.png"),
           "TinyExpr 0.2 → 0.22: division sign and small images",
           rows_b, old, new, footer)


if __name__ == "__main__":
    main()
