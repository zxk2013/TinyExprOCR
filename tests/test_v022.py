# -*- coding: utf-8 -*-
"""0.22 回归测试：用户反馈的切框/除号/小图问题，用干净合成图逐项锁定。"""
import json
import os
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from demo import Recognizer  # noqa: E402
from preprocess import segment  # noqa: E402


def canvas(w=620, h=220):
    return np.full((h, w), 255, np.uint8)


def stroke(im, pts, width=11):
    cv2.polylines(im, [np.array(pts, np.int32)], False, 0, width, cv2.LINE_AA)
    for p in (pts[0], pts[-1]):
        cv2.circle(im, tuple(p), width // 2, 0, -1, cv2.LINE_AA)


def dot(im, cx, cy, r=6):
    cv2.circle(im, (cx, cy), r, 0, -1, cv2.LINE_AA)


def draw_1(im, x, y):
    stroke(im, [(x + 25, y + 10), (x + 15, y + 160)])


def draw_2(im, x, y):
    stroke(im, [(x + 10, y + 20), (x + 55, y + 10), (x + 75, y + 45),
                (x + 15, y + 115), (x + 90, y + 160)])


def draw_3(im, x, y):
    stroke(im, [(x + 15, y + 10), (x + 65, y + 10), (x + 35, y + 70),
                (x + 70, y + 105), (x + 60, y + 155), (x + 10, y + 168)])


def draw_4(im, x, y):
    stroke(im, [(x + 45, y), (x + 5, y + 90), (x + 95, y + 95)])
    stroke(im, [(x + 70, y + 20), (x + 65, y + 170)])


def draw_5(im, x, y):
    stroke(im, [(x + 20, y + 5), (x + 20, y + 70), (x + 65, y + 60),
                (x + 85, y + 95), (x + 75, y + 145), (x + 35, y + 160),
                (x + 5, y + 145)])


def draw_6(im, x, y):
    stroke(im, [(x + 70, y + 5), (x + 30, y + 55), (x + 10, y + 110),
                (x + 25, y + 165), (x + 65, y + 155), (x + 75, y + 110),
                (x + 45, y + 80), (x + 15, y + 110)])


def draw_7(im, x, y, cross=False, gap=0):
    if gap:
        stroke(im, [(x, y), (x + 70, y)])
        stroke(im, [(x + 65, y + 12 + gap), (x + 20, y + 170)])
    else:
        stroke(im, [(x, y), (x + 70, y), (x + 20, y + 170)])
    if cross:
        stroke(im, [(x + 25, y + 95), (x + 95, y + 105)])


def draw_9(im, x, y):
    stroke(im, [(x + 65, y + 20), (x + 35, y + 10), (x + 10, y + 40),
                (x + 25, y + 70), (x + 55, y + 65), (x + 65, y + 25)])
    stroke(im, [(x + 65, y + 40), (x + 55, y + 160)])


def draw_plus(im, x, y):
    stroke(im, [(x, y), (x + 65, y)], 11)
    stroke(im, [(x + 35, y - 30), (x + 35, y + 40)], 11)


def case_dot_inside_4():
    im = canvas()
    draw_3(im, 20, 20)
    dot(im, 105, 155)
    draw_4(im, 150, 10)
    dot(im, 180, 165)          # 4 左下方，落在 4 的列范围内
    draw_5(im, 270, 20)
    dot(im, 370, 160)
    draw_6(im, 410, 30)
    return im, "3.4.5.6"


def case_dot_near_next_digit():
    im = canvas(600, 220)
    draw_3(im, 20, 20)
    dot(im, 105, 155)
    draw_4(im, 150, 10)
    dot(im, 230, 160)          # 紧挨下一个数字，但只能有一个点框
    draw_5(im, 285, 20)
    draw_plus(im, 430, 80)
    return im, "3.4.5+"


def case_overlapping_glyphs():
    # The two glyphs have distinct connected components, but their x-ranges
    # overlap. Projection-based 0.2 joins them into one box and reads "8".
    im = canvas(300, 220)
    draw_2(im, 20, 15)
    draw_3(im, 90, 25)
    return im, "23"


def case_broken_and_crossbar_7():
    im = np.full((410, 900), 255, np.uint8)
    draw_1(im, 30, 10)
    draw_4(im, 100, 15)
    draw_2(im, 205, 20)
    draw_plus(im, 330, 55)
    draw_7(im, 420, 15, cross=True)
    stroke(im, [(505, 65), (555, 65)], 11)
    draw_7(im, 585, 15, cross=True)
    stroke(im, [(675, 65), (725, 65)], 11)
    draw_6(im, 745, 20)
    draw_5(im, 60, 205)
    draw_6(im, 155, 200)
    draw_7(im, 260, 195, gap=4)
    stroke(im, [(350, 260), (395, 260)], 11)
    return im, ["142+7-7-6", "567-"]


def case_crossbar7():
    im = canvas(220, 170)
    draw_7(im, 40, 15, cross=True)
    return im, "7"


def case_gap_crossbar7():
    im = canvas(240, 180)
    draw_7(im, 40, 20, cross=True, gap=4)
    return im, "7"


def case_division_and_equals():
    im = np.full((220, 520), 255, np.uint8)
    draw_6(im, 20, 20)
    cv2.line(im, (110, 95), (160, 95), 0, 10, cv2.LINE_AA)
    cv2.circle(im, (135, 60), 6, 0, -1, cv2.LINE_AA)
    cv2.circle(im, (135, 130), 6, 0, -1, cv2.LINE_AA)
    draw_2(im, 180, 20)
    cv2.line(im, (300, 80), (360, 80), 0, 10, cv2.LINE_AA)
    cv2.line(im, (300, 110), (360, 110), 0, 10, cv2.LINE_AA)
    draw_3(im, 390, 20)
    return im, "6÷2=3"


def case_division_vertical(close=True):
    if close:
        im = np.full((200, 200), 255, np.uint8)
        bx, by, bw, gap = 100, 100, 60, 24
    else:
        im = np.full((360, 240), 255, np.uint8)
        bx, by, bw, gap = 120, 180, 50, 100
    cv2.line(im, (bx - bw // 2, by), (bx + bw // 2, by), 0, 8, cv2.LINE_AA)
    cv2.circle(im, (bx, by - gap), 7, 0, -1, cv2.LINE_AA)
    cv2.circle(im, (bx, by + gap), 7, 0, -1, cv2.LINE_AA)
    return im


class TestV022(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = Recognizer()

    def lines(self, im):
        return self.rec.recognize(im)["lines"]

    def test_version_is_022(self):
        with open(os.path.join(ROOT, "models", "model_config.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f).get("version"), "0.22")

    def test_dot_inside_digit_column_is_not_missed(self):
        im, want = case_dot_inside_4()
        cells = segment(im)
        self.assertEqual(len(cells), 7)
        self.assertEqual(self.lines(im), [want])

    def test_dot_near_neighbour_is_only_framed_once(self):
        im, want = case_dot_near_next_digit()
        cells = segment(im)
        dots = [c for c in cells if self.rec.predict_batch([c["canvas"]])[0][0] == "."]
        self.assertEqual(len(dots), 2)       # 两个真正的小数点，不多框
        dots.sort(key=lambda c: c["box"][0])
        # 不能有同一位置被两个框重复覆盖
        self.assertGreater(dots[1]["box"][0] - dots[0]["box"][2], 20)
        self.assertEqual(self.lines(im), [want])

    def test_overlapping_neighbouring_glyphs_are_split(self):
        im, want = case_overlapping_glyphs()
        cells = segment(im)
        self.assertEqual(len(cells), 2)
        self.assertEqual(self.lines(im), [want])

    def test_broken_parts_follow_their_glyph_and_lines_stay(self):
        im, want = case_broken_and_crossbar_7()
        cells = segment(im)
        self.assertEqual(len(cells), 13)
        self.assertEqual(self.lines(im), want)

    def test_crossbar_7_is_one_character(self):
        for fn in (case_crossbar7, case_gap_crossbar7):
            im, want = fn()
            cells = segment(im)
            self.assertEqual(len(cells), 1)
            self.assertEqual(self.lines(im), [want])

    def test_division_and_equals_stay_whole(self):
        im, want = case_division_and_equals()
        cells = segment(im)
        self.assertEqual(len(cells), 5)
        self.assertEqual(self.lines(im), [want])

    def test_division_close_dots_are_one_character(self):
        im = case_division_vertical(close=True)
        cells = segment(im)
        self.assertEqual(len(cells), 1)
        self.assertEqual(self.lines(im), ["÷"])

    def test_division_far_dots_stay_separate(self):
        # A real two-dots-plus-minus layout has large vertical spacing and must
        # NOT be forced into one division sign.
        im = case_division_vertical(close=False)
        cells = segment(im)
        self.assertEqual(len(cells), 3)
        self.assertNotEqual(self.lines(im), ["÷"])

    def test_small_image_keeps_decimal_point(self):
        im, _ = case_dot_near_next_digit()
        small = cv2.resize(im, (217, 77), interpolation=cv2.INTER_AREA)
        self.assertEqual(self.lines(small), ["3.4.5+"])

    def test_legacy_path_still_available(self):
        im, _ = case_crossbar7()
        self.assertGreaterEqual(len(segment(im, legacy=True)), 1)


if __name__ == "__main__":
    unittest.main()
