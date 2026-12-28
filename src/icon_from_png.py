# -*- coding: utf-8 -*-
"""把用户提供的双色波浪 PNG 描摹成可缩放的简约 SVG 图标。

自有素材（原始双色波浪 PNG，通过 --src 指定；默认 assets/two-color-wave-400x400.png），
无外部字体/依赖；两种主色各自取轮廓，Catmull-Rom 转三次贝塞尔平滑，
生成纯 path 的 SVG，替换原 TinyExpr.svg。
"""
import cv2, numpy as np, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "assets")
SRC = os.path.join(ASSETS, "two-color-wave-400x400.png")
OUT = os.path.join(ASSETS, "TinyExpr.svg")
TEAL = '#00A8C0'
NAVY = '#082050'


def contours_of(rgb, alpha, target, tol=70):
    d = np.abs(rgb.astype(int) - np.array(target)).sum(2)
    mask = ((d < tol) & (alpha > 180)).astype(np.uint8) * 255
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c for c in cs if cv2.contourArea(c) > 60]


def simplify(c, eps=1.1):
    a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
    return a


def catmull_path(pts, closed=True):
    """Catmull-Rom -> 三次贝塞尔，返回 d 字符串。"""
    n = len(pts)
    if n < 3: return ''
    P = [pts[i % n] if closed else pts[min(max(i, 0), n-1)] for i in range(-1, n + (2 if closed else 1))]
    out = ['M %.2f %.2f' % (pts[0][0], pts[0][1])]
    count = n if closed else n - 1
    for i in range(count):
        p0, p1, p2, p3 = P[i], P[i+1], P[i+2], P[i+3]
        c1 = p1 + (p2 - p0) / 6.0
        c2 = p2 - (p3 - p1) / 6.0
        out.append('C %.2f %.2f %.2f %.2f %.2f %.2f' %
                   (c1[0], c1[1], c2[0], c2[1], p2[0], p2[1]))
    if closed: out.append('Z')
    return ' '.join(out)


def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--src", default=SRC)
    a=ap.parse_args(); SRC=a.src
    im = cv2.imread(SRC, cv2.IMREAD_UNCHANGED)
    b, g, r, a = cv2.split(im)
    rgb = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB)
    teal = contours_of(rgb, a, (0, 168, 192))
    navy = contours_of(rgb, a, (8, 32, 80))
    print('青色轮廓', len(teal), '深蓝轮廓', len(navy))
    paths = []
    for c in navy:
        pts = simplify(c, 1.0)
        print('  深蓝', cv2.boundingRect(c), '点数', len(pts))
        paths.append((NAVY, catmull_path(pts)))
    for c in teal:
        pts = simplify(c, 1.0)
        print('  青色', cv2.boundingRect(c), '点数', len(pts))
        paths.append((TEAL, catmull_path(pts)))
    # 深蓝十字在 PNG 里被青色波浪遮挡，描摹出的 4 段轮廓会带缺口与尖角；
    # 按实测 bbox 还原成两条圆角粗线（中心 x=200 / y=200，线宽 8，端点半径 4），
    # 再让青色波浪覆盖其上，与原图图层顺序一致。
    axes = ('  <rect x="56" y="196" width="288" height="8" rx="4" fill="%s"/>\n'
            '  <rect x="196" y="56" width="8" height="288" rx="4" fill="%s"/>' % (NAVY, NAVY))
    waves = '\n'.join('  <path d="%s" fill="%s"/>' % (d, col)
                      for col, d in paths if col == TEAL)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" '
           'width="400" height="400" role="img" aria-label="TinyExpr icon">\n'
           '  <title>TinyExpr</title>\n'
           '  <desc>双色波浪穿过深蓝十字坐标轴</desc>\n'
           + axes + '\n' + waves + '\n</svg>\n')
    open(OUT, 'w', encoding='utf-8').write(svg)
    print('写出', OUT, len(svg), '字节,', len(paths), '条 path')


if __name__ == '__main__': main()
