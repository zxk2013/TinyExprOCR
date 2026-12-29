# -*- coding: utf-8 -*-
"""字体环境自检：在项目根目录运行 python src/check_fonts.py

用于 Windows 上快速确认系统字体能被发现、能被合成训练数据使用。
"""
import os
import platform
import sys

from synth import (font_dirs, font_files, usable_fonts, split_fonts,
                   synth_dataset, render_line, RNG)

print("系统:", platform.platform())
print("Python:", sys.version.split()[0])
print("WINDIR:", os.environ.get("WINDIR") or "(未设置)")
dirs = font_dirs()
print("扫描目录:")
for d in dirs:
    print("  ", d)
files = font_files(dirs)
print("字体文件:", len(files))
try:
    fonts = usable_fonts()
    print("合格字体:", len(fonts))
    for p in fonts[:8]:
        print("   ", p)
    tr, va = split_fonts(fonts)
    print("训练/验证字体:", len(tr), "/", len(va))
    X, y = synth_dataset(2, tr, 0)
    print("合成数据自检:", X.shape, y.shape, "OK")
    im = render_line("1+2=3", tr, RNG(0))
    print("整行渲染自检:", im.shape, "OK")
    print("\n结论：字体环境正常，可以运行 finetune.py / train.py")
except RuntimeError as e:
    print("\n[失败]", e)
    sys.exit(1)
