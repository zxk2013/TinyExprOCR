# -*- coding: utf-8 -*-
"""部署识别 Demo（纯 CPU，onnxruntime 推理）
用法：
    python demo.py 图片.png                     # 识别单张/多张图（可含多行、多个字符）
    python demo.py --dir ./samples             # 识别整个目录
    python demo.py 图片.png --debug            # 额外输出分割框可视化 *_debug.png
    python demo.py 图片.png --calc             # 顺便计算算式结果（×÷ 自动转 */）
    python demo.py 图片.png --model model.onnx # 指定权重
依赖：pip install numpy opencv-python onnxruntime
"""
import argparse
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import CLASSES, segment  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))



from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data

def imread_any(path):
    data = np.fromfile(path, dtype=np.uint8)  # 兼容中文路径
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"无法读取图片: {path}")
    return img


class Recognizer:
    """加载 ONNX 权重，对整图做「分割 -> 逐字符分类 -> 拼接」。"""

    def __init__(self, onnx_path=None):
        import onnxruntime as ort
        self.onnx_path = onnx_path or os.path.join(MODELS, "model.onnx")
        cm = os.path.join(MODELS, "class_map.json")
        if os.path.exists(cm):
            with open(cm, encoding="utf-8") as f:
                self.classes = json.load(f)["classes"]
        else:
            self.classes = CLASSES
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
        self.sess = ort.InferenceSession(
            self.onnx_path, opts, providers=["CPUExecutionProvider"])
        self.iname = self.sess.get_inputs()[0].name

    def predict_batch(self, canvases):
        """canvases: list of 32×32 float32 -> (labels, confidences)"""
        if not canvases:
            return [], []
        x = np.stack(canvases)[:, None].astype(np.float32)
        logits = self.sess.run(None, {self.iname: x})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob = e / e.sum(axis=1, keepdims=True)
        idx = prob.argmax(axis=1)
        return [self.classes[i] for i in idx], prob.max(axis=1).tolist()

    def recognize(self, gray):
        cells = segment(gray)
        labels, confs = self.predict_batch([c["canvas"] for c in cells])
        lines, cur = [], []
        for cell, ch, cf in zip(cells, labels, confs):
            if cur and cell["line"] != cur[-1]["line"]:
                lines.append(cur)
                cur = []
            cur.append({"char": ch, "conf": float(cf), "box": cell["box"],
                        "line": cell["line"]})
        if cur:
            lines.append(cur)
        return {"lines": ["".join(c["char"] for c in ln) for ln in lines],
                "chars": [c for ln in lines for c in ln],
                "text": "\n".join("".join(c["char"] for c in ln) for ln in lines)}


def _fmt_decimal(v):
    """把 Decimal 结果规整成人类可读的最短十进制表示。

    Decimal 精确计算不会产生 0.30000000000000004 这类二进制浮点尾数；
    除法等无限小数则限制到 10 位小数并去掉尾部零。
    """
    from decimal import Decimal
    if v == v.to_integral_value():
        return int(v)
    q = v.normalize()
    # 量化到 10 位小数（significant 由 prec 保证），再去尾零
    if abs(q.as_tuple().exponent) > 10:
        q = v.quantize(Decimal("1e-10")).normalize()
    return q


def eval_expr(text):
    """计算等号左侧；只接受白名单字符，避免任意代码执行。
    返回 (结果, 与等号右侧是否一致)；没有可计算内容时结果为 None。

    用 decimal.Decimal 而非原生 float：字面量先转成 Decimal 再 eval，
    避免 0.1+0.2 被算成 0.30000000000000004 直接显示给用户。
    """
    from decimal import Decimal, localcontext
    parts = text.split("=")
    s = parts[0].replace("×", "*").replace("÷", "/").rstrip("+-*/ ")
    if not s or not re.fullmatch(r"[0-9+\-*/(). ]+", s):
        return None, None
    # 白名单校验（上面）之后再包装数字字面量；eval 环境只暴露 Decimal
    wrapped = re.sub(r"(?<![\w.])(?:\d+(?:\.\d*)?|\.\d+)",
                     lambda m: "Decimal('%s')" % m.group(), s)
    try:
        with localcontext() as ctx:
            ctx.prec = 28
            v = eval(compile(wrapped, "<expr>", "eval"),
                     {"__builtins__": {}, "Decimal": Decimal}, {})
        if not isinstance(v, Decimal):
            return None, None
        v = _fmt_decimal(v)
    except Exception:
        return None, None
    check = None
    if len(parts) > 1 and parts[1]:
        try:
            import math
            check = math.isclose(float(parts[1]), float(v), rel_tol=1e-9, abs_tol=1e-9)
        except (ValueError, TypeError):
            pass
    return v, check


def debug_draw(gray, chars, save_path):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for c in chars:
        x0, y0, x1, y1 = c["box"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 180, 0), 2)
        cv2.putText(vis, c["char"], (x0, max(14, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
    cv2.imencode(".png", vis)[1].tofile(save_path)


def main():
    ap = argparse.ArgumentParser(description="数字/运算符多字符识别 Demo（CPU）")
    ap.add_argument("images", nargs="*", help="图片路径")
    ap.add_argument("--dir", help="识别目录下所有图片")
    ap.add_argument("--model", help="指定 model.onnx 路径")
    ap.add_argument("--debug", action="store_true", help="保存分割可视化")
    ap.add_argument("--calc", action="store_true", help="尝试计算算式结果")
    ap.add_argument("--verbose", action="store_true", help="打印每个字符置信度")
    args = ap.parse_args()

    paths = list(args.images)
    if args.dir:
        for fn in sorted(os.listdir(args.dir)):
            if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                paths.append(os.path.join(args.dir, fn))
    if not paths:
        ap.print_help()
        return

    rec = Recognizer(args.model)
    try:
        with open(os.path.join(MODELS, "model_config.json"), encoding="utf-8") as f:
            ver = json.load(f).get("version", "")
    except Exception:
        ver = ""
    print(f"模型: {rec.onnx_path} | 版本: {('v' + ver) if ver else '未标注'} | 类别: {''.join(rec.classes)} | CPU 推理")
    for p in paths:
        try:
            gray = imread_any(p)
            out = rec.recognize(gray)
        except Exception as e:
            print(f"\n[{p}] 失败: {e}")
            continue
        print(f"\n[{p}]  {gray.shape[1]}×{gray.shape[0]}")
        print("  识别: " + (out["text"] or "(未检测到字符)"))
        if args.verbose:
            print("  明细: " + " ".join(f"{c['char']}({c['conf']:.2f})" for c in out["chars"]))
        if args.calc:
            for ln in out["lines"]:
                v, chk = eval_expr(ln)
                if v is not None:
                    tail = "" if chk is None else ("  ✓等号右侧正确" if chk else "  ✗等号右侧不符")
                    print(f"  计算: {ln.split('=')[0]} = {v}{tail}")
        if args.debug:
            dp = os.path.splitext(p)[0] + "_debug.png"
            debug_draw(gray, out["chars"], dp)
            print(f"  分割图: {dp}")


if __name__ == "__main__":
    main()
