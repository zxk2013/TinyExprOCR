# -*- coding: utf-8 -*-
"""0.22 端到端评测：24 索引集 + 10x2 索引集，同口径给 0.2 做对照。

用法：
  python src/eval_v022.py                          # 0.22 分割 + models/model.onnx
  python src/eval_v022.py --legacy                 # 0.2/0.11 投影分割
  python src/eval_v022.py --model output/old.onnx  # 指定旧权重，做加权训练前后对照
  python src/eval_v022.py --out outputs/xx.json
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import DOCS, D24, DATA_DIR, MODELS  # noqa: E402
from demo import Recognizer, imread_any  # noqa: E402
from preprocess import segment  # noqa: E402


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def char_acc(pred, truth):
    n, m = len(pred), len(truth)
    d = np.zeros((n + 1, m + 1), int)
    for i in range(n + 1):
        d[i, 0] = i
    for j in range(m + 1):
        d[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (pred[i - 1] != truth[j - 1]))
    return 1 - d[n, m] / max(n, m, 1)


def eval_dataset(rec, name, rows_path, image_dir, legacy=False):
    rows = [json.loads(l) for l in open(rows_path, encoding="utf-8") if l.strip()]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r["source"], []).append(r)
    line_ok = line_n = char_sum = char_lines = image_full = 0
    cover = gt_n = cuts = 0
    dot_cut = dot_hit = div_false = 0
    bad = []
    for src, rs in by.items():
        gray = imread_any(os.path.join(image_dir, src))
        cells = segment(gray, legacy=legacy)
        labels, _ = rec.predict_batch([c["canvas"] for c in cells])
        pred = []
        for li in sorted(set(c["line"] for c in cells)):
            pred.append("".join(ch for ch, c in zip(labels, cells) if c["line"] == li))
        truth = src[:-4].split(",")
        for i in range(max(len(truth), len(pred))):
            t = truth[i] if i < len(truth) else ""
            p = pred[i] if i < len(pred) else ""
            line_n += 1
            line_ok += int(t == p)
            char_sum += char_acc(p, t)
            char_lines += 1
        image_full += int(pred == truth)
        boxes = [c["box"] for c in cells]
        gt = []
        for r in rs:
            c = r["corners"]
            gt.append((c[0][0], c[0][1], c[2][0], c[2][1],
                       os.path.basename(r["filename"]).split(",")[0]))
        for g in gt:
            gt_n += 1
            cover += int(max([iou(g[:4], b) for b in boxes] + [0]) >= 0.5)
        cuts += len(cells)
        for c in cells:
            if c.get("_kind") != "dot":
                continue
            dot_cut += 1
            b = c["box"]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            dot_hit += int(any(g[4] == "." and
                               ((g[0] - 3 <= cx <= g[2] + 3 and g[1] - 3 <= cy <= g[3] + 3)
                                or iou(b, g[:4]) >= 0.3) for g in gt))
            div_false += int(any(g[4] == "÷" and g[0] <= cx <= g[2] and
                                 g[1] <= cy <= g[3] for g in gt))
        if pred != truth:
            bad.append({"source": src, "truth": truth, "pred": pred, "cuts": len(cells)})
    return dict(
        images=len(by),
        image_full=f"{image_full}/{len(by)}",
        image_full_acc=round(image_full / max(len(by), 1), 4),
        line_full=f"{line_ok}/{line_n}",
        line_full_acc=round(line_ok / max(line_n, 1), 4),
        char_acc=round(char_sum / max(char_lines, 1), 4),
        gt_cover=round(cover / max(gt_n, 1), 4),
        cuts=int(cuts), gt_boxes=int(gt_n),
        cuts_minus_gt=int(cuts - gt_n),
        isolated_dot=dict(cut_dot_boxes=dot_cut, hit_dot_boxes=dot_hit,
                          precision=round(dot_hit / max(dot_cut, 1), 4),
                          div_false=div_false),
        bad=bad,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(MODELS, "model.onnx"))
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--out", default=os.path.join(DOCS, "eval_v022_report.json"))
    a = ap.parse_args()
    t0 = time.time()
    rec = Recognizer(a.model)
    try:
        cfg = json.load(open(os.path.join(MODELS, "model_config.json"), encoding="utf-8"))
        version = cfg.get("version", "")
    except Exception:
        version = ""
    res = dict(version=version, model=os.path.basename(a.model),
               segmentation="legacy-projection" if a.legacy else "v0.22-component",
               seconds=None,
               dataset_24=eval_dataset(rec, "24", os.path.join(D24, "index.jsonl"),
                                       D24, legacy=a.legacy),
               dataset_10x2=eval_dataset(rec, "10x2",
                                         os.path.join(DATA_DIR, "10x2", "index.jsonl"),
                                         os.path.join(DATA_DIR, "10x2"), legacy=a.legacy))
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for k in ("dataset_24", "dataset_10x2"):
        r = res[k]
        print(f"{k}: image_full={r['image_full']} line_full={r['line_full']} "
              f"char_acc={r['char_acc']:.4f} gt_cover={r['gt_cover']:.4f} "
              f"cuts={r['cuts']}/{r['gt_boxes']} dot_precision={r['isolated_dot']['precision']:.3f} "
              f"div_false={r['isolated_dot']['div_false']}")
    print("saved", a.out)


if __name__ == "__main__":
    main()
