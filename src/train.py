# -*- coding: utf-8 -*-
"""离线训练 + 导出全部部署文件。
用法：python train.py [--epochs 12] [--n-per-class 2200]
产出：model.pt / model.onnx / model_scripted.pt / class_map.json /
      model_config.json / train_report.json / train_curve.png / samples/*
训练依赖：pip install torch onnx onnxruntime opencv-python pillow numpy matplotlib
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import CharCNN  # noqa: E402
from preprocess import CLASSES, IMG_SIZE, NUM_CLASSES  # noqa: E402
from synth import usable_fonts, split_fonts, synth_dataset, render_line, RNG  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

torch.set_num_threads(min(3, os.cpu_count() or 2))

SAMPLE_TEXTS = ["12+34=46", "7×8=56", "9-3=6", "84÷4=21", "1+2×3=7",
                "305-27=278", "6÷2+5=8", "45+67=", "9×9=81", "10÷5-1=1",
                "3+4-5×2", "2026=2026",
                "1.5+2.5=4", "3.14×2=6.28", "0.5÷2=0.25"]


def online_aug(x):
    """小批量在线增强：平移 ±1px、墨色深浅、轻微椒盐。"""
    if np.random.rand() < 0.6:
        dx, dy = np.random.randint(-1, 2, 2)
        x = torch.roll(x, (dy, dx), dims=(3, 2))
    if np.random.rand() < 0.4:
        x = x * np.random.uniform(0.75, 1.05)
    if np.random.rand() < 0.1:
        m = (torch.rand_like(x) < 0.01).float() * np.random.uniform(0, 0.3)
        x = torch.clamp(x + m, 0, 1)
    return x


def accuracy(model, X, y, bs=512):
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for i in range(0, len(y), bs):
            pred = model(X[i:i + bs]).argmax(1)
            correct += (pred == y[i:i + bs]).sum().item()
            n += len(pred)
    return correct / n


def per_class_acc(model, X, y, bs=512):
    model.eval()
    ok = np.zeros(NUM_CLASSES, int); tot = np.zeros(NUM_CLASSES, int)
    with torch.no_grad():
        for i in range(0, len(y), bs):
            p = model(X[i:i + bs]).argmax(1).numpy()
            t = y[i:i + bs].numpy()
            for c in range(NUM_CLASSES):
                m = t == c
                tot[c] += m.sum(); ok[c] += (p[m] == c).sum()
    return {CLASSES[c]: round(float(ok[c] / max(tot[c], 1)), 4) for c in range(NUM_CLASSES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-per-class", type=int, default=2200)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    print("扫描可用字体 ...", flush=True)
    fonts = usable_fonts()
    ftr, fva = split_fonts(fonts)
    print(f"字体: 共 {len(fonts)}，训练 {len(ftr)}，验证(未见字体) {len(fva)}", flush=True)

    print("合成数据集 ...", flush=True)
    Xtr, ytr = synth_dataset(args.n_per_class, ftr, args.seed)
    Xva, yva = synth_dataset(max(250, args.n_per_class // 6), fva, args.seed + 9999)
    X = torch.from_numpy(Xtr); Y = torch.from_numpy(ytr)
    XV = torch.from_numpy(Xva); YV = torch.from_numpy(yva)
    print(f"训练 {len(Y)} 张 / 验证 {len(YV)} 张 ({(time.time()-t0):.1f}s)", flush=True)

    model = CharCNN(NUM_CLASSES)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=5e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    curve, best, best_state = [], 0.0, None

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Y)); tot = 0.0
        for i in range(0, len(Y), args.batch):
            idx = perm[i:i + args.batch]
            xb = online_aug(X[idx])
            loss = crit(model(xb), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        va = accuracy(model, XV, YV)
        curve.append({"epoch": ep, "loss": round(tot / len(Y), 4), "val_acc": round(va, 4)})
        if va > best:
            best, best_state = va, copy.deepcopy(model.state_dict())
        print(f"epoch {ep:2d}/{args.epochs}  loss {tot/len(Y):.4f}  val_acc {va:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    pca = per_class_acc(model, XV, YV)
    print(f"最佳验证准确率: {best:.4f}  参数量: {nparam:,}", flush=True)

    # ---------- 导出权重 ----------
    torch.save(model.state_dict(), os.path.join(MODELS, "model.pt"))
    torch.save(model, os.path.join(MODELS, "model_full.pt"))  # 含结构，配合 model.py 直接加载
    dummy = torch.zeros(1, 1, IMG_SIZE, IMG_SIZE)
    onnx_path = os.path.join(MODELS, "model.onnx")
    torch.onnx.export(model, dummy, onnx_path, input_names=["input"],
                      output_names=["logits"], opset_version=13, dynamo=False,
                      do_constant_folding=True,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    with open(os.path.join(MODELS, "class_map.json"), "w", encoding="utf-8") as f:
        json.dump({"classes": CLASSES, "num_classes": NUM_CLASSES,
                   "note": "索引 = logits 下标；0-9 为数字，10-15 依次为 + - × ÷ = .（小数点）"},
                  f, ensure_ascii=False, indent=2)
    config = {"model": "CharCNN", "input": "1×32×32 灰度，墨迹=1.0，背景=0.0",
              "img_size": IMG_SIZE, "num_classes": NUM_CLASSES,
              "classes": CLASSES, "weight_pt": "model.pt", "weight_full_pt": "model_full.pt",
              "weight_onnx": "model.onnx",
              "inference": "onnxruntime CPUExecutionProvider（demo.py 默认）",
              "preprocess": "preprocess.py: ink_mask -> segment -> make_canvas",
              "val_acc": best, "params": nparam}
    with open(os.path.join(MODELS, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # ONNX 与 PyTorch 一致性
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    xt = XV[:16].numpy()
    a = sess.run(None, {"input": xt})[0]
    with torch.no_grad():
        b = model(XV[:16]).numpy()
    maxdiff = float(np.abs(a - b).max())

    # ---------- 生成示例图 + 端到端评估（直接调用交付的 demo） ----------
    from demo import Recognizer
    rec = Recognizer(onnx_path)
    rng = RNG(20261227)
    sdir = os.path.join(DATA_DIR, "samples")
    os.makedirs(sdir, exist_ok=True)
    e2e = []
    for i, text in enumerate(SAMPLE_TEXTS):
        gray = render_line(text, fva, rng, height=int(rng.integers(38, 56)))
        trans = {"+": "p", "-": "m", "×": "x", "÷": "d", "=": "e", ".": "dot"}
        safe = "".join(c if c.isalnum() else trans[c] for c in text)
        path = os.path.join(sdir, f"{i:02d}_{safe}.png")
        import cv2
        cv2.imencode(".png", gray)[1].tofile(path)
        out = rec.recognize(gray)
        e2e.append({"file": os.path.basename(path), "truth": text,
                    "pred": out["text"], "avg_conf": round(float(
                        np.mean([c["conf"] for c in out["chars"]])) if out["chars"] else 0, 4),
                    "match": out["text"].replace("\n", "") == text})
        # 真值标签单独保存
    with open(os.path.join(sdir, "labels.txt"), "w", encoding="utf-8") as f:
        for e in e2e:
            f.write(f"{e['file']}\t{e['truth']}\n")
    line_acc = float(np.mean([e["match"] for e in e2e]))
    print(f"端到端整行准确率: {line_acc:.3f} | ONNX/PyTorch 最大误差: {maxdiff:.2e}", flush=True)

    report = {"seed": args.seed, "epochs": args.epochs,
              "samples_per_class": args.n_per_class,
              "train_samples": int(len(Y)), "val_samples": int(len(YV)),
              "fonts_total": len(fonts), "fonts_train": len(ftr), "fonts_val": len(fva),
              "params": nparam, "best_val_acc": round(best, 4),
              "per_class_val_acc": pca, "curve": curve,
              "onnx_vs_torch_max_diff": maxdiff,
              "end2end_line_acc": round(line_acc, 4), "end2end": e2e,
              "train_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(OUT_DIR, "train_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 3))
        plt.subplot(1, 2, 1); plt.plot([c["loss"] for c in curve]); plt.title("train loss")
        plt.subplot(1, 2, 2); plt.plot([c["val_acc"] for c in curve]); plt.title("val acc")
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "train_curve.png"), dpi=110)
    except Exception as e:
        print("曲线图跳过:", e)
    print(f"全部完成，用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
