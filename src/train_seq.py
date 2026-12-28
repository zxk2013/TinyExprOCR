# -*- coding: utf-8 -*-
"""行级 CTC 分支训练 + 导出 + 按长度分桶评测。

数据全部自有，无外部依赖：
  1) synth.render_line 用 205 个训练字体渲染 16 类整行算式（长度 3~20 分桶）
  2) 10x2/index.jsonl 的精确 corners 裁出 64 条真实手写行，按主图分组划分
训练用 SortaGrad 式长度课程（先短后长），CTC blank=0。
产出 model_seq.pt / model_seq.onnx / seq_report.json
用法：python train_seq.py [--epochs 8] [--synth 4000]
"""
import os, sys, json, argparse, collections, difflib, time
import cv2, numpy as np, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))

from paths import ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR, ensure_data
ensure_data()

sys.path.insert(0, HERE)
from preprocess import CLASSES, ink_mask, to_white_bg
from synth import usable_fonts, split_fonts, render_line, RNG
from seq_model import LineCTC, greedy_decode

torch.set_num_threads(min(3, os.cpu_count() or 2))
# CPU 上 oneDNN 的 LSTM/CTC workspace 会按时间步长度持续缓存，长串训练时 RSS 线性上涨直至 OOM
torch.backends.mkldnn.enabled = False
SEED = 20261227
D10 = os.path.join(DATA_DIR, '10x2')
H = 32
MAXW = 448
DOWN_W = 4


def norm_line(gray):
    """白底黑字整行图 -> 裁墨迹外接框 + 显式补白 + 等比缩到高 32。

    先裁外接框再补白，避免行带紧贴墨迹时 y 方向 pad 被图像边界 clamp 掉，
    造成推理与训练的字符宽高比不一致。
    """
    ink = ink_mask(to_white_bg(gray))
    ys, xs = np.where(ink > 0)
    if len(xs) < 4: return None
    pad = max(3, int(0.03 * max(ink.shape)))
    roi = ink[ys.min():ys.max()+1, xs.min():xs.max()+1]
    rh, rw = roi.shape
    canvas = np.zeros((rh + 2*pad, rw + 2*pad), np.uint8)
    canvas[pad:pad+rh, pad:pad+rw] = roi
    w = max(96, min(MAXW, int(round(canvas.shape[1] * H / canvas.shape[0]))))
    small = cv2.resize(canvas, (w, H), interpolation=cv2.INTER_AREA)
    return (small > 127).astype(np.float32)[None]   # (1,32,W)


def text_to_target(text):
    return [CLASSES.index(c) + 1 for c in text if c in CLASSES]


def rand_text(rng, L):
    """随机算式风格串：数字为主、符号穿插，避免连续小数点/运算符堆叠。"""
    digits = list('0123456789')
    syms = ['+', '-', '×', '÷', '=', '.']
    out = []
    for i in range(L):
        if i == 0 or (out[-1] in syms and rng.random() < 0.85):
            out.append(str(rng.choice(digits)))
        else:
            out.append(str(rng.choice(digits)) if rng.random() < 0.68 else str(rng.choice(syms)))
    return ''.join(out)


TEMPLATES = ["12+34=46", "7×8=56", "9-3=6", "84÷4=21", "1+2×3=7", "305-27=278",
             "6÷2+5=8", "45+67=", "9×9=81", "10÷5-1=1", "3+4-5×2", "2026=2026",
             "1.5+2.5=4", "3.14×2=6.28", "0.5÷2=0.25", "1664195408,1283=27×75",
             "9.5.68+-06,37734÷9+3×."]


def build_synth(n, fonts, seed):
    rng = RNG(seed)
    items = []
    buckets = [3, 5, 8, 10, 12, 15, 18, 20]
    for k in range(n):
        if k % 6 == 0:
            t = str(rng.choice(TEMPLATES))
        else:
            t = rand_text(rng, int(rng.choice(buckets)))
        g = render_line(t, fonts, rng, height=int(rng.integers(40, 58)))
        x = norm_line(g)
        if x is None: continue
        y = text_to_target(t)
        if not y or x.shape[2] // DOWN_W < 2 * len(y) + 1: continue
        items.append((x, y, len(y), 'synth'))
    return items


def build_real():
    """10x2 精确 corners 裁真实行：每主图 2 行 × 10 字符，按主图分组划分。"""
    idx = os.path.join(D10, 'index.jsonl')
    if not os.path.exists(idx): return [], []
    rows = [json.loads(l) for l in open(idx, encoding='utf-8') if l.strip()]
    by = collections.defaultdict(list)
    for r in rows: by[r['source']].append(r)
    srcs = sorted(by)
    rng = np.random.default_rng(2026 + 10)
    order = rng.permutation(len(srcs))
    k = max(1, int(round(len(order) * 0.2)))
    vaset = set(srcs[i] for i in order[:k])
    tr, va = [], []
    for src in srcs:
        g = cv2.imdecode(np.fromfile(os.path.join(D10, src), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None: continue
        rs = by[src]
        truth_lines = src[:-4].split(',')
        for li in range(2):
            grp = rs[li * 10:(li + 1) * 10]
            if len(grp) != 10: continue
            cs = [r['corners'] for r in grp]
            x0 = min(min(p[0] for p in c) for c in cs) - 6
            x1 = max(max(p[0] for p in c) for c in cs) + 6
            y0 = min(min(p[1] for p in c) for c in cs) - 6
            y1 = max(max(p[1] for p in c) for c in cs) + 6
            roi = g[max(0, y0):min(g.shape[0], y1), max(0, x0):min(g.shape[1], x1)]
            x = norm_line(roi)
            if x is None: continue
            y = text_to_target(truth_lines[li]) if li < len(truth_lines) else []
            if not y or x.shape[2] // DOWN_W < 2 * len(y) + 1: continue
            (va if src in vaset else tr).append((x, y, len(y), src))
    return tr, va


def build_cut_synth(n, seed):
    """用 10x2 的 640 张真实精确框切片当字库，随机拼成任意长度的训练行。

    目的：让 CTC 见到「真实手写笔迹 + 长串」的组合，弥合字体合成与 10x2 主图的域差。
    严格只用训练主图对应的切片（按 source 分组，与 build_real 同一划分），避免留出泄漏。
    """
    idx = os.path.join(D10, 'index.jsonl')
    if not os.path.exists(idx): return []
    rows = [json.loads(l) for l in open(idx, encoding='utf-8') if l.strip()]
    by = collections.defaultdict(list)
    for r in rows: by[r['source']].append(r)
    srcs = sorted(by)
    rng0 = np.random.default_rng(2026 + 10)
    order = rng0.permutation(len(srcs))
    k = max(1, int(round(len(order) * 0.2)))
    vaset = set(srcs[i] for i in order[:k])
    bank = collections.defaultdict(list)
    for r in rows:
        if r['source'] in vaset: continue
        ch = os.path.basename(r['filename']).split(',')[0]
        if ch not in CLASSES: continue
        p = os.path.join(D10, r['filename'])
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        ink = ink_mask(to_white_bg(im))
        yy, xx = np.where(ink > 0)
        if len(xx) < 4: continue
        bank[ch].append(ink[yy.min():yy.max()+1, xx.min():xx.max()+1])
    rng = RNG(seed)
    out = []
    buckets = [3, 5, 8, 10, 12, 15, 18, 20]
    for _ in range(n):
        L = int(rng.choice(buckets))
        chars = [str(rng.choice(CLASSES)) for _ in range(L)]
        if not all(bank[c] for c in chars): continue
        gh = int(rng.integers(20, 27))
        gap = int(rng.integers(2, 9))
        tiles = []
        for c in chars:
            m = bank[c][int(rng.integers(0, len(bank[c])))]
            w = max(2, int(round(m.shape[1] * gh / m.shape[0])))
            tiles.append(cv2.resize(m, (w, gh), interpolation=cv2.INTER_AREA))
        W = sum(t.shape[1] for t in tiles) + gap * (L - 1)
        pad = 8
        ink = np.zeros((gh + 2*pad, W + 2*pad), np.uint8)
        x = pad
        for t in tiles:
            ink[pad:pad+gh, x:x+t.shape[1]] = np.maximum(ink[pad:pad+gh, x:x+t.shape[1]], t)
            x += t.shape[1] + gap
        g = 255 - ink
        if rng.random() < 0.5:
            g = np.clip(g.astype(np.float32) + rng.normal(0, 3, g.shape), 0, 255).astype(np.uint8)
        xx = norm_line(g)
        if xx is None: continue
        y = text_to_target(''.join(chars))
        if xx.shape[2] // DOWN_W < 2 * len(y) + 1: continue
        out.append((xx, y, len(y), 'cut'))
    return out


def collate(batch, pad_to=None):
    ws = [b[0].shape[2] for b in batch]
    W = pad_to or max(ws)
    W = max(W, 96)
    X = np.zeros((len(batch), 1, H, W), np.float32)
    for i, (x, _, _, _) in enumerate(batch): X[i, :, :, :x.shape[2]] = x
    ys = [b[1] for b in batch]
    T = torch.full((len(batch),), W // DOWN_W, dtype=torch.long)
    return torch.from_numpy(X), torch.tensor([v for y in ys for v in y], dtype=torch.long), \
        torch.tensor([len(y) for y in ys], dtype=torch.long), T


def width_batches(pool, bs, rng):
    """按宽度分桶组 batch：短串不与超长串同批，避免整批 pad 到 MAXW 造成内存峰值。"""
    order = sorted(range(len(pool)), key=lambda i: pool[i][0].shape[2] + rng.random() * 8)
    out = []
    for i in range(0, len(order), bs):
        out.append([pool[j] for j in order[i:i + bs]])
    rng.shuffle(out)
    return out


def decode_batch(m, X):
    m.eval()
    with torch.no_grad():
        lg = m(X)
    return [greedy_decode(lg[i]) for i in range(lg.shape[0])]


def acc_of(m, items, bs=16):
    ok, char, tot = 0, 0, 0
    for i in range(0, len(items), bs):
        b = items[i:i + bs]
        X, _, _, _ = collate(b)
        pred = decode_batch(m, X)
        for (x, y, L, tag), p in zip(b, pred):
            y0 = [v - 1 for v in y]          # 训练 target 为 1-based（blank=0），解码输出为 0-based
            ok += int(p == y0)
            sm = difflib.SequenceMatcher(None, y0, p, autojunk=False)
            char += sum(bl.size for bl in sm.get_matching_blocks()); tot += len(y0)
    return dict(line_full=round(ok / max(len(items), 1), 4),
                n=f'{ok}/{len(items)}',
                char=round(char / max(tot, 1), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--synth', type=int, default=4000)
    ap.add_argument('--cuts', type=int, default=0, help='用 10x2 真实切片拼出的训练行数')
    ap.add_argument('--init', default=None, help='从已有 model_seq.pt 继续微调')
    a = ap.parse_args()
    t0 = time.time()
    np.random.seed(SEED); torch.manual_seed(SEED)
    fonts = usable_fonts(); ftr, fva = split_fonts(fonts)
    print(f'字体 {len(fonts)}：训练 {len(ftr)} / 未见 {len(fva)}', flush=True)
    tr = build_synth(a.synth, ftr, SEED)
    rtr, rva = build_real()
    cuts = build_cut_synth(a.cuts, SEED + 31) if a.cuts else []
    print(f'合成行 {len(tr)} | 真实切片拼行 {len(cuts)} | '
          f'10x2 真实行 训练 {len(rtr)} / 留出 {len(rva)}', flush=True)
    # 未见字体合成集，测长度外推
    va_syn = build_synth(400, fva, SEED + 9999)
    print(f'未见字体合成行 {len(va_syn)}', flush=True)

    m = LineCTC(len(CLASSES))
    if a.init:
        m.load_state_dict(torch.load(a.init, map_location='cpu', weights_only=True))
        print(f'从 {a.init} 继续微调', flush=True)
    nparam = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4 if a.init else 1.2e-3, weight_decay=1e-4)
    crit = nn.CTCLoss(blank=0, zero_infinity=True)
    best, best_state = -1, None
    for ep in range(1, a.epochs + 1):
        m.train()
        # SortaGrad 式课程：前 2 轮只看短串，之后放开全部长度
        pool = ([x for x in tr + cuts if x[2] <= 10] if ep <= 1
                else tr + cuts)
        rng = np.random.default_rng(SEED + ep)
        tot = 0.0
        for j, b in enumerate(width_batches(pool, 12, rng)):
            X, tgt, tl, T = collate(b)
            lg = m(X).log_softmax(-1).permute(1, 0, 2)   # (T,B,C+1)
            loss = crit(lg, tgt, T, tl)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step(); tot += loss.item() * len(b)
            del X, tgt, tl, T, lg, loss
            if j % 20 == 0: __import__('gc').collect()
        # 真实行每轮重复 3 遍混入（域适配，52 条小样本需要更高曝光）
        rb = []
        for _ in range(3): rb += list(rtr)
        for b in width_batches(rb, 8, rng):
            X, tgt, tl, T = collate(b)
            lg = m(X).log_softmax(-1).permute(1, 0, 2)
            loss = crit(lg, tgt, T, tl)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            del X, tgt, tl, T, lg, loss
        __import__('gc').collect()
        tot /= len(pool)
        va = acc_of(m, rva)['line_full']
        vs = acc_of(m, va_syn)
        score = 0.6 * va + 0.4 * vs['line_full']
        print(f'ep{ep}/{a.epochs} loss {tot:.4f} 真实行全对 {va:.4f} '
              f'未见字体合成行 {vs["line_full"]:.4f} 综合 {score:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state); m.eval()
    print(f'选模综合分 {best:.4f} 参数量 {nparam:,}', flush=True)

    # ---------- 导出 ----------
    torch.save(m.state_dict(), os.path.join(MODELS, 'model_seq.pt'))
    dummy = torch.zeros(1, 1, H, 192)
    onx = os.path.join(MODELS, 'model_seq.onnx')
    torch.onnx.export(m, dummy, onx, input_names=['input'], output_names=['logits'],
                      opset_version=13, dynamo=False, do_constant_folding=True,
                      dynamic_axes={'input': {0: 'batch', 3: 'width'},
                                    'logits': {0: 'batch', 1: 'time'}})
    import onnxruntime as ort
    sess = ort.InferenceSession(onx, providers=['CPUExecutionProvider'])
    xt = dummy.numpy()
    with torch.no_grad(): b = m(dummy).numpy()
    o = sess.run(None, {'input': xt})[0]
    diff = float(np.abs(o - b).max())
    print(f'ONNX/PyTorch 最大误差 {diff:.2e}', flush=True)

    # ---------- 按长度分桶评测 ----------
    def bucket_eval(items):
        g = collections.defaultdict(list)
        for it in items:
            L = it[2]
            k = '3-6' if L <= 6 else ('7-10' if L <= 10 else ('11-15' if L <= 15 else '16+'))
            g[k].append(it)
        return {k: acc_of(m, v) for k, v in sorted(g.items())}
    rep = dict(seed=SEED, epochs=a.epochs, synth_rows=len(tr), real_train_rows=len(rtr),
               real_holdout_rows=len(rva), params=nparam, select_score=round(best, 4),
               onnx_vs_torch_max_diff=diff,
               real_holdout=acc_of(m, rva), unseen_font_synth=acc_of(m, va_syn),
               length_buckets_synth=bucket_eval(va_syn),
               length_buckets_all=bucket_eval(va_syn + rva), seconds=round(time.time() - t0, 1))
    json.dump(rep, open(os.path.join(OUT_DIR, 'seq_report.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('分桶（未见字体合成+真实留出）:', json.dumps(rep['length_buckets_all'], ensure_ascii=False), flush=True)
    print(f'完成 {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__': main()
