# -*- coding: utf-8 -*-
"""用人工素材 + 索引集合重训模型，并重新导出全部权重。TinyExpr 版本 0.22。

数据（唯一数据包 data/training_data.zip，首次运行由 paths.ensure_data() 自动解压到
data/training_data/，无需手工解压，与当前工作目录无关）：
  分类/ —— 856 张人工精裁单字符 PNG，文件名前缀即标签（4,20.png / ×,1.png）
  人工/ —— 未分割整行图（单字重复 / 单行 / 双行 / 反相），提供行相关辅助
  逗号/ —— 16 张人工小数点样本（第 16 类 '.'），提供真实点形态
  10x2/ —— 32 张 10×2 主图 + 640 张精确框切片 + index.jsonl（切片↔主图↔角点↔整行标签）
0.2 新增 data/24.zip（由 paths.ensure_24() 复原到 data/24/）：
  24 张主图 + 480 张「分割后/」精确框切片 + index.jsonl 三元组，
  文件名即两行真值（逗号分行），切片文件名首字符即标签。
  主图用于分割训练/评测，切片全部进入微调，7 类分层过采样补「带横线的 7」变体。
可选：data/board_samples.zip 由 src/board_gen.py 生成，缺失时自动跳过该分支。

两类素材是同一批笔迹的两种视图：精裁版教「字符长什么样」，整行版教
「字符在行里怎么排」。整行图按已知行结构（每图 8 字符，双行 4+4）弱切分后
以 1 倍混入训练，作为行内分布增强；不参与主导分类损失。

10x2 集合提供带主图关系的精确框切片：按 source（主图）分组划分训练/留出，
点类与减号类分层过采样，留出集准确率进入选模分数。

默认保留各类原始不均分布（变体多的类样本更多），不做配比拉平。
用法：
  python src/finetune.py                         # 0.22 默认训练
  python src/finetune.py --heavy --epochs=18     # 强化训练（增强更强、重采样更多）
  python src/finetune.py --no-line-aux --no-10x2 --no-board
"""
import os, sys, json, copy, zipfile, hashlib, collections
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE=os.path.dirname(os.path.abspath(__file__))

from paths import (ROOT, MODELS, ASSETS, DATA, DOCS, OUT_DIR, DATA_DIR,
                   ensure_data, ensure_24, D24)
ensure_data()

sys.path.insert(0,HERE)
from model import CharCNN
from preprocess import CLASSES, NUM_CLASSES, make_canvas, ink_mask, to_white_bg, segment
from synth import (usable_fonts, split_fonts, synth_dataset, render_line,
                   render_font_char, synth_char, draw_crossbar_7, RNG,
                   _geom, _stroke_aug)
from train import online_aug

torch.set_num_threads(min(8,os.cpu_count() or 2))
SEED=20261227
VERSION='0.22'
D10=os.path.join(DATA_DIR, '10x2')
HEAVY = '--heavy' in sys.argv


def arg_value(name, default):
    """读取 --name=value 或 --name value（不改变脚本原有的零依赖参数风格）。"""
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(name + '='):
            return a.split('=', 1)[1]
    return default


def unzip(path, outdir, flatten=True):
    """flatten=True 用于单字符包（文件名唯一）；整行包需保留 单字重复/单行/双行/反相 目录。"""
    if os.path.isdir(outdir): return outdir
    if not os.path.exists(path): return None
    z=zipfile.ZipFile(path); os.makedirs(outdir,exist_ok=True)
    def fix(n):
        try:
            raw=n.encode('cp437')
            for enc in ('gbk','utf-8'):
                try: return raw.decode(enc)
                except: pass
        except: pass
        return n
    for info in z.infolist():
        n=fix(info.filename).replace('\\','/').lstrip('/')
        if n.endswith('/'): continue
        if flatten:
            tgt=os.path.join(outdir,os.path.basename(n))
        else:
            parts=n.split('/')
            if parts[0] in ('分类','人工'): parts=parts[1:]
            tgt=os.path.join(outdir,*parts)
        os.makedirs(os.path.dirname(tgt),exist_ok=True)
        with open(tgt,'wb') as f: f.write(z.read(info))
    return outdir


def line_truth(rel):
    stem=os.path.basename(rel)[:-4]
    if '单字重复' in rel: return [stem.split('_')[0]]
    if ',' in stem: return stem.split(',')
    return [stem]


def weak_crop_line(gray, lines):
    """按已知行结构把整行图弱切成字符 canvas；保留行内裁切噪声作为辅助分布。"""
    ink=ink_mask(to_white_bg(gray)); h,w=ink.shape
    ys,xs=np.where(ink>0)
    if len(xs)==0: return []
    pad=max(4,int(0.02*max(h,w)))
    y0,y1=max(0,ys.min()-pad),min(h,ys.max()+1+pad)
    x0,x1=max(0,xs.min()-pad),min(w,xs.max()+1+pad)
    roi=ink[y0:y1,x0:x1]; rh,rw=roi.shape
    rp=(roi>0).sum(1); on=rp>max(1,0.04*rp.max())
    segs=[];i=0
    while i<rh:
        if not on[i]: i+=1; continue
        j=i
        while j<rh and on[j]: j+=1
        if j-i>=max(4,int(0.04*rh)): segs.append((i,j))
        i=j
    if len(segs)!=len(lines):
        segs=[(int(rh*k/len(lines)),int(rh*(k+1)/len(lines))) for k in range(len(lines))]
    out=[]
    for (a,b),line in zip(segs,lines):
        band=roi[a:b]; bw=band.shape[1]; cp=(band>0).sum(0)
        edges=np.linspace(0,bw,len(line)+1).astype(int)
        for k in range(1,len(line)):
            e=edges[k]; half=max(2,int(0.08*bw/len(line)))
            lo,hi=max(1,e-half),min(bw-1,e+half)
            if hi>lo: edges[k]=lo+int(np.argmin(cp[lo:hi]))
        for ch,(p,q) in zip(line,list(zip(edges[:-1],edges[1:]))):
            sub=band[:,p:q]; yy,xx=np.where(sub>0)
            if len(xx)<3: return []
            cr=sub[max(0,yy.min()-2):min(sub.shape[0],yy.max()+3),
                   max(0,xx.min()-2):min(sub.shape[1],xx.max()+3)]
            out.append((ch,make_canvas(cr)))
    return out


def load_dots():
    """统一数据包 逗号/ -> 16 张真实小数点 canvas（标签固定为 CLASSES.index('.')）。"""
    dd=os.path.join(DATA_DIR,'逗号')
    if not os.path.isdir(dd): return np.zeros((0,1,32,32),np.float32),np.array([],np.int64)
    X=[];Y=[]
    if '.' not in CLASSES: return np.zeros((0,1,32,32),np.float32),np.array([],np.int64)
    for dp,dn,fn in os.walk(dd):
        for f in sorted(fn):
            if not f.lower().endswith('.png'): continue
            im=cv2.imdecode(np.fromfile(os.path.join(dp,f),np.uint8),cv2.IMREAD_GRAYSCALE)
            X.append(make_canvas(ink_mask(im))); Y.append(CLASSES.index('.'))
    return (np.stack(X)[:,None].astype(np.float32), np.array(Y,np.int64)) if X \
        else (np.zeros((0,1,32,32),np.float32),np.array([],np.int64))


def load_10x2():
    """统一数据包 10x2/ -> 640 张精确框切片 canvas + 标签 + 按主图分组的 train/val 索引。

    一律以 index.jsonl 为准遍历：切片/主图名可能以 '.' 开头，glob 会漏掉。
    按 source（主图）整体划分，避免同一张图的 20 个切片跨训练/留出集合。
    返回 X,Y,tr,va,sources；数据缺失时返回空数组。
    """
    idx=os.path.join(D10,'index.jsonl')
    empty=np.zeros((0,1,32,32),np.float32)
    if not os.path.exists(idx): return empty,np.array([],np.int64),np.array([],int),np.array([],int),[]
    rows=[json.loads(l) for l in open(idx,encoding='utf-8') if l.strip()]
    X=[];Y=[];S=[]
    for r in rows:
        p=os.path.join(D10,r['filename'])
        if not os.path.exists(p) or not os.path.exists(os.path.join(D10,r['source'])): continue
        ch=os.path.basename(r['filename']).split(',')[0]
        if ch not in CLASSES: continue
        im=cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        X.append(make_canvas(ink_mask(im))); Y.append(CLASSES.index(ch)); S.append(r['source'])
    if not X: return empty,np.array([],np.int64),np.array([],int),np.array([],int),[]
    X=np.stack(X)[:,None].astype(np.float32); Y=np.array(Y,np.int64); S=np.array(S)
    sources=sorted(set(S))
    rng=np.random.default_rng(2026+10); order=rng.permutation(len(sources))
    k=max(1,int(round(len(order)*0.2)))
    vaset=set(sources[i] for i in order[:k]); trset=set(sources)-vaset
    va=np.array([i for i,s in enumerate(S) if s in vaset],int)
    tr=np.array([i for i,s in enumerate(S) if s in trset],int)
    return X,Y,tr,va,sources


def load_24():
    """0.2：data/24.zip 索引集合 -> 480 张精确框切片 + 24 张主图整行真值。

    一律以 index.jsonl 遍历（主图/切片名可能以 '.' 开头，glob 会漏）。
    按 source（主图）整图分组划分，避免同图的 20 个切片跨训练/留出集合。
    返回 X,Y,tr,va,sources,truths；truths 为主图文件名去掉行分隔逗号后的 20 字符真值，
    供 src/eval_24.py 与 seg_train.py 复用。
    """
    ensure_24()
    idx=os.path.join(D24,'index.jsonl')
    empty=np.zeros((0,1,32,32),np.float32)
    if not os.path.exists(idx):
        return empty,np.array([],np.int64),np.array([],int),np.array([],int),[],[]
    rows=[json.loads(l) for l in open(idx,encoding='utf-8') if l.strip()]
    X=[];Y=[];S=[]
    for r in rows:
        p=os.path.join(D24,r['filename'])
        if not os.path.exists(p) or not os.path.exists(os.path.join(D24,r['source'])): continue
        ch=os.path.basename(r['filename']).split(',')[0]
        if ch not in CLASSES: continue
        im=cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        X.append(make_canvas(ink_mask(im))); Y.append(CLASSES.index(ch)); S.append(r['source'])
    if not X:
        return empty,np.array([],np.int64),np.array([],int),np.array([],int),[],[]
    X=np.stack(X)[:,None].astype(np.float32); Y=np.array(Y,np.int64); S=np.array(S)
    sources=sorted(set(S))
    rng=np.random.default_rng(2026+24); order=rng.permutation(len(sources))
    k=max(1,int(round(len(order)*0.2)))
    vaset=set(sources[i] for i in order[:k]); trset=set(sources)-vaset
    va=np.array([i for i,s in enumerate(S) if s in vaset],int)
    tr=np.array([i for i,s in enumerate(S) if s in trset],int)
    truths={'%s'%src: ''.join(c for c in src[:-4] if c!=',') for src in sources}
    return X,Y,tr,va,sources,truths


DBOARD = os.path.join(DATA_DIR, 'board_samples')


def _board_groups():
    """按整图分组划分画板域（与 10x2 同款防泄漏），返回训练/留出 source 集合。"""
    idx = os.path.join(DBOARD, 'index.jsonl')
    if not os.path.exists(idx): return set(), set()
    rows = [json.loads(l) for l in open(idx, encoding='utf-8') if l.strip()]
    srcs = sorted(set(r['source'] for r in rows))
    rng = np.random.default_rng(2026 + 20)
    order = rng.permutation(len(srcs))
    k = max(1, int(round(len(order) * 0.2)))
    vaset = set(srcs[i] for i in order[:k])
    return set(srcs) - vaset, vaset


def load_board():
    """画板域大样本 -> (精确框切片, 经正式 segment 切出的推理形态样本, 分组索引)。

    两类样本互补：
      - exact：index.jsonl 的 corners 精确裁切，标签最干净（与 load_10x2 同构）
      - linked：整图跑正式 segment，把切出框按 IoU≥0.5 匹配到 GT 框，
                让分类头见到推理链路里的真实分割形态（含轻微偏移、邻字残影）
    一律按 source（整图）分组划分，杜绝同图切片跨集合。
    """
    # 大样本 zip 单独交付时，首次运行自动解压到 board_samples/
    if not os.path.exists(os.path.join(DBOARD, 'index.jsonl')):
        unzip(os.path.join(DATA, 'board_samples.zip'), DBOARD, flatten=False)
    idx = os.path.join(DBOARD, 'index.jsonl')
    empty = np.zeros((0,1,32,32), np.float32)
    if not os.path.exists(idx):
        return empty, np.array([],np.int64), np.array([],int), np.array([],int), \
               [], [], (0, 0)
    trset, vaset = _board_groups()
    rows = [json.loads(l) for l in open(idx, encoding='utf-8') if l.strip()]
    by = collections.defaultdict(list)
    for r in rows: by[r['source']].append(r)
    XE, YE, SE = [], [], []
    XL, YL, SL = [], [], []
    for src in sorted(by):
        if src not in trset and src not in vaset: continue
        # (1) 精确框切片
        for r in by[src]:
            p = os.path.join(DBOARD, r['filename'])
            if not os.path.exists(p) or r['label'] not in CLASSES: continue
            im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is None: continue
            XE.append(make_canvas(ink_mask(im)))
            YE.append(CLASSES.index(r['label'])); SE.append(src)
        # (2) 正式 segment 切出的推理形态
        gp = os.path.join(DBOARD, 'images', src)
        if not os.path.exists(gp): continue
        gray = cv2.imdecode(np.fromfile(gp, np.uint8), cv2.IMREAD_GRAYSCALE)
        cells = segment(gray)
        used = set(); gboxes = []
        for r in by[src]:
            c = r['corners']
            gboxes.append((min(q[0] for q in c), min(q[1] for q in c),
                           max(q[0] for q in c), max(q[1] for q in c),
                           CLASSES.index(r['label'])))
        def _iou(a, b):
            ix0, iy0 = max(a[0],b[0]), max(a[1],b[1])
            ix1, iy1 = min(a[2],b[2]), min(a[3],b[3])
            it = max(0,ix1-ix0)*max(0,iy1-iy0)
            ua = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-it
            return it/ua if ua else 0
        for cell in cells:
            best, bi = 0.0, -1
            for i, g in enumerate(gboxes):
                if i in used: continue
                v = _iou(cell['box'], g[:4])
                if v > best: best, bi = v, i
            if bi >= 0 and best >= 0.5:
                used.add(bi)
                XL.append(cell['canvas']); YL.append(gboxes[bi][4]); SL.append(src)
    def pack(X, Y, S):
        if not X: return empty, np.array([],np.int64), np.array([],object)
        return np.stack(X)[:,None].astype(np.float32), np.array(Y,np.int64), np.array(S,object)
    XE,YE,SE = pack(XE,YE,SE); XL,YL,SL = pack(XL,YL,SL)
    # 合并成一个训练池，按 source 分索引
    X = np.concatenate([XE,XL]) if len(XE) or len(XL) else empty
    Y = np.concatenate([YE,YL]) if len(YE) or len(YL) else np.array([],np.int64)
    S = np.concatenate([SE,SL]) if len(SE) or len(SL) else np.array([],object)
    tr = np.array([i for i,s in enumerate(S) if s in trset], int)
    va = np.array([i for i,s in enumerate(S) if s in vaset], int)
    return X, Y, tr, va, sorted(trset), sorted(vaset), (len(YE), len(YL))


def prepare():
    """返回 X,Y,F,tr,va, XW,YW,use_line, XD,YD"""
    cd=os.path.join(DATA_DIR,'分类')
    if not os.path.isdir(cd): raise FileNotFoundError('缺少训练数据 分类/，请检查 data/training_data.zip')
    XD,YD=load_dots()
    X=[];Y=[];F=[]
    for f in sorted(os.listdir(cd)):
        if not f.lower().endswith('.png'): continue
        ch=f.split(',')[0]
        if ch not in CLASSES: continue
        im=cv2.imdecode(np.fromfile(os.path.join(cd,f),np.uint8),cv2.IMREAD_GRAYSCALE)
        X.append(make_canvas(ink_mask(im))); Y.append(CLASSES.index(ch)); F.append(f)
    X=np.stack(X)[:,None].astype(np.float32); Y=np.array(Y,np.int64)

    ld=os.path.join(DATA_DIR,'人工')
    if not os.path.isdir(ld): ld=None
    use_line = ld is not None and '--no-line-aux' not in sys.argv
    L=[]
    if ld:
        for dp,dn,fn in os.walk(ld):
            for f in sorted(fn):
                if not f.lower().endswith('.png'): continue
                p=os.path.join(dp,f); rel=os.path.relpath(p,ld).replace('\\','/')
                if rel.startswith('反相/'): continue
                L.append((rel,p,line_truth(rel)))
    if not L:
        use_line=False
        # 无整行素材时退化为按类别分层 80/20
        rng=np.random.default_rng(2026); tr,va=[],[]
        for c in range(len(CLASSES)):
            idx=np.where(Y==c)[0]; rng.shuffle(idx)
            k=max(1,int(round(len(idx)*0.2)))
            va+=list(idx[:k]); tr+=list(idx[k:])
        return X,Y,np.array(F),np.array(sorted(tr)),np.array(sorted(va)),\
               np.zeros((0,1,32,32),np.float32),np.array([],np.int64),use_line,XD,YD

    # 按原图分组（精裁样本用确定性散列近似绑定组，避免同笔迹跨集合）
    rng=np.random.default_rng(2026); idx=list(range(len(L))); rng.shuffle(idx)
    k=int(round(len(idx)*0.2)); trset,vaset=set(sorted(idx[k:])),set(sorted(idx[:k]))
    grp=np.array([int(hashlib.md5(f.encode()).hexdigest(),16)%len(L) for f in F])
    tr=np.array([i for i,g in enumerate(grp) if g in trset])
    va=np.array([i for i,g in enumerate(grp) if g in vaset])
    XW=[];YW=[]
    if use_line:
        for i in sorted(trset):
            rel,p,ls=L[i]
            for path in (p,os.path.join(ld,'反相',rel)):
                if not os.path.exists(path): continue
                g=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)
                for ch,cv in weak_crop_line(g,ls):
                    XW.append(cv); YW.append(CLASSES.index(ch))
    XW=np.stack(XW)[:,None].astype(np.float32) if XW else np.zeros((0,1,32,32),np.float32)
    YW=np.array(YW,np.int64)
    return X,Y,np.array(F),tr,va,XW,YW,use_line,XD,YD


def dot_line_crops(fonts_tr, fonts_va, rng, rounds=40):
    """用合成「含小数点的整行算式」走正式 segment，把切出的字符 canvas 当训练样本。
    这样点类直接见到推理时的真实分割形态（含某些字体渲染出的扁横点），
    同时让 '-' 等相邻类在同一链路下巩固边界，专门治 '. -> -' 混淆。
    """
    texts=['1.5+2.5=4','3.14×2=6.28','0.5÷2=0.25','7.8-1.3=6.5',
           '12.6+3=15.6','9.9-0.9=9','2.5×4=10','6.4÷2=3.2',
           '4.2÷2=2.1','0.75+0.25=1','8.1-2.6=5.5','1.25×4=5']
    X=[];Y=[]
    for _ in range(rounds):
        for t in texts:
            fonts=fonts_tr if rng.random()<0.7 else fonts_va
            g=render_line(t,fonts,rng,height=int(rng.integers(38,58)))
            for im in (g,255-g):
                cells=segment(im)
                if len(cells)!=len(t): continue
                for c,ch in zip(cells,t):
                    if ch in CLASSES:
                        X.append(c['canvas']); Y.append(CLASSES.index(ch))
    return (np.stack(X)[:,None].astype(np.float32),np.array(Y,np.int64)) if X \
        else (np.zeros((0,1,32,32),np.float32),np.array([],np.int64))


def expand_head(state, num_classes):
    """旧权重输出层扩到 num_classes 类：保留原有权重，新行用旧类均值 + 小噪声初始化。
    用于「补一个新类别」的增量升级，避免从零重训丢掉已有能力。
    """
    keys=[k for k in state if k.endswith('weight') and state[k].ndim==2
          and state[k].shape[0] < num_classes]
    if not keys:
        return state, False
    k=keys[-1]; w=state[k]; bk=k.rsplit('weight',1)[0]+'bias'; b=state[bk]
    old=w.shape[0]
    nw=torch.empty(num_classes,w.shape[1])
    nw[:old]=w
    nw[old:]=w.mean(0,keepdim=True)+0.02*torch.randn(num_classes-old,w.shape[1])
    nb=torch.empty(num_classes); nb[:old]=b
    nb[old:]=float(b.median())-1.0   # 新类初始 logit 偏低，不抢原有类
    state=copy.deepcopy(state); state[k]=nw; state[bk]=nb
    return state, True


def acc(m,X,Y):
    m.eval(); ok=0
    with torch.no_grad():
        for i in range(0,len(Y),256):
            ok+=(m(torch.from_numpy(X[i:i+256])).argmax(1).numpy()==Y[i:i+256]).sum()
    return ok/max(len(Y),1)


def online_aug_heavy(x):
    """0.22 强化在线增强：在原有平移/墨色/椒盐上叠加小角度仿射。

    只对训练 batch 使用；验证/评测始终用干净 canvas。仿射幅度刻意压小
    （±5°、缩放 0.92~1.08、平移 ±1.5px），避免把本来就只有 32×32 的
    字符推离模型见过的分布。
    """
    x = online_aug(x)
    if not HEAVY:
        return x
    B = x.size(0)
    if torch.rand(1).item() < 0.35:
        ang = (torch.rand(B) * 2 - 1) * (5.0 * 3.14159265 / 180.0)
        sc = 0.92 + torch.rand(B) * 0.16
        tx = (torch.rand(B) * 2 - 1) * (1.5 / 16.0)
        ty = (torch.rand(B) * 2 - 1) * (1.5 / 16.0)
        cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
        theta = torch.stack([
            torch.stack([cos, -sin, tx], dim=1),
            torch.stack([sin, cos, ty], dim=1),
        ], dim=1)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False, padding_mode='zeros')
    if torch.rand(1).item() < 0.25:
        x = torch.clamp(x * float(0.85 + torch.rand(1) * 0.30), 0, 1)
    return x


def _render_gap7(font_path, rng, s=72):
    """带横线的 7 且顶横有抬笔断口：让分类头也见到 0.22 会把断笔合回
    一个框后的真实字形（不是训练新类，只是 7 的形态增强）。"""
    img = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(font_path, int(rng.integers(40, 60)))
    bb = d.textbbox((0, 0), "7", font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = (s - tw) / 2 - bb[0], (s - th) / 2 - bb[1]
    d.text((px, py), "7", font=f, fill=255, stroke_width=int(rng.integers(0, 2)))
    base = np.array(img)
    # 断口：在顶横下方切一条 1~3px 的横缝，只影响 7 的上部连接处
    cut = int(py + th * rng.uniform(0.28, 0.42))
    gap = int(rng.integers(1, 4))
    base[max(0, cut - gap):cut, :] = 0
    # 横线仍画在撇的中下部
    cy = int(py + th * rng.uniform(0.50, 0.68))
    half = tw * rng.uniform(0.34, 0.52)
    x0, x1 = int(px + tw / 2 - half), int(px + tw / 2 + half)
    pts = [[int(x), int(cy + rng.normal(0, 1.0))] for x in np.linspace(x0, x1, 6)]
    cv2.polylines(base, [np.array(pts, np.int32)], False, 255,
                  int(rng.integers(3, 5)), cv2.LINE_AA)
    return _stroke_aug(_geom(base, rng), rng)


def synth_hard7(n, fonts, seed):
    """额外的 7 专项池：普通带横线 7 + 抬笔断口 7，各占一半。"""
    rng = RNG(seed)
    X = np.zeros((n, 1, 32, 32), np.float32)
    for i in range(n):
        font = str(rng.choice(fonts))
        mask = draw_crossbar_7(font, rng) if i % 2 == 0 else _render_gap7(font, rng)
        x = make_canvas(mask)
        dx, dy = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
        x = np.roll(np.roll(x, dy, axis=0), dx, axis=1)
        if dy > 0: x[:dy] = 0
        if dy < 0: x[dy:] = 0
        if dx > 0: x[:, :dx] = 0
        if dx < 0: x[:, dx:] = 0
        X[i, 0] = (x * rng.uniform(0.8, 1.0)).astype(np.float32)
    return X, np.full(n, CLASSES.index('7'), np.int64)


def main():
    run_seed = int(arg_value('--seed', SEED))
    np.random.seed(run_seed); torch.manual_seed(run_seed)
    X,Y,F,tr,va,XW,YW,use_line,XD,YD=prepare()
    Xtr,Ytr,Xva,Yva=X[tr],Y[tr],X[va],Y[va]
    print(f'版本 {VERSION}  模式={"heavy" if HEAVY else "standard"}  seed={run_seed}')
    print(f'精裁 {len(Y)} 张：训练 {len(Ytr)} / 验证 {len(Yva)}；行内弱切分辅助 {len(YW)} 张；'
          f'真实小数点 {len(YD)} 张；行辅助={"开" if use_line else "关"}')
    use_10x2='--no-10x2' not in sys.argv
    if use_10x2:
        X10,Y10,tr10,va10,src10=load_10x2()
    else:
        X10,Y10,tr10,va10,src10=(np.zeros((0,1,32,32),np.float32),np.array([],np.int64),
                                 np.array([],int),np.array([],int),[])
    if len(Y10):
        print(f'10x2 精确框切片 {len(Y10)} 张：训练 {len(tr10)} / 留出 {len(va10)}'
              f'（{len(src10)} 张主图按 source 分组，留出 {len(src10)-int(round(len(src10)*0.8))} 张）')
    else:
        use_10x2=False
    use_board='--no-board' not in sys.argv
    XB,YB,trB,vaB,trsrcB,vasrcB,cntB=load_board()
    if len(YB):
        print(f'画板域大样本 {len(YB)} 张（精确框 {cntB[0]} / 正式segment形态 {cntB[1]}）：'
              f'训练 {len(trB)} / 留出 {len(vaB)}'
              f'（{len(trsrcB)} 训练图 / {len(vasrcB)} 留出图，按整图分组）')
    else:
        use_board=False
    use_24='--no-24' not in sys.argv
    if use_24:
        X24,Y24,tr24,va24,src24,truth24=load_24()
    else:
        X24,Y24,tr24,va24,src24,truth24=(np.zeros((0,1,32,32),np.float32),
            np.array([],np.int64),np.array([],int),np.array([],int),[],{})
    if len(Y24):
        print(f'24 索引集合 {len(Y24)} 张精确框切片：训练 {len(tr24)} / 留出 {len(va24)}'
              f'（{len(src24)} 张主图按 source 分组，主图真值 {sum(len(t) for t in truth24.values())} 字符）')
    else:
        use_24=False
    ftr,fva=split_fonts(usable_fonts())
    n_syn = 450 if HEAVY else 300
    Xsyn,Ysyn=synth_dataset(n_syn,ftr,777)   # 合成池（16 类），防灾难性遗忘
    Xh7,Yh7 = synth_hard7(3000 if HEAVY else 1200, ftr, 9091)
    # 整行点形态辅助：让点类见到推理链路里的真实分割形态
    drng=np.random.default_rng(run_seed+7)
    XDL,YDL=dot_line_crops(ftr,fva,drng,rounds=70 if HEAVY else 40)
    print(f'整行点形态辅助样本 {len(YDL)} 张（其中点类 {int((YDL==CLASSES.index(".")).sum())} 张）')
    # 点类专项验证（未见字体），用于选模与防新类欠拟合
    Xdv,Ydv=synth_dataset(160,fva,4321)
    dot_idx=CLASSES.index('.')
    Xdv=Xdv[Ydv==dot_idx]; Ydv=Ydv[Ydv==dot_idx]
    # 7 专项验证（带横线 / 抬笔断口，未见字体）
    Xh7v,Yh7v = synth_hard7(240, fva, 7654)
    print(f'额外 7 形态池 {len(Yh7)} 张；7 专项验证 {len(Yh7v)} 张；合成池 {len(Ysyn)} 张')
    base_arg=next((a.split('=',1)[1] for a in sys.argv if a.startswith('--base=')),None)
    base,expanded=expand_head(torch.load(base_arg or os.path.join(MODELS, 'model.pt'),
                                        map_location='cpu',weights_only=True),NUM_CLASSES)
    if expanded: print('检测到旧权重输出层不足，已扩展到',NUM_CLASSES,'类（保留原有权重）')
    m=CharCNN(NUM_CLASSES); m.load_state_dict(base)
    lr = 3.0e-4 if HEAVY else 1.5e-4
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
    crit=nn.CrossEntropyLoss(label_smoothing=0.05)
    XR,YR=torch.from_numpy(Xtr),torch.from_numpy(Ytr)
    XT,YT=torch.from_numpy(XW),torch.from_numpy(YW) if len(YW) else None
    XS,YS=torch.from_numpy(Xsyn),torch.from_numpy(Ysyn)
    XH7,YH7=torch.from_numpy(Xh7),torch.from_numpy(Yh7)
    XD_t,YD_t=torch.from_numpy(XD),torch.from_numpy(YD) if len(YD) else None
    XDL_t,YDL_t=torch.from_numpy(XDL),torch.from_numpy(YDL) if len(YDL) else None
    X10_t,Y10_t=torch.from_numpy(X10),torch.from_numpy(Y10) if len(Y10) else None
    tr10_t=torch.from_numpy(tr10) if len(tr10) else None
    XB_t,YB_t=torch.from_numpy(XB),torch.from_numpy(YB) if len(YB) else None
    trB_t=torch.from_numpy(trB) if len(trB) else None
    X24_t,Y24_t=torch.from_numpy(X24),torch.from_numpy(Y24) if len(Y24) else None
    tr24_t=torch.from_numpy(tr24) if len(tr24) else None
    dot_idx=CLASSES.index('.'); dash_idx=CLASSES.index('-')
    use_dot_aux=len(YD)>0 and len(YDL)>0
    epochs=int(arg_value('--epochs', 18 if HEAVY else (10 if (expanded or use_dot_aux) else 6)))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1,epochs), eta_min=1e-5)
    best,best_state,best_metrics,best_epoch=0,None,{},0
    for ep in range(epochs):
        m.train(); si=torch.randperm(len(YS))[:7000]
        rep = 6 if HEAVY else 4
        h7take = torch.randperm(len(XH7))[:2000]
        parts=[XR.repeat(rep,1,1,1),XS[si],XH7[h7take]]
        labs=[YR.repeat(rep),YS[si],YH7[h7take]]
        if use_line and len(YW):
            take=torch.randperm(len(YW))[:min(1200,len(YW))]
            parts.append(XT[take]); labs.append(YT[take])
        if len(YD):
            parts.append(XD_t.repeat(24,1,1,1)); labs.append(YD_t.repeat(24))
        if use_dot_aux:
            # 分层过采样：点类与减号类每轮都充分出现，专门压住 '. <-> -' 摆动
            dot_idx=CLASSES.index('.'); dash_idx=CLASSES.index('-')
            core=torch.cat([torch.where(YDL_t==dot_idx)[0],torch.where(YDL_t==dash_idx)[0]])
            core=core[torch.randperm(len(core))[:min(3000 if HEAVY else 2400,len(core))]]
            target_dl = 4200 if HEAVY else 3000
            rest=torch.randperm(len(YDL))[:max(0,target_dl-len(core))]
            take=torch.cat([core,rest])
            parts.append(XDL_t[take]); labs.append(YDL_t[take])
            # 合成池里再补一批细长横形态的 '-'
            ds=torch.where(YS==dash_idx)[0]
            ds=ds[torch.randperm(len(ds))[:min(600,len(ds))]]
            parts.append(XS[ds].repeat(1,1,1,1)); labs.append(YS[ds])
        if use_10x2:
            base=X10_t[tr10_t]; blab=Y10_t[tr10_t]
            parts.append(base.repeat(rep,1,1,1)); labs.append(blab.repeat(rep))
            # 新域最弱的两类（'.' 与 '-'）每轮都充分出现
            core=torch.cat([torch.where(blab==dot_idx)[0],torch.where(blab==dash_idx)[0]])
            if len(core):
                pick=tr10_t[core[torch.randperm(len(core))]]
                parts.append(X10_t[pick].repeat(rep,1,1,1)); labs.append(Y10_t[pick].repeat(rep))
        if use_board:
            # 画板域 1 倍混入：精确框 + 正式 segment 形态，两类互补
            parts.append(XB_t[trB_t]); labs.append(YB_t[trB_t])
            # 点类与减号在新域仍最易混，每轮分层补一批
            blab=YB_t[trB_t]
            core=torch.cat([torch.where(blab==dot_idx)[0],torch.where(blab==dash_idx)[0]])
            if len(core):
                pick=trB_t[core[torch.randperm(len(core))[:min(1200,len(core))]]]
                parts.append(XB_t[pick]); labs.append(YB_t[pick])
        if use_24:
            # 24.zip 的 480 个精确框切片全部进入微调；按主图分组，4 倍混入
            base=X24_t[tr24_t]; blab=Y24_t[tr24_t]
            parts.append(base.repeat(rep,1,1,1)); labs.append(blab.repeat(rep))
            # 带横线的 7 是新变体：把 24 集合里 7 类切片再分层补一批
            s7=torch.where(blab==CLASSES.index('7'))[0]
            if len(s7):
                pick=tr24_t[s7[torch.randperm(len(s7))]]
                parts.append(X24_t[pick].repeat(rep,1,1,1)); labs.append(Y24_t[pick].repeat(rep))
        xb=torch.cat(parts); yb=torch.cat(labs)
        perm=torch.randperm(len(yb))
        for i in range(0,len(yb),128):
            idx=perm[i:i+128]
            loss=crit(m(online_aug_heavy(xb[idx])),yb[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        a=acc(m,Xva,Yva); d=acc(m,Xdv,Ydv)
        e=acc(m,X10[va10],Y10[va10]) if len(va10) else 0.0
        b=acc(m,XB[vaB],YB[vaB]) if len(vaB) else 0.0
        f=acc(m,X24[va24],Y24[va24]) if len(va24) else 0.0
        h=acc(m,Xh7v,Yh7v) if len(Yh7v) else 0.0
        # 0.22：按实际存在的留出集重新归一化权重。24/10x2/点类/7 专项都进入
        # 选模，避免 0.2 在缺少 board 时权重不足 1、选模分数被压扁的问题。
        terms = [(a, 0.25), (d, 0.12), (h, 0.10)]
        if len(va10): terms.append((e, 0.20))
        if len(vaB): terms.append((b, 0.25))
        if len(va24): terms.append((f, 0.18))
        wsum = sum(w for _, w in terms)
        score = sum(v * w for v, w in terms) / wsum
        print(f'  ep{ep+1}/{epochs} 手写验证 {a:.4f}  点类验证 {d:.4f}  '
              f'10x2留出 {e:.4f}  画板留出 {b:.4f}  24留出 {f:.4f}  '
              f'7专项 {h:.4f}  综合 {score:.4f}  lr {opt.param_groups[0]["lr"]:.2e}', flush=True)
        if score>best:
            best,best_state,best_epoch=score,copy.deepcopy(m.state_dict()),ep+1
            best_metrics=dict(hand_val=round(a,4), dot_val=round(d,4),
                              ten_x_two=round(e,4), board=round(b,4),
                              dataset_24=round(f,4), hard7=round(h,4))
    m.load_state_dict(best_state); m.eval()

    torch.save(m.state_dict(),os.path.join(MODELS, 'model.pt'))
    torch.save(m,os.path.join(MODELS, 'model_full.pt'))
    torch.onnx.export(m,torch.zeros(1,1,32,32),os.path.join(MODELS, 'model.onnx'),
        input_names=['input'],output_names=['logits'],opset_version=13,dynamo=False,
        do_constant_folding=True,dynamic_axes={'input':{0:'batch'},'logits':{0:'batch'}})
    cfg=json.load(open(os.path.join(MODELS, 'model_config.json'),encoding='utf-8'))
    cfg['finetuned_on_real_handwriting']=True
    cfg['real_handwriting_val_acc']=round(float(best_metrics.get('hand_val', 0.0)),4)
    cfg['line_aux']=dict(enabled=bool(use_line),weak_crops=int(len(YW)),
        note='统一数据包 人工/ 未分割整行图按已知 8 字符行结构弱切分，1 倍混入训练，提供行内分布辅助')
    cfg['num_classes']=NUM_CLASSES
    cfg['classes']=CLASSES
    cfg['dot_class']=dict(label='.',real_samples=int(len(YD)),
        line_form_crops=int(len(YDL)),
        note='统一数据包 逗号/ 的 16 张人工小数点样本 + 合成字体/手绘点 + 含小数点整行算式经正式 segment 切出的真实形态样本；输出层由 15 类增量扩展')
    cfg['training_data']=('合成字体(16类, 含带横线7变体与抬笔断口7) + 统一数据包(分类/ 精裁单字符、人工/ 整行弱切分辅助、'
                          '逗号/ 小数点、10x2/ 精确框切片) + 24索引集合(24 主图 / 480 分割后切片 / index.jsonl)')
    cfg['version']=VERSION
    cfg['finetune_select_score']=round(best,4)
    cfg['finetune_select_score_weights']='按实际留出集归一：手写0.25 + 点类0.12 + 7专项0.10 + 10x2 0.20 + 画板0.25 + 24 0.18'
    cfg['finetune_mode']='heavy' if HEAVY else 'standard'
    cfg['finetune_epochs']=epochs
    cfg['finetune_lr']=lr
    cfg['finetune_best_epoch']=best_epoch
    cfg['finetune_metrics']=best_metrics
    cfg['preprocess']='preprocess.py: ink_mask -> 0.22 连通域组分字(段内专属mask) + 小图增强 -> make_canvas(小字上采样)'
    cfg['segment']=('0.22 连通域组分字：行投影定行 + 连通域合并同字部件/拆开相邻字 + '
                    '÷/=/小数点结构专用规则 + 去膨胀紧框 + 断笔顶横按同列主笔画归行；'
                    '行带拆开的 ÷ 按横线宽相对间距重组；小图先放大增强；'
                    'legacy=True 可回退 0.2 投影分割')
    cfg['heavy_training']=dict(
        enabled=bool(HEAVY), epochs=epochs, lr=lr, seed=run_seed,
        synth_pool=int(len(Ysyn)), hard7_pool=int(len(Yh7)),
        dot_line_crops=int(len(YDL)),
        note='CPU 强训练：更大合成池、7/小数点/减号重采样、±5° 小角度仿射与形态增强；'
             '逐轮按 8 个留出视角综合选模')
    cfg['classification_weights']=dict(
        status='v0.22 强训练权重',
        finetune_script='src/finetune.py --heavy --epochs=%d --seed=%d' % (epochs, run_seed),
        note='从 0.2 权重出发，在连通域组分字链路 + 扩展 7/小数点/减号重采样上重训；'
             '选模使用手写/点类/7专项/10x2/24 多留出集，按实际存在项归一，不再把缺 board 的 0.25 权重'
             '直接丢掉。')
    cfg['dataset_10x2']=dict(enabled=bool(use_10x2),images=int(len(src10)),
        indexed_crops=int(len(Y10)),train_crops=int(len(tr10)),holdout_crops=int(len(va10)),
        note='统一数据包 10x2/：32 张主图文件名即两行真值，index.jsonl 给出 640 个精确框切片；按 source 分组划分，点类/减号类分层过采样，留出准确率进入选模分数')
    cfg['dataset_24']=dict(enabled=bool(use_24),zip='data/24.zip',images=int(len(src24)),
        indexed_crops=int(len(Y24)),train_crops=int(len(tr24)),holdout_crops=int(len(va24)),
        main_truth_chars=int(sum(len(t) for t in truth24.values())),
        note='24.zip 的主图/分割后切片/索引三元组全部用上；按 source 整图分组，多倍混入微调，7 类分层过采样补带横线/断口 7 变体；主图真值供 eval_24.py 与 seg_train.py 复用')
    cfg['variant_7_crossbar']=dict(enabled=True,module='synth.draw_crossbar_7',
        note='带横线 7 + 抬笔断口 7 双形态；字体 7 叠抖动横线，24 集合的 7 切片再分层过采样')
    cfg['segment_index_policy']=dict(file='models/seg_index.json',train_script='src/seg_train.py',
        note='0.2 投影分割的索引策略仍作为行/列投影参数来源；0.22 新增的连通域组分字、除号重组、小图增强等结构规则在 preprocess.py 中，不依赖该文件')
    json.dump(cfg,open(os.path.join(MODELS, 'model_config.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2)
    rp=os.path.join(DOCS, 'train_report.json')
    if os.path.exists(rp):
        rep=json.load(open(rp,encoding='utf-8'))
        rep['version']=VERSION
        rep.setdefault('finetune',{})['version']=VERSION
        rep['finetune']['dataset_10x2']=dict(images=int(len(src10)),indexed_crops=int(len(Y10)),
            train_crops=int(len(tr10)),holdout_crops=int(len(va10)),
            select_score=round(best,4),
            note='精确框切片按主图分组划分，点类/减号类分层过采样混入微调')
        rep['finetune']['dataset_24']=dict(images=int(len(src24)),indexed_crops=int(len(Y24)),
            train_crops=int(len(tr24)),holdout_crops=int(len(va24)),
            note='24.zip 三元组全部用上，按主图分组，带横线 7 分层过采样')
        rep['finetune']['mode']='heavy' if HEAVY else 'standard'
        rep['finetune']['epochs']=epochs
        rep['finetune']['best_epoch']=best_epoch
        rep['finetune']['metrics']=best_metrics
        json.dump(rep,open(os.path.join(OUT_DIR,'train_report.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2)
    report = dict(version=VERSION, mode='heavy' if HEAVY else 'standard',
                  seed=run_seed, epochs=epochs, lr=lr, best_epoch=best_epoch,
                  select_score=round(best,4), metrics=best_metrics,
                  train_samples=dict(handwritten=int(len(Ytr)),
                                     line_weak=int(len(YW)),
                                     dot_real=int(len(YD)),
                                     synth=int(len(Ysyn)),
                                     hard7=int(len(Yh7)),
                                     dot_line=int(len(YDL)),
                                     ten_x_two=int(len(Y10)),
                                     dataset_24=int(len(Y24)),
                                     board=int(len(YB))),
                  holdout_samples=dict(handwritten=int(len(Yva)),
                                       dot=int(len(Ydv)),
                                       ten_x_two=int(len(va10)),
                                       dataset_24=int(len(va24)),
                                       board=int(len(vaB)),
                                       hard7=int(len(Yh7v))),
                  select_weights='手写0.25 / 点类0.12 / 7专项0.10 / 10x2 0.20 / 画板0.25 / 24 0.18（按实际存在项归一）',
                  note='0.22 heavy: 纯 CPU 重训；连通域组分字后的训练/选模')
    json.dump(report, open(os.path.join(DOCS, 'finetune_report_v022.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=2)
    cm=os.path.join(MODELS, 'class_map.json')
    json.dump({'classes':CLASSES,'num_classes':NUM_CLASSES,
               'note':'索引 = logits 下标；0-9 为数字，10-15 依次为 + - × ÷ = .（小数点）'},
              open(cm,'w',encoding='utf-8'),ensure_ascii=False,indent=2)
    print(f'完成，选模综合分 {best:.4f}，权重已更新')


if __name__=='__main__': main()
