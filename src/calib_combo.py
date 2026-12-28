# -*- coding: utf-8 -*-
"""把「投影参数最优项」与「过切框合并」叠加，验证多字准确率能否再进一步。"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
ASSETS = os.path.join(ROOT, "assets")
DATA = os.path.join(ROOT, "data")
DOCS = os.path.join(ROOT, "docs")
OUT_DIR = os.path.join(ROOT, "outputs")
DATA_DIR = os.path.join(DATA, "training_data")
from paths import ensure_data
ensure_data()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib_multichar as MC
import calib_merge as MG
from demo import Recognizer

rec = Recognizer()
# 单参数扫描前几名
PARAM_VARIANTS = [
    ('base', {}),
    ('max_gap0', dict(max_gap=0)),
    ('flat_h0.4', dict(flat_h=0.4)),
    ('max_gap2', dict(max_gap=2)),
    ('merge_gap0.14', dict(merge_gap=0.14)),
    ('max_gap0+flat_h0.4', dict(max_gap=0, flat_h=0.4)),
]
MERGE_VARIANTS = [
    ('no_merge', dict(alpha=0, beta=0.0, gamma=0.0, trigger=99)),
    ('m1', dict(alpha=0, beta=0.35, gamma=1.0, trigger=10)),
    ('m2', dict(alpha=0, beta=0.35, gamma=1.3, trigger=10)),
    ('m3', dict(alpha=4, beta=0.35, gamma=1.0, trigger=9)),
    ('m4', dict(alpha=4, beta=0.35, gamma=1.3, trigger=10)),
]

out = []
for pn, pd in PARAM_VARIANTS:
    p = dict(MC.BASE); p.update(pd)
    base = MC.mk_segment(p)
    # calib_merge 的包装器默认调用 BASE_SEG，这里临时替换为其模块级引用
    MG.BASE_SEG = base
    for mn, mp in MERGE_VARIANTS:
        seg = MG.make_merged_segment(mp)
        e = MC.eval_main(rec, seg)
        s15, s48 = MC.guard(rec, seg)
        e.update(param_variant=pn, merge_variant=mn, params=p, merge=mp,
                 samples15=s15, variants48=s48)
        out.append(e)
        flag = 'OK' if (s15 == 15 and s48 == 48) else '回退'
        print(f"{pn:22s} {mn:10s} char {e['char']:.4f} cover {e['cover']:.4f} "
              f"cuts {e['avg_cuts']:.2f} 过切{e['over']} 漏切{e['under']} 全对{e['full']}/32 "
              f"护栏{s15}/15 {s48}/48 {flag}", flush=True)

json.dump(out, open(os.path.join(OUT_DIR, 'calib_combo.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
safe = [x for x in out if x['samples15'] == 15 and x['variants48'] == 48]
safe.sort(key=lambda x: x['char'], reverse=True)
print('\n最优无回退组合:')
for x in safe[:5]:
    print(' ', x['param_variant'], x['merge_variant'], x['char'], x['cover'], x['avg_cuts'],
          '全对', x['full'], '/32')
