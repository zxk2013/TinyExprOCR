# TinyExpr

> Current version `0.22`: the segmentation pipeline was rebuilt for the seven reported framing / division-sign / small-image failures, and the classifier was retrained with a CPU-heavy PyTorch run. Full-image exact-match accuracy is still limited — treat this as a **research preview, not a production OCR service**.

TinyExpr recognises handwritten arithmetic expressions. It is trained with PyTorch and runs on CPU via ONNXRuntime. It has 16 character classes (`0123456789+-×÷=.`), with a small `CharCNN` (~168k parameters, 1×32×32 grayscale input).

<!-- -->
The 0.22 release focuses on three concrete things:

1. **Framing**: the default segmenter changed from “projection boxes + completeness padding + box-in-box dot rescue” to “line bands + connected-component glyph grouping”. 0.22 adds division-sign reassembly and small-image upscaling before segmentation. The old projection segmenter is still available as `legacy=True`.
2. **Retraining**: `src/finetune.py --heavy` retrains the classifier with a larger synthetic pool, an extra `7` pool (cross-bar and pen-lift variants), dot/minus oversampling, and batch affine augmentation (±5°).
3. **Regression tests**: `tests/test_v022.py` turns the reported failures into 11 clean synthetic tests.

Chinese README: [README.md](README.md)

## Contents

- [Quick start](#quick-start)
- [0.22 fixes at a glance](#022-fixes-at-a-glance)
- [Comparison figures](#comparison-figures)
- [Implementation notes](#implementation-notes)
- [Heavy training in 0.22](#heavy-training-in-022)
- [Results](#results)
- [Limitations](#limitations)
- [Reproduce training and tests](#reproduce-training-and-tests)
- [History: 0.2](#history-02)
- [License](#license)

## Quick start

Inference only needs CPU:

```bash
pip install -r requirements.txt
python src/demo.py image.png
```

Example output (`assets/screenshots/2.png`):

```text
模型: models/model.onnx | 版本: v0.22 | 类别: 0123456789+-×÷=. | CPU 推理

[assets/screenshots/2.png]  530×162
  识别: 179+2
```

Web drawing board / image upload UI:

```bash
python src/guidemo.py
```

Useful flags:

| Flag | Purpose |
| --- | --- |
| `--calc` | Evaluate the left-hand side of an expression and check the right-hand side |
| `--debug` | Save box visualisation to `*_debug.png` |
| `--dir ./samples` | Process every image in a directory |
| `--verbose` | Print per-character confidence |
| `--model model.onnx` | Use another ONNX file |

Use it from Python:

```python
import sys
sys.path.insert(0, "src")
from demo import Recognizer, imread_any

rec = Recognizer()
result = rec.recognize(imread_any("expr.png"))
print(result["text"])    # lines separated by \n
print(result["lines"])   # list of line strings
print(result["chars"])   # char / conf / box / line
```

## 0.22 fixes at a glance

| # | Reported failure | Root cause in 0.2 | 0.22 fix |
| --- | --- | --- | --- |
| 1 | A decimal dot under the lower-left of `4` was missed | Padded character boxes swallowed the dot; the box-in-box dot classifier had low recall | No padding; each connected component belongs to one character; dots inside a digit’s column become their own group; baseline filtering at line level |
| 2 | One dot between `4` and `5` was framed twice | Overlapping padded boxes; the box-in-box pass cut the same dot again in a neighbour’s box | Exclusive per-character canvases; one physical dot has one box |
| 3 | Adjacent digits merged into one box | Column projection merges whenever column spans overlap | Connected-component glyph grouping: merge parts of one glyph, split distinct main strokes by x-centre |
| 4 | Extra boxes around stray strokes / top bars of `7` | Row projection treated pen-lift gaps as new lines; band edges also cut connected components | Merge tiny bands; never slice a component at a row edge; reassign boundary fragments to the same-column body glyph; filter dot-like debris above/below the line baseline |
| 5 | Cross-bar `7` read as `+` and `-` | The top bar became its own glyph and the main stroke became another row | Boundary reassignment + same-glyph merging; extra cross-bar / pen-lift `7` training pool |
| 6 | `÷` split into two dots and a minus | Dots and bar landed in separate row bands under projection/secondary cuts | Reassemble as `÷` when dot-to-bar centre distance ≤ 1.0×bar width, dot-to-dot centre distance ≤ 1.8×bar width, and the three parts share a column; much larger spacing stays three separate characters |
| 7 | Small images lose decimal points | At low resolution a dot is 1–3px and area/threshold filtering removes or fuses it | If the longest side ≤ 400px and glyph height < 128px, upscale 2–6×, use a stricter 0.55×Otsu threshold to separate close ink, segment, then map boxes back to the original image |

The automatic tests are in `tests/test_v022.py` (11 cases).

## Comparison figures

These are the saved **0.2 → 0.22** comparison figures. The inputs are the clean controlled reproductions in `tests/test_v022.py`, not the user’s original screenshots. The before column runs the 0.2 projection segmenter + 0.2 ONNX; the after column runs the 0.22 segmenter + 0.22 ONNX. The old ONNX is kept at `assets/models/model_v0.2.onnx` and the figures can be regenerated with `src/make_v022_compare.py`:

![0.2 vs 0.22: the five original framing issues](assets/screenshots/v022_compare_a.png)

![0.2 vs 0.22: division sign and small images](assets/screenshots/v022_compare_b.png)

Row 8 is a counter-example: when dots and a minus are genuinely far apart, 0.22 keeps three separate characters instead of forcing a division sign.

## Implementation notes

**Model.** Three convolutional stages (16→32→64 channels with BN/ReLU/MaxPool) and a 128-unit classifier head, 16 logits. Training and inference share `preprocess.py`.

**Lines.** Otsu binarisation normalises the image to black ink on white; horizontal projection produces text bands. A second pass splits vertically-overlapping rows by the y-centres of main-stroke components. Tiny bands without a full-height character are merged into the nearest real line instead of becoming their own row.

**Connected-component glyph grouping (0.22 default).** Column projection now only proposes rough column groups; actual characters are resolved inside each group:

- multiple components of one glyph are merged: the two bars of `=`, the bar and two dots of `÷`, detached top bars/cross-bars of `7`, separate `+`/`×` strokes;
- distinct neighbouring glyphs are split by their main components (the classic case is `2` and `3` sharing a projection column);
- decimal dots become independent characters, not part of a digit’s canvas;
- the dots of `÷` are structurally guarded against becoming decimal points, and `=` is not split into two minus signs;
- each recognition canvas contains only the components of its own character.

**Tight boxes.** The 0.2 completeness padding is gone. Padding swallowed dots, and the box-in-box pass then produced misses and duplicate frames; tight, component-owned canvases remove that cycle.

**Row edges and fragments.** Row edges never cut through a connected component. A short component near a row boundary (for example the detached top bar of a `7`) follows the body glyph it overlaps horizontally. Standalone dots are accepted only near the baseline of their own line.

**Division reassembly (0.22).** When the dots and bar of `÷` are split into three boxes by row bands, they are rejoined using bar width as the scale: dot-centre to bar-centre ≤ 1.0×bar width, top-dot to bottom-dot centre ≤ 1.8×bar width, and all parts share the same column. Spacing larger than that remains a separate dot / minus / dot layout, so the fix does not blindly merge genuine multi-character layouts.

**Small-image enhancement (0.22).** For images whose longest side is ≤ 400px and whose glyph height is < 128px, the image is upscaled 2–6× and segmented with a stricter 0.55×Otsu threshold so dots that were only 1–2 grey pixels apart from a digit become separate components again. Boxes are mapped back to original-image coordinates.

**Legacy path.** `preprocess.segment(gray, legacy=True)` and `python src/eval_24.py --legacy` reproduce the 0.2/0.11 projection segmenter for controlled comparisons.

## Heavy training in 0.22

There was no usable CUDA device here (`torch.cuda.is_available() == False`; the GT 740M is outside current PyTorch CUDA support), so this was a CPU-heavy run with the same 16-class architecture.

```bash
python src/finetune.py --heavy --epochs=18 --seed=20261227
```

| Item | 0.22 heavy setting |
| --- | --- |
| Environment | PyTorch 2.16.0+cpu, 4-core CPU, ONNX re-exported |
| Optimiser | AdamW, initial lr `3e-4`, 18-epoch cosine decay, batch 128, label smoothing 0.05 |
| Online augmentation | Existing shift/intensity/salt noise + batch affine: ±5°, scale 0.92–1.08, translation ±1.5 px |
| Synthetic pool | 7200 samples (450/class, higher cross-bar `7` probability) |
| `7` specialist pool | 3000 cross-bar + pen-lift-gap `7` samples; 240 unseen-font validation samples |
| Decimal-point line samples | 9666 (1950 dot class), cut by the production `segment()` at training time |
| 24 index | 380 train / 100 holdout crops, grouped by source image |
| 10x2 | 520 train / 120 holdout crops, grouped by source image |
| Handwritten / line-weak / real dots | 685 train / 171 val; 1264; 16 |
| Board domain | `data/board_samples.zip` is absent on this machine; skipped, and selection weights are normalised over available holdouts |
| Selection | handwriting 0.25 / dots 0.12 / `7` 0.10 / 10x2 0.20 / 24 0.18 (plus board 0.25 when available) |

Best epoch **3**, composite selection score **0.9798**.

| Holdout | v0.2 weights | 0.22 heavy |
| --- | --- | --- |
| Handwritten characters | 0.9825 | 0.9766 |
| Dot validation (unseen fonts) | 0.9688 | 0.9938 |
| 7 specialist: cross-bar/gap (unseen fonts) | 0.8583 | 0.9625 |
| 10x2 crops | 0.9667 | 0.9750 |
| 24 crops | 0.9800 | 0.9900 |
| Normalised selection score | 0.9617 | 0.9798 |


The heavy run finished before the 0.22 release; 0.22 only adds segmentation rules (`÷` reassembly and small-image enhancement) and does not retrain the classification head again.

## Results

**24 index set (24 main images / 480 exact boxes)**

| Metric | v0.2 weights + old segmenter | v0.2 weights + 0.22 segmenter | 0.22 weights + 0.22 segmenter |
| --- | --- | --- | --- |
| Full-image exact | 1/24 | 4/24 | 4/24 |
| Line exact | 3/52 | 15/49 | 16/49 |
| Line character accuracy | 0.5565 | 0.8199 | 0.8223 |
| GT box coverage (IoU≥0.5) | 0.4292 | 0.5500 | 0.5500 |
| Cut boxes / GT boxes | 377 / 480 | 491 / 480 | 491 / 480 |
| Isolated-dot precision (hits / boxes) | — | 0.849 (28/33) | 0.849 (28/33) |
| Dots falsely cut inside ÷ | — | 1 | 1 |

**10x2 set (32 main images / 640 exact boxes)**

| Metric | v0.2 weights + old segmenter | v0.2 weights + 0.22 segmenter | 0.22 weights + 0.22 segmenter |
| --- | --- | --- | --- |
| Full-image exact | 0/32 | 4/32 | 5/32 |
| Line exact | 2/71 | 19/65 | 20/65 |
| Line character accuracy | 0.6071 | 0.8085 | 0.8089 |
| GT box coverage (IoU≥0.5) | 0.5297 | 0.6484 | 0.6484 |
| Cut boxes / GT boxes | 779 / 640 | 704 / 640 | 704 / 640 |
| Isolated-dot precision (hits / boxes) | — | 0.512 (21/41) | 0.512 (21/41) |
| Dots falsely cut inside ÷ | — | 7 | 7 |

The line-exact denominator varies with the number of predicted lines, so the columns do not share one fixed line set; all three columns use the same `src/eval_v022.py` protocol. The old 0.2 README number `0.7267` came from the old `eval_24.py` zip-pairing protocol (missing lines were not scored as empty), so it is not comparable to this table; here missing lines count as empty, which is why the old column is lower while all three columns share one yardstick.


On the 24 set, 0.22 emits 33 isolated dot boxes and matches 28 (precision 0.849, 1 dot falsely cut from ÷); on 10x2 it emits 41 and matches 21 (precision 0.512, 7 false ÷ dots). Dot precision is still well below overall character accuracy and is the clearest data gap for the next iteration.

**Fixed cases.** The 11 tests in `tests/test_v022.py` cover a dot inside a digit’s column, one dot near the next digit, overlapping `2`/`3`, a pen-lift `7` in two lines, a cross-bar `7`, a split `÷`, a genuinely far dot/minus/dot control, whole `÷`/`=` symbols, a small image with a decimal point, the legacy path, and the version:

```bash
python -m unittest discover -s tests -v
```

**About the old screenshots.** `assets/screenshots/1-3.png` are debug overlays with red/green boxes and red labels, not clean model inputs. The old result for `3.png` (`288`) was itself wrong, so 0.22 does not use it as a “no regression” guard. Clean synthetic tests plus the 24/10x2 index sets constrain segmentation quality.

## Limitations

- Training data: synthetic fonts (including cross-bar / pen-lift-gap `7`), tightly cropped handwritten characters, weakly split line crops, and 10x2/24 index crops. The 898 board samples described in the 0.2 README are not present here.
- **Heavy cursive joining** can put two characters into one connected component. Projection valleys are still only a heuristic; a few 24-set samples with a `4` touching the bar of `÷` remain wrong.
- **Closely overlapping text lines** or large skew can still fool the secondary line split. Full-image exact match on the extremely overlapping 10x2 handwriting set is still low.
- A few dot-like stroke fragments above/below a line can still be framed as extra `.` characters; read the dot precision column in the report rather than only overall character accuracy.
- The `÷` reassembly vs. “genuinely far dots + minus” decision is a heuristic relative to bar width; very loosely written dots may still be treated as separate characters, or a tight three-character layout may be grouped as `÷`.
- On extremely small images (e.g. a 55×150px image whose dot is already under 2px) the information may be gone; the 0.22 small-image path fixes cases where the dot still exists but is lost to thresholds or near-ink fusion.
- For photos, keep the background clean, lighting even, characters separated, and writing horizontal. Run with `--debug` to inspect framing.
- This is a **research preview**; do not use it for production or unattended services.
- The CTC line-level branch (`src/seq_model.py`) is still experimental and unused.

## Reproduce training and tests

```bash
pip install -r requirements-train.txt
python src/finetune.py --heavy --epochs=18 --seed=20261227
python -m unittest discover -s tests -v
python src/eval_v022.py                 # 24 + 10x2, writes docs/eval_v022_report.json
python src/eval_24.py                   # 24, writes docs/eval_24_report.json
python src/eval_v022.py --legacy        # old projection segmenter
python src/make_v022_compare.py         # regenerate the 0.2 → 0.22 figures above
```

`finetune.py` overwrites `models/model.pt`, `models/model_full.pt`, `models/model.onnx` and refreshes `models/model_config.json`; `docs/finetune_report_v022.json` stores this run’s settings and selection metrics. `src/eval_v022.py --model` accepts an older ONNX file for like-for-like comparisons; `src/make_v022_compare.py` expects `assets/models/model_v0.2.onnx` and the current model.

## History: 0.2

0.2 introduced `data/24.zip` (24 main images / 480 exact crops / `index.jsonl`), the `models/seg_index.json` projection policy, and the box-in-box dot discriminator. That padding and the rescue pass caused the framing failures fixed in 0.22. Historical reports remain in `docs/`. Old screenshots `4.png`, `5.png`, `6.png`, `7.png` and `*-0.2.png` are kept for reference.

## License

MIT License. Copyright (c) 2026 TaishoMaid_JiuHu. See [LICENSE](LICENSE).
