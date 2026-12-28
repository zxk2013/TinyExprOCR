# TinyExpr

> ⚠️ **This version has many known bugs. Use with caution.**（当前版本有很多BUG，请谨慎使用）

TinyExpr is a handwritten math-expression recognizer: trained with PyTorch, served with ONNXRuntime on CPU. It classifies 16 characters: `0123456789+-×÷=.`. The current weights are `v0.11`, built on a lightweight `CharCNN` (~168k parameters). The repository also ships an experimental CTC line-level branch, which is **not finished** and is not used by the default inference path.

中文版：[README.md](README.md)

## Contents

- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Evaluation](#evaluation)
- [Real-World Tests and Known Bugs](#real-world-tests-and-known-bugs)
- [Limitations and Tips](#limitations-and-tips)
- [Reproducing Training](#reproducing-training)
- [License](#license)

## Quick Start

Inference needs only a CPU and three dependencies. Run from the repository root:

```bash
pip install -r requirements.txt
python src/demo.py image.png
```

Example output (using `assets/screenshots/2.png`):

```
模型: models/model.onnx | 版本: v0.11 | 类别: 0123456789+-×÷=. | CPU 推理

[assets/screenshots/2.png]  530×162
  识别: 179+2
```

Add one flag to evaluate the expression as well (`×` and `÷` are converted to `*` and `/`):

```bash
python src/demo.py image.png --calc
# 识别: 179+2
# 计算: 179+2 = 181
```

Common flags:

| Flag | Description |
| --- | --- |
| `--calc` | Evaluate the left side of `=` and check the right side |
| `--debug` | Save a segmentation visualization as `*_debug.png` |
| `--dir ./samples` | Recognize every image in a directory |
| `--verbose` | Print the confidence of each character |
| `--model model.onnx` | Use a different ONNX weight file |

You can also call it from your own Python code:

```python
import sys
sys.path.insert(0, "src")
from demo import Recognizer, imread_any

rec = Recognizer()                      # loads models/model.onnx by default
result = rec.recognize(imread_any("expr.png"))
print(result["text"])                   # lines joined by \n
print(result["lines"])                  # list of strings, one per line
print(result["chars"])                  # char / conf / box / line for each character
```

All paths used by `demo.py` are derived from `src/paths.py`, so they do not depend on the current working directory. No configuration is needed after cloning.

## How It Works

**Model.** Three convolutional stages (16→32→64 channels, BN + ReLU + MaxPool) followed by a fully connected layer. Input is a `1×32×32` grayscale patch (ink = 1, background = 0); output is 16-class logits. With ~168k parameters and a ~0.7 MB ONNX file, a single image takes milliseconds on CPU. Training and inference share `preprocess.py`, keeping preprocessing identical on both sides. The maximum output difference between ONNX and PyTorch is recorded as `onnx_vs_torch_max_diff` in `docs/train_report.json`.

**Multi-character segmentation.** The image is first normalized to black ink on a white background and binarized with Otsu (white-on-black images are inverted automatically). The bounding ROI of the ink is cropped to remove the influence of large empty margins. Characters are then split by horizontal projection (lines) followed by vertical projection (columns), scaled and centered into 32×32 patches, classified one by one, and concatenated. Row and column thresholds are relative to the peak of the projection itself and are computed inside the ROI only. They were calibrated against 640 exact boxes from the 10x2 index set (row 0.08, column 0.01), which fixes the problem of "large margins plus thin strokes cutting a line band through half a character". Projection splitting naturally handles multi-part symbols such as `÷`, `=`, and `+`; overly wide, connected segments are split only at real projection valleys.

**Decimal point.** In some fonts the period renders only 2px wide and gets discarded by the normal column-length threshold. `segment()` therefore admits extremely narrow column segments and adds a baseline check — the ink centroid must lie in the lower half of the line band — to keep real decimal points while filtering out upper noise. The output layer was extended incrementally from 15 to 16 classes (the original 15 class weights were kept; the new class row was initialized with their mean) and then fine-tuned on mixed data, so existing capability was not lost to a from-scratch retrain.

**Over-cut box merging.** Projection splitting tends to cut one character into 2–3 narrow boxes. A data-driven post-processing step fixes this: only when a line produces more boxes than the trigger threshold, adjacent boxes that touch or overlap and are too narrow are merged back, a fresh 32×32 canvas is cropped from the original ink, and the same classifier head is applied with **unchanged weights**. Calibrated on the board domain, the parameters are 32px for a narrow box, 58px for the merged maximum, and a trigger of 7 boxes per line. Short strings, sample images, and synthetic expression lines stay below the trigger and are structurally unaffected — which is why the regression guard shows zero regressions.

**Board domain and second-pass line splitting.** The 10x2 set consists of regular 1200×400 images with 2 lines × 10 characters and fixed line spacing. The web console canvas, by contrast, is 1000×320 free-form writing; two lines may have no empty valley in the horizontal projection, so the projection merges them into one band and the column projection then produces tall boxes containing stacked characters. `preprocess.py` adds a second criterion: within a line band, take the "main-stroke connected components" (height ≥ 0.45× band height, which filters out the dots of `÷`, the two bars of `=`, and decimal points), cluster them by y-center distance, and cut a new line band when that distance exceeds 0.45× the median main-stroke height. Segmentation thus moves from "projection only" to "projection + connected components".

**Training data.** Offline synthesis from system fonts (260 fonts with rotation, shear, scaling, elastic distortion, stroke width, broken strokes, noise, and blur; operators and decimal points also have hand-drawn versions; 205 fonts for training, 55 unseen fonts for validation), plus fine-tuning on manual material: 856 precisely cropped handwritten single characters, 1264 in-line auxiliary crops weakly split from 107 unsegmented line images using their known line structure, 16 real decimal points, and 9244 full-line-form crops (1896 of them dots) produced by the **official `segment()`** from 12 decimal-point expressions.

**10x2 index set.** 32 main images of 1200×400, each with 2 lines × 10 characters; the filename is the ground truth for both lines. The 640 rows of `index.jsonl` give `filename / source / corners` for every crop, linking single characters back to their position in the main image. Iteration must go through `index.jsonl` (some filenames start with `.` and would be missed by `glob`). The 640 crops are split by `source` as a whole into 520 training / 120 holdout, so the 20 crops from one image never cross sets; crops are mixed into the precise-crop stream at 4×, and the `.` and `-` classes are stratified and oversampled another 4×.

**Large-scale board-domain samples.** `board_gen.py` uses real handwritten crops from the 10x2 training split as a glyph library together with synthetic glyphs from the training fonts. It covers a continuous spectrum of six line-spacing scenarios — `single / wide_gap / tight_gap / zero_gap / overlap / three_lines` — with black and white backgrounds in equal halves, sizes 900–1400 × 280–400, and each image carries exact corners and full-line ground truth, structurally identical to 10x2. The training pool has 20622 samples (11752 exact-box crops + 8870 inference-form crops from the official `segment()`), grouped by `source` into 16340 / 4282. Model selection now uses "handwriting holdout 0.30 + dot validation 0.15 + 10x2 holdout 0.25 + board holdout 0.30".

**Calibration method.** Segmentation parameters were not chosen by hand: using the IoU≥0.5 coverage of the 640 exact boxes as a ruler, a grid search over row/column thresholds was run with 15 examples and 48 variants as a regression guard. Over-cut merging parameters were selected on the 32 main 10x2 images, 898 board-domain samples, and 7 real screenshots used as guards.

## Evaluation

The 0.11 board-domain iteration (898 synthetic images + 7 real screenshots; same script and same metric as the weights and segmentation before the board domain was added):

| Metric | 0.10 weights + old segmentation | 0.11 |
| --- | --- | --- |
| Board domain, whole image exactly correct | 30/898 | **52/898** |
| Board domain, whole line exactly correct | 131/1679 | **237/1679** |
| Line count accuracy | 0.6114 | **0.8062** |
| Board domain character accuracy | 0.6741 | **0.8368** |
| GT box coverage (IoU≥0.5) | 0.6165 | **0.7548** |
| Average cuts / ground truth | 14.10 / 13.09 | 15.82 / 13.09 |
| Character accuracy on 32 main 10x2 images | 0.8125 | **0.8406** |
| 640 exact-box crops / dot class | 0.9969 / 0.9355 | 0.9969 / 0.9355 |
| 15 examples / 48 variants | 15/15, 48/48 | 15/15, 48/48 |
| Real screenshots, 6 "certain" ones | 4/6 | 4/6 |

These numbers come from synthetic samples and holdouts. Single-character crop accuracy is high, but whole-image exact-match accuracy remains low: most errors come from segmentation rather than classification. Full experiment records are in `models/model_config.json` and the reports under `docs/`.

## Real-World Tests and Known Bugs

Below are real test screenshots, stored in `assets/screenshots/`. The first three work as expected:

![Test 1](assets/screenshots/1.png)

![Test 2](assets/screenshots/2.png)

![Test 3](assets/screenshots/3.png)

Unfortunately there are still many bugs, and the author ran out of time:

![Test 4](assets/screenshots/4.png)

Characters are too small to be recognized.

![Test 5](assets/screenshots/5.png)

The `.` falls inside the bounding box of `3`, so it is not recognized.

![Test 6](assets/screenshots/6.png)

This variant of `7` was never seen in training, so it is not recognized.

![Test 7](assets/screenshots/7.png)

Various recognition errors.

For this reason the project has **not been given a 1.X version number**. Sorry for publishing a version with so many bugs.

## Limitations and Tips

- Training data is "synthetic fonts + precisely cropped handwritten characters + in-line auxiliary crops from unsegmented line images + real decimal points + 10x2 exact-box crops + 898 board-domain samples". It works best on clear print, neat handwriting, whiteboards, and screenshots.
- When photographing paper, use even lighting, a clean background, clear spacing between characters, and keep the lines as horizontal as possible.
- Severe skew, connected or cursive characters, colored backgrounds or shadows, and very small text noticeably degrade segmentation. Use `--debug` first to check whether the boxes are right.
- `segment()` has already been calibrated for ROI, relative thresholds, second-pass line splitting, and over-cut merging. Further manual tuning of projection thresholds has very little payoff.
- The CTC line-level branch (`src/seq_model.py`, `src/train_seq.py`, `src/eval_seq.py`) was only a parallel experiment: it learns synthetic lines well, but there are too few real lines to transfer, and the guards show regressions. It was **not adopted** — please do not treat it as a usable feature.

## Reproducing Training

```bash
pip install -r requirements-train.txt
python src/train.py        # train the backbone on synthetic data
python src/finetune.py     # fine-tune on manual material and board domain
```

`data/training_data.zip` is the only training image package; `src/paths.py` extracts it automatically to `data/training_data/` on first use. `src/calib_*.py`, `src/eval_*.py`, and `src/board_*.py` are the scripts for segmentation calibration, evaluation, and board-domain data generation respectively.

## License

Released under the **MIT License**.

Copyright (c) 2026 TaishoMaid_JiuHu

The full terms are in [LICENSE](LICENSE) at the repository root. In short: use, copy, modify, merge, publish, distribute, sublicense, and sell are permitted provided the copyright and license notices are kept; the software is provided "as is", without warranty of any kind.
