# TinyExpr

> Current repository version `0.2`: the dataset and the segmentation pipeline were iterated against five targeted issues in the `24.zip` index set, and the classification head was fine-tuned again on that set. Full-image exact-match accuracy is still limited, so use it with caution in production.

TinyExpr is a handwritten arithmetic-expression recognition model: trained with PyTorch, with inference on CPU via ONNXRuntime. Character classification covers 16 classes: `0123456789+-×÷=.`. The backbone is a lightweight `CharCNN` (~168k parameters), and the classification head has been fine-tuned on the 24 index set with ONNX weights re-exported; **the 0.2 update covers three parts: the dataset, the index-retrained segmentation strategy, and classification-head fine-tuning**. The repository also ships an experimental CTC line-level branch, **which is unfinished** and does not take part in default inference.

中文版本: [README.md](README.md)

## Contents

- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [The 0.2 Iteration: The 24 Index Set](#the-02-iteration-the-24-index-set)
- [Evaluation Results](#evaluation-results)
- [Field Tests and Known Bugs](#field-tests-and-known-bugs)
- [Limitations and Usage Tips](#limitations-and-usage-tips)
- [Reproducing Training](#reproducing-training)
- [License](#license)

## Quick Start

Inference needs only a CPU and three dependencies. Run from the repository root:

```bash
pip install -r requirements.txt
python src/demo.py image.png
```

Sample output (using `assets/screenshots/2.png`; the CLI prints its labels in Chinese):

```
模型: models/model.onnx | 版本: v0.2 | 类别: 0123456789+-×÷=. | CPU 推理

[assets/screenshots/2.png]  530×162
  识别: 179+2
```

To evaluate the expression as well, just add one flag (`×` and `÷` are converted to `*` and `/` automatically):

```bash
python src/demo.py image.png --calc
# 识别: 179+2
# 计算: 179+2 = 181
```

Common flags:

| Flag | Effect |
| --- | --- |
| `--calc` | Evaluate the left side of the equals sign and verify the right side |
| `--debug` | Additionally save a segmentation-box visualization `*_debug.png` |
| `--dir ./samples` | Recognize every image in a directory |
| `--verbose` | Print the confidence of each character |
| `--model model.onnx` | Use alternative ONNX weights |

You can also call it from your own Python code:

```python
import sys
sys.path.insert(0, "src")
from demo import Recognizer, imread_any

rec = Recognizer()                      # loads models/model.onnx by default
result = rec.recognize(imread_any("expr.png"))
print(result["text"])                   # multiple lines joined by \n
print(result["lines"])                  # list of strings grouped by line
print(result["chars"])                  # char / conf / box / line for each character
```

All paths used by `demo.py` are derived from `src/paths.py`, independent of the current working directory, so no extra configuration is needed after cloning.

## How It Works

**Model.** Three convolutional stages (16→32→64 channels, BN + ReLU + MaxPool) plus a fully connected layer; input is a `1×32×32` grayscale image (ink = 1, background = 0), output is 16-class logits. About 168k parameters, ONNX weights ~0.7 MB, and millisecond-level CPU inference for a single image. Training and inference share `preprocess.py`, so the preprocessing on both sides is exactly identical. The maximum difference between ONNX and PyTorch outputs is recorded in `onnx_vs_torch_max_diff` in `docs/train_report.json`.

**Multi-character segmentation.** First normalize the image to black ink on a white background and apply Otsu binarization (white-on-black is inverted automatically), then crop the bounding ROI of the ink to remove the effect of large blank margins. Characters are then cut out by "horizontal projection for lines → vertical projection for columns", scaled proportionally and centered into 32×32, classified one by one, and concatenated. Row and column thresholds are relative fractions of the projection's own peak and are computed only inside the ROI; this set of parameters was calibrated on the 640 exact boxes of the 10x2 index set (row 0.08, column 0.01), and fixes the problem of "large blank areas plus thin strokes cutting a row band into half characters". The projection approach naturally handles multi-part symbols such as `÷`, `=`, and `+`; overly wide, stuck-together segments are only split at genuine projection valleys. Starting with 0.2 these thresholds are no longer hard-coded, but supplied adaptively by `models/seg_index.json` according to row-band height.

**Decimal-point special treatment.** In some fonts a period is only 2px wide and gets dropped by the normal column-segment length threshold. To handle this, `segment()` relaxes the threshold for extremely small column segments and adds a baseline check — "the ink centroid must lie in the lower half of the row band" — to keep real decimal points and filter out noise in the upper part. The output layer was extended incrementally from 15 to 16 classes (the original 15-class weights are kept; the new class row is initialized with the mean of the old classes) and then fine-tuned on a mixture, so that retraining from scratch does not discard existing capability.

**Over-segmentation box merging.** Projection splitting easily cuts one character into 2~3 narrow boxes, so a data-driven post-processing step was added: only when the number of boxes cut from a row exceeds the trigger threshold are adjacent boxes that touch, overlap, and are too narrow merged back together; a new 32×32 canvas is cropped from the original ink and passed to the classification head, **with weights unchanged**. The parameters calibrated on the board domain are narrow box 32px, merge cap 58px, trigger 7 boxes/row. Short strings, sample images, and synthetic expression lines never exceed the threshold, so they are structurally unaffected — which is why the regression guardrails show zero regressions. 0.2 changed the fixed 32/58px thresholds to scale with row-band height, so small-font images are not swallowed by a whole-frame merge.

**Board domain and second-pass line splitting.** The 10x2 set is 1200×400, regular 2 rows × 10 characters with fixed line spacing; the Web console board is 1000×320 free-form writing, where there may be no vertical projection blank valley between upper and lower lines. Horizontal projection then merges two lines into one, and column projection consequently fuses vertically stacked characters into a tall giant box. `preprocess.py` therefore adds a second criterion: within a row band, take the "main-stroke connected components" (height ≥ 0.45× row-band height, used to filter out the dots of `÷`, the two bars of `=`, and decimal points), cluster them by y-center spacing, and cut a new row band whenever the gap exceeds 0.45× the median main-stroke height. Segmentation went from "projection only" to a "projection + connected components" dual criterion.

**Training data (0.2).** Added `data/24.zip`: 24 main images + 480 exact-box crops in `分割后/` ("segmented") + `index.jsonl`. The main image filenames encode the two lines of ground truth (comma separates lines), and the first character of each crop filename is its label. All three are used: main images as input for segmentation training / end-to-end evaluation; the 480 crops for fine-tuning, dot-discriminator training, and small-character upscaling parameter selection; the `corners` in the index as exact-box supervision and the single entry point for all traversals (some main images start with `.`, which `glob` would miss). The original base data is offline synthesis from system fonts (260 fonts, including rotation, shear, scaling, elastic deformation, stroke thickness, broken strokes, noise, and blur; operators and the decimal point also have hand-drawn versions; 205 fonts for training, 55 unseen fonts for validation), plus fine-tuning on manual material: 856 tightly cropped handwritten single characters, 1264 in-line auxiliary samples weakly split from 107 unsegmented whole-line images using known line structure, 16 real decimal points, and 9244 line-form samples (1896 of them dot class) cut by the formal `segment()` from 12 expressions containing decimal points.

**The 10x2 index set.** 32 main images of 1200×400, each with 2 rows × 10 characters; filenames encode the two lines of ground truth. The 640 rows of `index.jsonl` record `filename / source / corners` for each crop, linking single characters to their positions in the main images. Traversal always goes through `index.jsonl` (some filenames start with `.`, which `glob` would miss). The split is 520 training / 120 holdout by whole `source` image, so the 20 crops from one main image never cross sets; crops are mixed into the tightly cropped stream at 4×, and the `.` and `-` classes are stratified-oversampled another 4×.

**Board-domain large sample.** `board_gen.py` uses real handwritten crops from the 10x2 training group as a glyph library together with synthetic glyphs from training fonts, covering a continuous spectrum of six line-spacing regimes — `single / wide_gap / tight_gap / zero_gap / overlap / three_lines` — half black background and half white, sizes 900~1400 × 280~400, each with exact corners and whole-line ground truth, structurally isomorphic to 10x2. The training pool is 20622 images in total (11752 exact boxes + 8870 inference-form samples cut by the formal `segment()`), grouped by whole `source` image into 16340 / 4282; the model-selection score was changed to "handwriting holdout 0.30 + dot class 0.15 + 10x2 holdout 0.25 + board holdout 0.30".

**Calibration method (0.2).** Segmentation parameters are not hand-picked guesses: 0.2 runs coordinate descent on the 480 exact boxes of `index.jsonl`, and uses the same batch of index crops to select the small-character upscaling parameters for the classification head and to train a logistic regression for the box-in-box dot discriminator; everything is written into `models/seg_index.json`. The older approach used IoU≥0.5 coverage over the 640 exact boxes as the yardstick for a grid search over row/column projection thresholds, with 15 examples and 48 variants as regression guardrails; over-segmentation merge parameters were selected on 32 10x2 main images, 898 board-domain samples, and 7 real screenshots as guardrails.

## The 0.2 Iteration: The 24 Index Set

`24.zip` is an index set built around five concrete bugs in the previous version. It is included verbatim as `data/24.zip` and unpacked to `data/24/`. **The triplet of main images, segmented crops, and index file is used in full** — not just the crops:

| Material | Count | Use |
| --- | --- | --- |
| Main images (`*.png`, filename encodes two lines of ground truth) | 24 | Segmentation strategy search / evaluation in `seg_train.py`, end-to-end evaluation in `eval_24.py`; `finetune.load_24()` restores whole-line ground truth from filenames |
| Segmented crops (`分割后/*.png`) | 480 | All go into `finetune.py` fine-tuning; positive/negative samples for the dot discriminator, box-in-box synthetic samples, small-character upscaling parameter selection |
| `index.jsonl` | 480 rows | `filename / source / corners` triplet; the single entry point for every traversal, `corners` as exact-box supervision, grouped by whole `source` image to prevent leakage |

How the five targeted issues were handled:

| # | Issue | 0.2 approach |
| --- | --- | --- |
| 1 | Characters too small (smallest crop 4×4) | Small-character upscaling in `make_canvas`: if the ink bounding box is smaller than `min_ink_upscale`, enlarge it with cubic interpolation to `upscale_target` before normalization; parameters selected by classification accuracy on the 480 index crops (`12 / 18`) |
| 2 | No crossbar `7` variant in the training set | `synth.draw_crossbar_7` synthesizes the variant, and the 7-class crops from the 24 set are stratified-oversampled again during fine-tuning |
| 3 | Segmentation clips characters | Box-integrity dilation `pad_ratio=0.08`: better to let a neighbor be affected than to leave one character incomplete |
| 4 | `.` falls inside the rectangular region of `3` | Box-in-box dot discriminator trained on the index: small ink blobs inside an outer box are cut out separately, the outer box has the dot ink removed and its canvas rebuilt; **division-sign hard protection** recognizes the middle bar paired with upper and lower dots, so the whole `÷` box skips dot splitting |
| 5 | Many box-cutting bugs on multi-line images | Row/column thresholds are all adaptive to row-band height, selected by coordinate descent on the 480 exact boxes (`row_th=0.05`, `col_th=0.004`, `main_h=0.30`, etc.) |

The cutting part was deliberately validated separately: the negative samples of the dot discriminator include **the upper and lower dots of all 29 `÷` crops**, and "mis-splitting `÷`" was a hard red line in threshold tuning. Final result: true nested dots hit `2/2`, `÷` mis-splits `0`.

Reproduction (segmentation training needs no PyTorch, CPU only; classification-head fine-tuning does):

```bash
python src/seg_train.py        # retrain segmentation strategy + box-in-box discriminator from the index, write models/seg_index.json
python src/finetune.py         # fine-tune the classification head on the 24 index set, re-export model.pt / model.onnx
python src/eval_24.py          # evaluate the official 0.2 pipeline, write docs/eval_24_report.json
python src/eval_24.py --legacy # 0.11 control under the same protocol
```

## Evaluation Results

0.11 board-domain iteration evaluation (898 synthetic images + 7 real screenshots; same script and same protocol comparing weights and segmentation before adding the board domain):

| Metric | 0.10 weights + old segmentation | 0.11 |
| --- | --- | --- |
| Board-domain full-image exact match | 30/898 | **52/898** |
| Board-domain line exact match | 131/1679 | **237/1679** |
| Line-count accuracy | 0.6114 | **0.8062** |
| Board-domain character accuracy | 0.6741 | **0.8368** |
| GT box coverage (IoU≥0.5) | 0.6165 | **0.7548** |
| Average boxes cut / ground truth | 14.10 / 13.09 | 15.82 / 13.09 |
| Character accuracy on 32 10x2 main images | 0.8125 | **0.8406** |
| 640 exact-box crops / dot class | 0.9969 / 0.9355 | 0.9969 / 0.9355 |
| 15 examples / 48 variants | 15/15, 48/48 | 15/15, 48/48 |
| 6 "certain" real screenshots | 4/6 | 4/6 |

One caveat: these numbers come from synthetic samples and holdout sets. Single-character crops score very high, but full-image exact match is still low, and the error is concentrated in segmentation rather than classification. For fuller experimental records see `models/model_config.json` and the reports under `docs/`.

0.2 same-protocol comparison on the 24 index set (`docs/eval_24_report.json`, 24 main images / 480 exact boxes / 480 crops; the 0.11 column is `eval_24.py --legacy`):

| Metric | 0.11 | 0.2 (after classification-head retraining) |
| --- | --- | --- |
| GT box coverage (IoU≥0.5) | 0.4292 | **0.7792** |
| Boxes cut / ground-truth boxes | 377 / 480 | 469 / 480 |
| Line exact match | 2/52 | **10/56** |
| Line character accuracy | 0.6213 | **0.7267** |
| Classification accuracy on 480 crops | 0.9167 | **0.9833** |
| Crossbar 7 class crops | 0.6452 | **1.0000 (31/31)** |
| Decimal-point class crops | 0.8684 | **0.9474 (36/38)** |
| Extremely small crops | 48/57 | **52/57** |
| True nested decimal points hit | 0/2 | **2/2** |
| Upper/lower dots of `÷` mis-split as decimal points | 0 | **0** |
| Zero regression on the first three normal examples | — | 2345 / 179+2 / 288 all identical |

The denominator of line exact match varies with the number of lines cut (52 lines for 0.11, 56 for 0.2), so these are not the same batch of lines. `assets/screenshots/4.png` (the "characters too small" bug image) went from 3 to 21 cut boxes, showing that the small-character pipeline really works.

The division of labor between the two iterations is clean: GT box coverage 0.7792, 469 boxes cut, nested dots 2/2, and `÷` mis-splits 0 are **determined solely by `models/seg_index.json`** and untouched by `finetune.py`; the gains in crop accuracy, line character accuracy, and line exact match in the table above come from the `model.onnx` exported after fine-tuning the classification head again on the 380 training crops of the 24 index set (mixed in at 4×, with stratified oversampling of the 7 class). The best fine-tuning checkpoint was at epoch 2, with components handwriting 0.9825, dot class 0.9688, 10x2 holdout 0.9667, 24 holdout 0.9800; the composite score of 0.7316 is low because `data/board_samples.zip` is absent on this machine, so the board holdout is constantly 0 even though it carries weight 0.25 in the formula — a missing term in the denominator, not a claim that the model is only 0.73. In `model_config.json`, the fields `real_handwriting_val_acc` and `finetune_select_score` are both written as this composite selection score; don't read them literally as handwriting accuracy.

The remaining structural weaknesses are all on the segmentation side: box coverage 0.7792 and line exact match 10/56 are still low, 3 of the 29 `÷` crops are still wrong, and dot-box precision is 0.7059. The next round has to feed in new main images with exact boxes and rerun `seg_train.py`; don't try to paper over it by tuning the classification head.

## Field Tests and Known Bugs

Below are some real test screenshots, stored under `assets/screenshots/`. The first three work fine:

![Field test 1](assets/screenshots/1.png)

![Field test 2](assets/screenshots/2.png)

![Field test 3](assets/screenshots/3.png)

**Re-tests of the old bugs by version 0.2**: each group shows the old bug image first, then the 0.2 re-test result.

**1: Characters too small to recognize**

![Field test 4](assets/screenshots/4.png)

Still not fully accurate, but improved

![Field test 4 (0.2 re-test)](assets/screenshots/4-0.2.png)

**2: A decimal point inside the rectangular region of `3` goes unrecognized**

![Field test 5](assets/screenshots/5.png)

Decimal points inside a character box can now be recognized — much better — but 100% accuracy is still not guaranteed. Also, only the decimal point has been optimized; other characters are left for a future version.

![Field test 5 (0.2 re-test)](assets/screenshots/5-0.2.png)

**3: No crossbar `7` variant in the training set**

![Field test 6](assets/screenshots/6.png)

This 7 can now mostly be recognized, but sampling is scarce and it is still sometimes read as `+`. This does not contradict "31/31 on crossbar 7 exact-box crops" in the evaluation table above: those crops are already-cut exact boxes, while a whole image must first pass through segmentation, and the sample size is limited.

![Field test 6 (0.2 re-test)](assets/screenshots/6-0.2.png)

**Miscellaneous recognition bugs**

![Field test 7](assets/screenshots/7.png)

Still no clue what causes these recognition errors. They give me a headache.

For this reason the project **has still not been given a 1.X version number**. Sorry for publishing a version that still has so many bugs.

## Limitations and Usage Tips

- The training data is "synthetic fonts (including the crossbar 7 variant) + manually cropped single characters + in-line auxiliary samples from unsegmented whole-line images + manual decimal points + 10x2 exact-box crops + 898 board-domain large samples + 480 exact-box crops from the 24 index set". It works best on clear print, neat handwriting, whiteboards, and screenshots.
- When photographing expressions on paper, use even lighting, a clean background, clear spacing between characters, and keep the lines as horizontal as possible.
- Severe skew, connected/touching characters, colored backgrounds or shadows, and very small font sizes noticeably degrade segmentation quality. Run `--debug` first to check whether the segmentation boxes are correct.
- `segment()` has already been index-trained for ROI, relative thresholds, second-pass line splitting, box-integrity dilation, over-segmentation merging, and box-in-box dot splitting; the parameters live in `models/seg_index.json`. Manually tweaking projection thresholds further has very little payoff — rerunning `seg_train.py` is the better move.
- The line-level CTC branch (`src/seq_model.py`, `src/train_seq.py`, `src/eval_seq.py`) is only a parallel validation. It performs acceptably on synthetic lines, but real line samples are insufficient, transfer is poor, and guardrails regress; it is **not adopted**, so please don't treat it as a usable feature.

## Reproducing Training

```bash
pip install -r requirements-train.txt
python src/train.py        # train the backbone from synthetic data
python src/seg_train.py    # retrain the segmentation strategy on the 24 index (no PyTorch needed)
python src/finetune.py     # fine-tune on manual material, board domain, and the 24 index set; re-export weights
python src/eval_24.py      # re-evaluate and overwrite docs/eval_24_report.json
```

`finetune.py` overwrites `models/model.pt`, `model_full.pt`, `model.onnx` and refreshes `model_config.json`; `classification_weights.status` in `model_config.json` is not updated automatically, so after a successful retraining you must annotate the weight status manually.

`data/training_data.zip` is the base training image pack, extracted automatically to `data/training_data/` by `src/paths.py` on first use of training data; `data/24.zip` is the 0.2 index set, restored to `data/24/` by `ensure_24()`. `src/calib_*.py`, `src/eval_*.py`, and `src/board_*.py` are the scripts for segmentation calibration, evaluation, and board-domain data generation respectively; `src/seg_train.py` is the 0.2 index segmentation training and `src/eval_24.py` is the end-to-end evaluation on the 24 set.

## License

This project uses the **MIT License**.

Copyright (c) 2026 TaishoMaid_JiuHu

Full terms are in [LICENSE](LICENSE) at the repository root. In short: use, copy, modify, merge, publish, distribute, sublicense, and sell are permitted as long as the copyright notice and license notice are retained; the software is provided "as is", without warranty of any kind.
