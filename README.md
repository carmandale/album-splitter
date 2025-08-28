# Album Page Photo Splitter

Split multi-photo album **page scans** into individual images at scale. The tool uses a **segmentation-first pipeline** (color + texture) with **watershed splitting**, generates tight crops, and produces a **QA report** so you only review edge cases.

> Designed for folders containing 100–1000+ page scans. Works recursively on nested folders.

---

## Quick Start

```bash
# 1) Install Python 3.10+ and uv (optional but recommended)
# https://docs.astral.sh/uv/getting-started/installation/

# 2) Install dependencies (uv)
uv run python -m pip install --upgrade opencv-python numpy

# 3) Run
uv run python split_photos.py "<input_folder>" "<output_folder>" \
  --downscale-long 2200 \
  --min-area-frac 0.012
```

Open the report at:
```
<output_folder>/_reports/index.html
```

---

## What It Does

- **Automatically detects photos** on album pages (rectangles, rounded cuts, odd shapes)
- **Splits touching items** (watershed) when gutters are faint or missing
- **Trims white borders** and orders crops in **reading order**
- Writes **diagnostic overlays & masks** for each page
- Emits **CSV/JSONL + HTML** dashboard with **confidence** ratings: `OK`, `CHECK`, `REVIEW`

---

## Inputs / Outputs

### Inputs
- A folder of scanned album pages (`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`, `.webp`)
- Nested folders are supported

### Outputs
```
<output>/<rel_path_stem>/
  crops/
    page_p01.jpg
    page_p02.jpg
    ...
  overlay/
    page_boxes.png        # detected boxes + confidences
  masks/
    page_mask.png         # non-paper segmentation
    page_prob.png         # probability map (0..255)
  page.json               # metadata (width/height/n_crops)
_reports/
  report.csv              # per-crop metrics and confidence/decision
  report.jsonl            # same data as JSON Lines
  index.html              # gallery for visual QA
```

**Reading order:** row-major (top→bottom bands, then left→right).

---

## CLI

```bash
uv run python split_photos.py <input> <output> [options]

Options:
  --downscale-long INT   Analyze on downscaled copy (longest side). Default 2600.
                         (Crops are always taken from the original full-res page.)

  --min-area-frac FLOAT  Ignore tiny blobs smaller than this fraction of page area.
                         Typical 0.010–0.018 (default 0.015).
```

**Tip:** Start with `--downscale-long 2200` and `--min-area-frac 0.012`. Increase `downscale-long` for more robust detection; decrease for speed.

---

## Algorithm Overview (High Level)

1. **Preflight**  
   Remove outer 1–2% margin to get rid of scanner borders; normalize sizes.

2. **Segmentation (color + texture)**  
   - Convert to **Lab/HSV**.  
   - Compute **photo-likelihood** per pixel: `0.45*(1-L) + 0.25*S + 0.30*texture`, where
     `texture` is the max of Laplacian magnitude and local variance.
   - Blur lightly and apply **Otsu** → initial **non-paper mask**.

3. **Morphological cleanup**  
   Close, open, fill holes; drop small components by **area fraction**.

4. **Watershed split**  
   Build markers (sure-foreground/background) and run **watershed** to separate touching photos.

5. **Bounding & trim**  
   For each component:
   - Take a slightly padded bounding box.
   - **Trim near-white border** in LAB-L (leave a small padding to avoid over-cropping).

6. **Confidence scoring**  
   Combine: area fraction, rectangularity (IoU vs bbox), **border contrast**, **texture ratio** (inside vs outside rim), **saturation lift**.  
   Thresholds (default):  
   - `OK ≥ 0.70`  
   - `CHECK 0.55–0.70`  
   - `REVIEW < 0.55`

---

## Tuning

- **Faint gutters or merged photos** → increase `--downscale-long` (e.g., 2600–3000).  
- **Too many tiny fragments** → raise `--min-area-frac` (e.g., 0.016–0.020).  
- **Over-trimmed borders** → adjust border trim threshold in script (`threshold_L` and `pad`).

---

## Performance

Analysis runs on a **downscaled** copy; final crops come from original pages. On modern Apple Silicon or similar CPUs, expect **~1–5 s/page** depending on size and content.

Parallelization can be added trivially with Python multiprocessing around the `analyze_page` loop if needed.

---

## Troubleshooting

- **Got 1 big crop for a page with multiple photos?**  
  Raise `--downscale-long` then re-run. If still failing, set `--min-area-frac` lower.
- **Crops include page background** (too loose):  
  Lower the trim padding (`pad`) or increase LAB-L threshold in `trim_white_border`.
- **False positives** (binder holes, scanner shadow):  
  Increase `--min-area-frac`; optionally crop wider outer margin at the top of `analyze_page`.

---

## Roadmap

- Copy non-OK overlays into `_reports/needs_review/` for rapid triage  
- Optional **face/pose assist** fallback to propose extra splits
- Simple console entry-point: `uv run split_photos <in> <out>`
- GUI “review” mode (lasso add/remove, re-crop per page)

---

## License

MIT (or your preferred internal license).

