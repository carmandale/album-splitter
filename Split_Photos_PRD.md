# PRD — Album Page Photo Splitter

**Owner:** Dale / Groove Jones  
**Doc version:** v1.0

## 1. Problem Statement

We have 100–1000+ scanned **album pages**, each containing multiple printed photos with varied shapes, gutters, and mounting angles. Manual cropping is slow and error-prone. We need an **automated**, **batch** tool that produces high-quality individual photos and a **QA surface** to quickly review outliers.

## 2. Goals & Non‑Goals

### Goals
- Detect and crop **individual photos** from scanned album pages.
- Work **recursively** on nested folders; preserve relative paths.
- Generate **per-page diagnostics** (overlays, masks) and **dataset reports** (CSV/JSONL/HTML).
- Provide **confidence scoring** and triage labels: `OK`, `CHECK`, `REVIEW`.
- Be **tunable** with a few robust parameters; sensible defaults.

### Non‑Goals
- Full-blown GUI editor (may come later).  
- Handwritten notes/OCR extraction.  
- Perfect “deskew to rectangle” for irregular/rounded cuts (we crop by bbox with trim).

## 3. Target Users / Use Cases
- Archiving family albums (70s–90s consumer prints under plastic sleeves or glued to paper).  
- Corporate/agency archives of printed boards or scrapbooks.  
- Photo labs digitizing client albums.

## 4. Success Metrics (Acceptance Criteria)
- **Accuracy:** ≥ **90%** pages fully split correctly on first pass (subjective human check).  
- **Triage efficiency:** 100% of remaining pages appear in the **HTML report** with clear overlays.  
- **Speed:** ≤ **5 s/page** on Apple Silicon or comparable CPU at `--downscale-long 2200`.  
- **Determinism:** Given same inputs & flags, outputs are stable (within tolerance).

## 5. Functional Requirements

1. **CLI**
   ```bash
   uv run python split_photos.py <input> <output> [--downscale-long INT] [--min-area-frac FLOAT]
   ```
   - Recurses `<input>`; processes image files; keeps relative structure.
   - Creates per-page folders with `crops/`, `overlay/`, `masks/`, and `page.json`.

2. **Segmentation-first pipeline**
   - Build **photo-likelihood**: `0.45*(1-L) + 0.25*S + 0.30*texture`, where `texture = max(Laplacian, local_variance)`.
   - Threshold → **non-paper mask**; **close/open**; **fill holes**; drop small areas by `min-area-frac`.
   - **Watershed** using sure-foreground/background markers to split touching photos.

3. **Cropping & Trimming**
   - Padded bounding box; **white-border trim** using LAB-L threshold + small padding.
   - Save crops as `page_pXX.jpg` ordered row-major.

4. **Confidence Scoring**
   - Inputs: `area_frac, rectangularity (rect_iou), border_contrast, texture_ratio, sat_lift`.
   - Weighted score → `confidence ∈ [0,1]`.
   - Labels: `OK (≥0.70)`, `CHECK (0.55–0.70)`, `REVIEW (<0.55)`.

5. **Reports**
   - `report.csv` (one row per crop), `report.jsonl` (full rows), `index.html` (visual gallery).
   - Each page shows overlay preview + all crops with confidence bars and metrics.
   - (v1.1) Copy non‑OK overlays into `_reports/needs_review/`.

6. **Defaults**
   - `--downscale-long=2600`, `--min-area-frac=0.015` with guidance to tune per album.

## 6. Non‑Functional Requirements
- **Portability:** Runs with `opencv-python` and `numpy`; Python 3.10+.
- **Robustness:** Handles scanner borders, mild glare, rounded cutouts, and faint gutters.
- **Observability:** Sidecar JSON per page; CSV/JSONL for analysis or reprocessing.

## 7. Architecture (High Level)

```mermaid
flowchart LR
A[Input Folder(s)] --> B[Per Page Load]
B --> C[Downscale & Margin Trim]
C --> D[Photo Likelihood (Lab/HSV + Texture)]
D --> E[Threshold + Morph + Hole Fill]
E --> F[Area Filter]
F --> G[Watershed Split]
G --> H[Box + White-Trim]
H --> I[Crops]
G --> J[Overlay]
D --> K[Masks (prob/mask)]
I --> L[Per-Page JSON]
J --> M[HTML Report Builder]
K --> M
I --> N[CSV/JSONL]
M --> O[QA Review]
```

## 8. Edge Cases & Fallbacks
- **Zero split / one large blob:** raise `--downscale-long`; if still one blob, flag `REVIEW`.
- **Merged photos, no visible gutter:** watershed still attempts split; if not confident → `CHECK/REVIEW`.
- **Very small stickers / binder holes:** size-filtered by `min-area-frac`.
- **Full‑bleed, identical finish photos:** may require manual review.

## 9. Risks & Mitigations
- **Glare or plastic sleeves reduce texture.** → rely more on saturation vs paper; up `downscale-long`.
- **Yellowed paper close to photo tones.** → texture still separates; manual review flagged.
- **Performance on huge scans.** → analyze on downscaled copy; crops from full-res.

## 10. Milestones

- **v1.0 (this release):** CLI, segmentation + watershed, crops, overlays, masks, CSV/JSONL, HTML report.  
- **v1.1:** `_reports/needs_review/` export; console entry point (`split_photos`).  
- **v1.2:** Face/pose-assisted fallback; parallel processing; small GUI reviewer.

## 11. QA Plan

- **Functional tests** on a mixed dataset (rectangles + odd cuts).  
- Verify: number of crops equals human count; borders not clipped; report links valid.  
- **Stress tests:** very large pages; very small photos; pages with no photos (should produce review).  
- **Determinism:** two runs → identical outputs (byte-level for crops + reports).

## 12. Open Questions
- Do we want a per-page **interactive override** flow now (lasso) or later?  
- Preferred license and distribution (internal-only vs open-source).

## 13. Rollout
- Ship as a single Python script in the repo root.  
- Include `README.md`, `split_photos.py`, an `examples/` folder, and `requirements.txt` (if not using uv).

