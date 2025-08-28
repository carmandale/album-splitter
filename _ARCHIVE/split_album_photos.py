
import os
import cv2
import numpy as np
from typing import List, Tuple

def _trim_white_borders(img, threshold=245, padding=6):
    """Remove white/near-white borders from a cropped photo."""
    if img is None or img.size == 0:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Identify non-white pixels
    mask = gray < threshold
    coords = np.column_stack(np.where(mask))
    if coords.size == 0:
        return img
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    y0 = max(y0 - padding, 0)
    x0 = max(x0 - padding, 0)
    y1 = min(y1 + padding, img.shape[0]-1)
    x1 = min(x1 + padding, img.shape[1]-1)
    return img[y0:y1+1, x0:x1+1]

def _detect_photo_boxes(page_bgr, debug=False) -> List[Tuple[int,int,int,int]]:
    """Return list of bounding boxes (x,y,w,h) for likely photos on a page."""
    h, w = page_bgr.shape[:2]
    page_area = w * h

    # Convert to LAB to separate lightness and color
    lab = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # Edge map: Canny on a slight blur of Lightness
    blur = cv2.GaussianBlur(L, (5,5), 0)
    edges = cv2.Canny(blur, 40, 120)

    # Strengthen edges and close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in cnts:
        x,y,wc,hc = cv2.boundingRect(c)
        area = wc * hc
        # Filters to reject page border, binder holes, tiny noise
        if area < 0.02 * page_area:   # too small
            continue
        if area > 0.95 * page_area:   # probably whole page
            continue

        # Discard near-square tiny items like punch holes (but we already filtered by area)
        aspect = wc / float(hc)
        if aspect < 0.25 or aspect > 4.5:
            continue

        # Extra check: mean lightness inside vs background—photos are typically darker/colorful
        roi = L[y:y+hc, x:x+wc]
        meanL = float(roi.mean())
        # On many album pages, near-white background has higher Lightness (L~230+)
        # Keep boxes that are darker than bright background
        if meanL > 235:
            continue

        boxes.append((x,y,wc,hc))

    # Merge overlapping boxes (sometimes one photo returns multiple close contours)
    def iou(b1, b2):
        x1,y1,w1,h1 = b1; x2,y2,w2,h2 = b2
        xa, ya = max(x1,x2), max(y1,y2)
        xb, yb = min(x1+w1, x2+w2), min(y1+h1, y2+h2)
        inter = max(0, xb-xa) * max(0, yb-ya)
        u = w1*h1 + w2*h2 - inter
        return inter / u if u > 0 else 0

    merged = []
    for b in sorted(boxes, key=lambda b:(b[1], b[0])):
        placed = False
        for i, m in enumerate(merged):
            if iou(b, m) > 0.3:
                # merge by taking the union rectangle
                x1,y1,w1,h1 = m; x2,y2,w2,h2 = b
                nx = min(x1,x2); ny = min(y1,y2)
                nx2 = max(x1+w1, x2+w2); ny2 = max(y1+h1, y2+h2)
                merged[i] = (nx, ny, nx2-nx, ny2-ny)
                placed = True
                break
        if not placed:
            merged.append(b)

    # Sort reading order: top-to-bottom, left-to-right
    merged.sort(key=lambda b:(b[1]//80, b[0]))
    return merged

def split_album_page(image_path: str, out_dir: str, min_photos=1, debug=False) -> int:
    """Split a single album-page scan into separate photo files.

    Returns number of photos written.
    """
    os.makedirs(out_dir, exist_ok=True)
    page = cv2.imread(image_path)
    if page is None:
        raise FileNotFoundError(image_path)

    boxes = _detect_photo_boxes(page, debug=debug)
    count = 0
    base = os.path.splitext(os.path.basename(image_path))[0]

    for i, (x,y,w,h) in enumerate(boxes, 1):
        crop = page[y:y+h, x:x+w].copy()
        crop = _trim_white_borders(crop, threshold=245, padding=6)

        # Skip if the crop is clearly tiny
        if crop.shape[0] < 80 or crop.shape[1] < 80:
            continue

        out_path = os.path.join(out_dir, f"{base}_photo_{i:02d}.jpg")
        cv2.imwrite(out_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        count += 1

    # Fallback: if detection failed, just save the page as-is for review
    if count < min_photos:
        out_path = os.path.join(out_dir, f"{base}_photo_01_fullpage.jpg")
        cv2.imwrite(out_path, page, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        count = 1

    return count

def batch_split(input_dir: str, output_dir: str, pattern: str = "*.jpg", debug=False) -> int:
    files = [f for f in sorted(os.listdir(input_dir)) if f.lower().endswith((".jpg",".jpeg",".png",".tif",".tiff"))]
    total = 0
    for fname in files:
        path = os.path.join(input_dir, fname)
        n = split_album_page(path, os.path.join(output_dir, os.path.splitext(fname)[0]), debug=debug)
        total += n
    return total

if __name__ == "__main__":
    import argparse, sys
    p = argparse.ArgumentParser(description="Split scanned album pages into individual photos.")
    p.add_argument("input", help="Folder with scanned pages (jpg/png/tif).")
    p.add_argument("output", help="Folder where cropped photos will be written.")
    p.add_argument("--pattern", default="*.jpg", help="Glob pattern (default: *.jpg).")
    p.add_argument("--debug", action="store_true", help="Enable debug mode.")
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)
    total = batch_split(args.input, args.output, pattern=args.pattern, debug=args.debug)
    print(f"Done. Wrote {total} photos.")
