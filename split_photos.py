
import os, cv2, numpy as np, json, csv, math, glob, pathlib, datetime
from dataclasses import dataclass, asdict

# Optional SAM2 import - will use fallback if not available
try:
    from sam2_segmentation import segment_with_sam2, initialize_sam2, get_model_info
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False

IMAGE_EXTS = {'.jpg','.jpeg','.png','.tif','.tiff','.bmp','.webp'}

@dataclass
class CropInfo:
    page_rel: str
    crop_filename: str
    idx: int
    x: int; y: int; w: int; h: int
    angle: float
    area_frac: float
    rect_iou: float
    border_contrast: float
    texture_ratio: float
    sat_lift: float
    confidence: float
    decision: str  # OK / CHECK / REVIEW

def is_image_file(path: str) -> bool:
    return pathlib.Path(path).suffix.lower() in IMAGE_EXTS

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def resize_long(img, long_side=2600):
    h, w = img.shape[:2]
    s = max(h,w)
    if s <= long_side:
        return img, 1.0
    scale = long_side / float(s)
    out = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    return out, scale

def remove_outer_margin(img, frac=0.01):
    h, w = img.shape[:2]
    dx, dy = int(w*frac), int(h*frac)
    return img[dy:h-dy, dx:w-dx], dx, dy

def build_photo_likelihood(page_bgr):
    lab = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    hsv = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    Lf = L.astype(np.float32)/255.0
    Sf = S.astype(np.float32)/255.0

    lap = cv2.Laplacian(cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_32F, ksize=3)
    lap = np.abs(lap)

    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)/255.0
    mean = cv2.GaussianBlur(gray, (9,9), 0)
    mean2 = cv2.GaussianBlur(gray*gray, (9,9), 0)
    var = np.maximum(mean2 - mean*mean, 0.0)

    def norm01(x):
        p1, p99 = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - p1) / (p99 - p1 + 1e-6), 0, 1)

    lapn = norm01(lap)
    varn = norm01(var)

    photo_prob = (1.0 - Lf)*0.45 + Sf*0.25 + np.maximum(lapn, varn)*0.30
    photo_prob = cv2.GaussianBlur(photo_prob, (5,5), 0)
    return np.clip(photo_prob, 0, 1)

def threshold_mask(prob_map):
    pm = (prob_map*255).astype(np.uint8)
    _, th = cv2.threshold(pm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.medianBlur(th, 5)
    return th

def fill_holes(bin_img):
    h, w = bin_img.shape[:2]
    mask = np.zeros((h+2, w+2), np.uint8)
    ff = bin_img.copy()
    cv2.floodFill(ff, mask, (0,0), 255)
    inv = cv2.bitwise_not(ff)
    filled = bin_img | inv
    return filled

def watershed_split(page_bgr, initial_mask):
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(grad_x, grad_y)
    mag = cv2.convertScaleAbs(mag)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
    sure_bg = cv2.dilate(initial_mask, kernel, iterations=2)
    sure_fg = cv2.erode(initial_mask, kernel, iterations=2)
    _, sure_fg = cv2.threshold(sure_fg, 0, 255, cv2.THRESH_BINARY)

    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown==255] = 0

    ws_input = page_bgr.copy()
    cv2.watershed(ws_input, markers)
    return markers

def segment_photos(page_bgr, params, use_sam2=True):
    """
    Segment photos using SAM2 or fallback to OpenCV pipeline.
    
    Args:
        page_bgr: Input image in BGR format
        params: Dictionary with segmentation parameters
        use_sam2: If True, try SAM2 first; if False, use OpenCV only
        
    Returns:
        (masks, method_used, debug_data)
        - masks: List of binary masks (uint8, 0-255) 
        - method_used: "sam2" or "opencv_fallback"
        - debug_data: Tuple for visualization (mask, prob) or None
    """
    
    if use_sam2 and SAM2_AVAILABLE:
        try:
            print("🤖 Using SAM2 segmentation...")
            
            # Try SAM2 segmentation
            photo_masks = segment_with_sam2(page_bgr, params["min_area_frac"])
            
            if len(photo_masks) > 1:
                print(f"✅ SAM2 detected {len(photo_masks)} photos")
                return photo_masks, "sam2", None
            elif len(photo_masks) == 1:
                # Single photo detected - check if it's too large (likely full page)
                H, W = page_bgr.shape[:2]
                mask = photo_masks[0]
                area_frac = np.sum(mask > 0) / (H * W)
                
                if area_frac > 0.85:  # More than 85% is likely full page
                    print(f"⚠️  SAM2 detected single large region ({area_frac:.1%}), trying fallback...")
                else:
                    print(f"✅ SAM2 detected single photo ({area_frac:.1%})")
                    return photo_masks, "sam2", None
            else:
                print("⚠️  SAM2 detected no photos, trying fallback...")
                
        except Exception as e:
            print(f"❌ SAM2 failed: {e}")
            print("🔄 Falling back to OpenCV pipeline...")
    
    # Fallback to original OpenCV pipeline
    print("🔧 Using OpenCV segmentation fallback...")
    
    # Original segmentation code (lines 217-242)
    prob = build_photo_likelihood(page_bgr)
    mask = threshold_mask(prob)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = fill_holes(mask)

    H, W = page_bgr.shape[:2]
    min_area = (H * W) * params["min_area_frac"]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels==i] = 255
    mask = keep

    markers = watershed_split(page_bgr, mask)
    opencv_masks = []
    for lab in np.unique(markers):
        if lab <= 1: continue
        comp = (markers==lab).astype(np.uint8)*255
        area = int(comp.sum()//255)
        if area >= min_area:
            opencv_masks.append(comp)

    if not opencv_masks:
        opencv_masks = [mask.copy()]
    
    print(f"🔧 OpenCV detected {len(opencv_masks)} regions")
    return opencv_masks, "opencv_fallback", (mask, prob)

def trim_white_border(crop_bgr, threshold_L=0.93, pad=8):
    if crop_bgr.size == 0: return crop_bgr
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:,:,0].astype(np.float32)/255.0
    h, w = L.shape

    step = max(2, int(0.003*max(h,w)))
    k = 0
    while k+step < h and np.mean(L[k:k+step, :]) > threshold_L: k += step
    top = k
    k = 0
    while k+step < h and np.mean(L[h-k-step:h-k, :]) > threshold_L: k += step
    bottom = h-k-1
    k = 0
    while k+step < w and np.mean(L[:, k:k+step]) > threshold_L: k += step
    left = k
    k = 0
    while k+step < w and np.mean(L[:, w-k-step:w-k]) > threshold_L: k += step
    right = w-k-1

    y0 = max(0, top - pad)
    y1 = min(h-1, bottom + pad)
    x0 = max(0, left - pad)
    x1 = min(w-1, right + pad)
    return crop_bgr[y0:y1+1, x0:x1+1]


def compute_features(page_bgr, comp_mask_roi, bbox):
    x,y,w,h = bbox
    H, W = page_bgr.shape[:2]
    area_frac = (w*h)/float(W*H)

    # ROI slices
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    gray_roi = gray[y:y+h, x:x+w]
    hsv_roi = cv2.cvtColor(page_bgr[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)

    # kernel size relative to bbox
    k = max(1, min(w,h)//30)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k*2+1, k*2+1))

    # Inside rim (just within the component boundary)
    eroded = cv2.erode(comp_mask_roi, kernel, iterations=1)
    inner_rim_mask = ((comp_mask_roi > 0) & (eroded == 0)).astype(np.uint8)

    # Outside rim (just outside the component boundary, within ROI bounds)
    dilated = cv2.dilate(comp_mask_roi, kernel, iterations=1)
    outer_rim_mask = ((dilated > 0) & (comp_mask_roi == 0)).astype(np.uint8)

    # Border contrast
    inside_vals = gray_roi[inner_rim_mask == 1]
    outside_vals = gray_roi[outer_rim_mask == 1]
    if len(inside_vals)==0 or len(outside_vals)==0:
        border_contrast = 0.0
    else:
        border_contrast = float(abs(float( outside_vals.mean() ) - float( inside_vals.mean() )))/255.0

    # Texture ratio via local variance
    grayf = gray_roi.astype(np.float32)/255.0
    mean = cv2.GaussianBlur(grayf, (7,7), 0)
    mean2 = cv2.GaussianBlur(grayf*grayf, (7,7), 0)
    var = np.maximum(mean2 - mean*mean, 0.0)
    inside_tex = var[inner_rim_mask==1]
    outside_tex = var[outer_rim_mask==1]
    texture_ratio = 0.0
    if len(inside_tex)>0 and len(outside_tex)>0:
        texture_ratio = float(inside_tex.mean() / (outside_tex.mean()+1e-6))
        texture_ratio = float(np.tanh(texture_ratio))

    # Saturation lift
    sat = hsv_roi[:,:,1].astype(np.float32)/255.0
    inside_s = sat[inner_rim_mask==1]
    outside_s = sat[outer_rim_mask==1]
    sat_lift = 0.0
    if len(inside_s)>0 and len(outside_s)>0:
        sat_lift = float(inside_s.mean() - outside_s.mean())
        sat_lift = float(np.clip(sat_lift, -1, 1))

    # Rectangularity / solidity
    cnts,_ = cv2.findContours((comp_mask_roi>0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rect_iou = 0.0
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        rect_iou = float(area / float(w*h + 1e-6))
        rect_iou = float(np.clip(rect_iou, 0.0, 1.0))

    return area_frac, rect_iou, border_contrast, texture_ratio, sat_lift

def score_confidence(area_frac, rect_iou, border_contrast, texture_ratio, sat_lift):
    s = (
        0.20*min(area_frac/0.5, 1.0) +
        0.20*rect_iou +
        0.25*np.clip(border_contrast*1.8, 0, 1) +
        0.20*np.clip(texture_ratio/1.2, 0, 1) +
        0.15*np.clip((sat_lift+0.3)/0.6, 0, 1)
    )
    return float(np.clip(s, 0.0, 1.0))

def analyze_page(page_path, out_dir, params):
    page_bgr = cv2.imread(page_path)
    if page_bgr is None:
        return [], {"error": "cannot read"}, None, None

    H, W = page_bgr.shape[:2]
    page_small, scale = resize_long(page_bgr, params["downscale_long"])
    small_h, small_w = page_small.shape[:2]
    page_small, offx, offy = remove_outer_margin(page_small, frac=0.01)

    # Use hybrid SAM2/OpenCV segmentation
    use_sam2 = params.get("use_sam2", True)
    masks, method_used, debug_data = segment_photos(page_small, params, use_sam2)
    
    # Convert masks to component format for existing pipeline
    comps = {}
    min_area_small = (small_w * small_h) * params["min_area_frac"]
    for i, mask in enumerate(masks, start=2):
        area = int(mask.sum() // 255)
        if area >= min_area_small:
            comps[i] = mask
    
    if not comps and debug_data is not None:
        # Fallback: use the combined mask from OpenCV
        mask, prob = debug_data
        comps[2] = mask.copy()
    elif not comps:
        # No masks found at all - create a dummy mask
        comps[2] = np.zeros((small_h, small_w), dtype=np.uint8)
    
    # Set debug data for visualization (for OpenCV fallback compatibility)
    if debug_data is not None:
        mask, prob = debug_data
    else:
        # Create dummy debug data for SAM2 case
        mask = np.zeros((small_h, small_w), dtype=np.uint8)
        prob = np.zeros((small_h, small_w), dtype=np.float32)

    boxes_small = []
    comp_masks_small = []
    for lab, comp in comps.items():
        x,y,w,h = cv2.boundingRect(comp)
        pad = max(2, int(0.01*max(small_w, small_h)))
        xs = max(0, x-pad); ys = max(0, y-pad)
        xe = min(comp.shape[1]-1, x+w+pad); ye = min(comp.shape[0]-1, y+h+pad)
        w2 = xe - xs; h2 = ye - ys
        boxes_small.append((xs,ys,w2,h2))
        comp_masks_small.append(comp[ys:ys+h2, xs:xs+w2])

    boxes_full = []
    comp_masks_full = []
    for (xs,ys,w2,h2), comp_roi in zip(boxes_small, comp_masks_small):
        xs0 = (xs + offx) / scale
        ys0 = (ys + offy) / scale
        w0  = w2 / scale
        h0  = h2 / scale
        x = int(max(0, xs0)); y = int(max(0, ys0))
        w = int(min(W - x, w0)); h = int(min(H - y, h0))
        boxes_full.append((x,y,w,h))
        comp_full = cv2.resize(comp_roi, (w, h), interpolation=cv2.INTER_NEAREST)
        comp_masks_full.append(comp_full)

    boxes_idx = list(range(len(boxes_full)))
    boxes_idx.sort(key=lambda i:( boxes_full[i][1]//max(1,int(H*0.08)), boxes_full[i][0] ))

    crops = []
    overlay = page_bgr.copy()
    for rank, i in enumerate(boxes_idx, start=1):
        x,y,w,h = boxes_full[i]
        comp_mask = comp_masks_full[i]
        area_frac, rect_iou, border_contrast, texture_ratio, sat_lift = compute_features(page_bgr, comp_mask, (x,y,w,h))
        confidence = score_confidence(area_frac, rect_iou, border_contrast, texture_ratio, sat_lift)
        decision = "OK"
        if confidence < 0.55: decision = "REVIEW"
        elif confidence < 0.70: decision = "CHECK"

        crop = page_bgr[y:y+h, x:x+w].copy()
        crop = trim_white_border(crop, threshold_L=0.93, pad=8)

        crop_name = f"page_p{rank:02d}.jpg"
        crops.append((crop_name, crop, (x,y,w,h), confidence, decision,
                      (area_frac, rect_iou, border_contrast, texture_ratio, sat_lift)))

        color = (0,255,0) if decision=='OK' else ((0,200,255) if decision=='CHECK' else (0,0,255))
        cv2.rectangle(overlay, (x,y), (x+w, y+h), color, 3)
        cv2.putText(overlay, f"{rank}:{confidence:.2f}", (x+6, y+22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(overlay, f"{rank}:{confidence:.2f}", (x+6, y+22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

    page_meta = {"width": W, "height": H, "n_crops": len(crops)}
    return crops, page_meta, overlay, (mask, prob)

def process_dataset(input_dir, output_dir, downscale_long=2600, min_area_frac=0.015, use_sam2=True):
    params = {"downscale_long": downscale_long, "min_area_frac": min_area_frac, "use_sam2": use_sam2}
    pages = []
    for root, dirs, files in os.walk(input_dir):
        for fn in files:
            if is_image_file(fn):
                full = os.path.join(root, fn)
                rel  = os.path.relpath(full, input_dir)
                pages.append((full, rel))
    pages.sort()

    all_rows = []
    report_dir = os.path.join(output_dir, "_reports")
    ensure_dir(report_dir)

    for idx, (page_path, rel) in enumerate(pages, start=1):
        rel_stem = os.path.splitext(rel)[0]
        page_out = os.path.join(output_dir, rel_stem)
        ensure_dir(page_out)
        crops_dir = os.path.join(page_out, "crops"); ensure_dir(crops_dir)
        overlay_dir = os.path.join(page_out, "overlay"); ensure_dir(overlay_dir)
        masks_dir = os.path.join(page_out, "masks"); ensure_dir(masks_dir)

        crops, page_meta, overlay, seg = analyze_page(page_path, page_out, params)
        mask, prob = seg if seg is not None else (None, None)

        for (name, crop, bbox, conf, decision, feats) in crops:
            cv2.imwrite(os.path.join(crops_dir, name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            area_frac, rect_iou, border_contrast, texture_ratio, sat_lift = feats
            row = CropInfo(
                page_rel=rel,
                crop_filename=os.path.join(rel_stem, "crops", name).replace("\\","/"),
                idx=len(all_rows)+1,
                x=int(bbox[0]), y=int(bbox[1]), w=int(bbox[2]), h=int(bbox[3]),
                angle=0.0,
                area_frac=float(area_frac),
                rect_iou=float(rect_iou),
                border_contrast=float(border_contrast),
                texture_ratio=float(texture_ratio),
                sat_lift=float(sat_lift),
                confidence=float(conf),
                decision=decision
            )
            all_rows.append(row)

        if overlay is not None:
            cv2.imwrite(os.path.join(overlay_dir, "page_boxes.png"), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if mask is not None:
            cv2.imwrite(os.path.join(masks_dir, "page_mask.png"), mask)
        if prob is not None:
            pr = (np.clip(prob,0,1)*255).astype(np.uint8)
            cv2.imwrite(os.path.join(masks_dir, "page_prob.png"), pr)

        with open(os.path.join(page_out, "page.json"), "w") as f:
            json.dump({"page": rel, **page_meta}, f, indent=2)

    # CSV
    csv_path = os.path.join(report_dir, "report.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(CropInfo.__annotations__.keys()))
        for r in all_rows:
            w.writerow([getattr(r, k) for k in CropInfo.__annotations__.keys()])

    # JSONL
    jsonl_path = os.path.join(report_dir, "report.jsonl")
    with open(jsonl_path, "w") as f:
        for r in all_rows:
            f.write(json.dumps(asdict(r))+"\n")

    # HTML
    html_path = os.path.join(report_dir, "index.html")
    with open(html_path, "w") as f:
        f.write("<html><head><meta charset='utf-8'><title>Split Photos Report</title>")
        f.write("""<style>
        body{font-family:system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin:20px;}
        .row{display:flex; gap:20px; align-items:flex-start; margin-bottom:24px;}
        .card{border:1px solid #ddd; border-radius:10px; padding:12px; box-shadow:0 1px 3px rgba(0,0,0,.05);}
        .bar{height:10px; background:#eee; border-radius:5px; width:160px; margin-top:6px; overflow:hidden;}
        .fill{height:100%; background:#4caf50;}
        .warn{background:#ffc107;}
        .bad{background:#e53935;}
        img{max-width:460px; height:auto; display:block;}
        .tag{display:inline-block; padding:2px 8px; border-radius:12px; font-size:12px; margin-left:8px;}
        .ok{background:#e8f5e9; color:#2e7d32;}
        .check{background:#fff8e1; color:#8d6e63;}
        .review{background:#ffebee; color:#c62828;}
        </style>""")
        f.write("</head><body>")
        f.write("<h1>Split Photos Report</h1>")
        by_page = {}
        for r in all_rows:
            by_page.setdefault(r.page_rel, []).append(r)
        for page, rows in by_page.items():
            overlay_rel = os.path.splitext(page)[0] + "/overlay/page_boxes.png"
            f.write(f"<div class='row'><div class='card'><h3>{page}</h3>")
            f.write(f"<img src='../{overlay_rel}' />")
            f.write("</div><div>")
            for r in rows:
                kk = "ok" if r.decision=='OK' else ("check" if r.decision=='CHECK' else "review")
                color = 'fill' if kk=='ok' else ('fill warn' if kk=='check' else 'fill bad')
                f.write(f"<div class='card'><div><b>{r.crop_filename}</b> <span class='tag {kk}'>{r.decision}</span></div>")
                f.write(f"<div class='bar'><div class='{color}' style='width:{int(r.confidence*100)}%'></div></div>")
                f.write(f"<div style='font-size:12px;margin-top:6px;'>conf={r.confidence:.2f}; rectIoU={r.rect_iou:.2f}; Δborder={r.border_contrast:.2f}; tex={r.texture_ratio:.2f}; sat={r.sat_lift:.2f}</div>")
                f.write(f"<img src='../{r.crop_filename}' />")
                f.write("</div>")
            f.write("</div></div>")
        f.write("</body></html>")

    return {
        "pages": len(pages),
        "crops": len(all_rows),
        "report_csv": csv_path,
        "report_jsonl": jsonl_path,
        "report_html": html_path
    }

def main():
    import argparse, json
    p = argparse.ArgumentParser(description="Split scanned album pages into individual photos (batch).")
    p.add_argument("input", help="Input folder (recursively scanned for images).")
    p.add_argument("output", help="Output folder.")
    p.add_argument("--downscale-long", type=int, default=2600, help="Analyze on downscaled long-side (default 2600).")
    p.add_argument("--min-area-frac", type=float, default=0.015, help="Minimum component area as fraction of page (default 0.015).")
    p.add_argument("--use-sam2", action="store_true", help="Use SAM2 for photo segmentation (requires SAM2 setup).")
    p.add_argument("--no-sam2", action="store_true", help="Force OpenCV-only segmentation (disable SAM2).")
    args = p.parse_args()

    # Determine SAM2 usage
    use_sam2 = True  # Default to SAM2 if available
    if args.no_sam2:
        use_sam2 = False
    elif args.use_sam2:
        use_sam2 = True
        # Check SAM2 availability when explicitly requested
        if not SAM2_AVAILABLE:
            print("❌ SAM2 not available. Install dependencies: uv pip install -r requirements.txt")
            print("   Or run setup: python setup_sam2.py")
            return
    
    # Show segmentation method
    method = "SAM2" if (use_sam2 and SAM2_AVAILABLE) else "OpenCV"
    print(f"🔧 Using {method} segmentation")
    
    if use_sam2 and SAM2_AVAILABLE:
        # Initialize SAM2 and show model info
        if initialize_sam2():
            model_info = get_model_info()
            if model_info:
                print(f"   Model: {model_info['model_name']} ({model_info['description']})")
                print(f"   Device: {model_info['device']}")

    os.makedirs(args.output, exist_ok=True)
    stats = process_dataset(args.input, args.output, 
                           downscale_long=args.downscale_long, 
                           min_area_frac=args.min_area_frac,
                           use_sam2=use_sam2)
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
