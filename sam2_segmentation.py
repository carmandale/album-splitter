"""
SAM2-based photo segmentation for album page splitting.
Replaces the OpenCV-based segmentation pipeline with SAM2 for better photo detection.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

# Global SAM2 model cache to avoid reloading
_SAM2_MODEL = None
_SAM2_CONFIG = None

def get_available_models() -> Dict[str, Dict[str, Any]]:
    """Get available SAM2 models with their configurations"""
    return {
        'sam2_hiera_tiny': {
            'config': 'sam2_hiera_t.yaml',
            'checkpoint': 'models/sam2_hiera_tiny.pt',
            'description': 'Fastest, lowest memory usage'
        },
        'sam2_hiera_small': {
            'config': 'sam2_hiera_s.yaml', 
            'checkpoint': 'models/sam2_hiera_small.pt',
            'description': 'Good balance of speed and accuracy'
        },
        'sam2_hiera_base_plus': {
            'config': 'sam2_hiera_b+.yaml',
            'checkpoint': 'models/sam2_hiera_base_plus.pt', 
            'description': 'Better accuracy, moderate speed'
        },
        'sam2_hiera_large': {
            'config': 'sam2_hiera_l.yaml',
            'checkpoint': 'models/sam2_hiera_large.pt',
            'description': 'Best accuracy, slower processing'
        }
    }

def initialize_sam2(model_name: str = 'sam2_hiera_small', device: str = None) -> bool:
    """Initialize SAM2 model (cached globally)"""
    global _SAM2_MODEL, _SAM2_CONFIG
    
    if _SAM2_MODEL is not None:
        return True  # Already initialized
    
    try:
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except ImportError as e:
        print(f"❌ SAM2 not available: {e}")
        print("Run: uv pip install -r requirements.txt")
        return False
    
    # Get model configuration
    models = get_available_models()
    if model_name not in models:
        print(f"❌ Unknown model: {model_name}")
        print(f"Available: {list(models.keys())}")
        return False
    
    model_info = models[model_name]
    checkpoint_path = Path(model_info['checkpoint'])
    
    # Check if checkpoint exists
    if not checkpoint_path.exists():
        print(f"❌ Model checkpoint not found: {checkpoint_path}")
        print("Run: python setup_sam2.py")
        return False
    
    # Determine device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        print(f"🔄 Loading SAM2 model: {model_name} on {device}")
        
        # Build SAM2 model
        sam2_model = build_sam2(
            model_info['config'], 
            str(checkpoint_path), 
            device=device,
            apply_postprocessing=False
        )
        
        # Create automatic mask generator
        _SAM2_MODEL = SAM2AutomaticMaskGenerator(
            sam2_model,
            points_per_side=32,           # Higher = more fine-grained detection
            pred_iou_thresh=0.88,         # Confidence threshold for masks
            stability_score_thresh=0.95,  # Stability threshold for masks
            crop_n_layers=1,              # Multi-crop processing layers
            crop_n_points_downscale_factor=2,
            min_mask_region_area=100,     # Minimum area for a mask (pixels)
        )
        
        _SAM2_CONFIG = {
            'model_name': model_name,
            'device': device,
            'description': model_info['description']
        }
        
        print(f"✅ SAM2 initialized: {model_info['description']}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to initialize SAM2: {e}")
        return False

def is_photo_like_region(mask: np.ndarray, image: np.ndarray, mask_info: Dict) -> bool:
    """Filter SAM2 masks to likely photo regions using multiple criteria"""
    
    # Get basic mask properties
    area = np.sum(mask)
    H, W = image.shape[:2]
    
    # Get bounding box and geometric properties
    y_coords, x_coords = np.where(mask)
    if len(x_coords) == 0:
        return False
        
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()
    w, h = x_max - x_min + 1, y_max - y_min + 1
    
    bbox_area = w * h
    
    # Criterion 1: Area filters
    min_area_fraction = 0.005   # At least 0.5% of image
    max_area_fraction = 0.95    # At most 95% of image (avoid full page detection)
    area_fraction = area / (H * W)
    
    if not (min_area_fraction <= area_fraction <= max_area_fraction):
        return False
    
    # Criterion 2: Aspect ratio (photos are typically not extremely elongated)
    aspect_ratio = w / h if h > 0 else 0
    if not (0.2 <= aspect_ratio <= 5.0):  # Allow wide range for album photos
        return False
    
    # Criterion 3: Edge distance (avoid scanner artifacts at image edges)
    edge_margin = 0.02  # 2% margin from edges
    margin_w, margin_h = W * edge_margin, H * edge_margin
    
    if (x_min < margin_w or y_min < margin_h or 
        x_max > W - margin_w or y_max > H - margin_h):
        return False
    
    # Criterion 4: Solidity/rectangularity (photos should be reasonably solid)
    solidity = area / bbox_area if bbox_area > 0 else 0
    if solidity < 0.5:  # At least 50% filled
        return False
    
    # Criterion 5: Use SAM2's own confidence scores
    stability_score = mask_info.get('stability_score', 0.0)
    predicted_iou = mask_info.get('predicted_iou', 0.0)
    
    if stability_score < 0.90 or predicted_iou < 0.85:
        return False
    
    # Criterion 6: Color diversity (photos should have more color variation than background)
    try:
        roi = image[y_min:y_max+1, x_min:x_max+1]
        roi_masked = roi[mask[y_min:y_max+1, x_min:x_max+1]]
        
        if len(roi_masked) > 0:
            # Check color standard deviation as proxy for content richness
            roi_gray = cv2.cvtColor(roi_masked.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY).flatten()
            color_std = np.std(roi_gray)
            
            if color_std < 10:  # Too uniform, likely background
                return False
    except:
        pass  # Skip this check if it fails
    
    return True

def segment_with_sam2(page_bgr: np.ndarray, min_area_frac: float = 0.01) -> List[np.ndarray]:
    """
    Segment album page using SAM2 to detect individual photos.
    
    Args:
        page_bgr: Input image in BGR format
        min_area_frac: Minimum area fraction for photo detection
        
    Returns:
        List of binary masks (uint8, 0-255) for detected photos
    """
    global _SAM2_MODEL
    
    # Ensure SAM2 is initialized
    if _SAM2_MODEL is None:
        if not initialize_sam2():
            raise RuntimeError("Failed to initialize SAM2")
    
    # Convert BGR to RGB for SAM2
    page_rgb = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB)
    
    try:
        # Generate masks using SAM2
        print("🔍 Generating masks with SAM2...")
        sam_results = _SAM2_MODEL.generate(page_rgb)
        print(f"   Found {len(sam_results)} potential regions")
        
        # Filter masks to photo-like regions
        photo_masks = []
        H, W = page_bgr.shape[:2]
        min_area_pixels = (H * W) * min_area_frac
        
        for i, result in enumerate(sam_results):
            mask = result['segmentation']  # Boolean mask
            area = result['area']
            
            # Basic area filter
            if area < min_area_pixels:
                continue
            
            # Apply photo-like filtering
            if is_photo_like_region(mask, page_bgr, result):
                # Convert boolean mask to uint8 (0-255)
                mask_uint8 = (mask.astype(np.uint8)) * 255
                photo_masks.append(mask_uint8)
                print(f"   ✓ Photo {len(photo_masks)}: area={area:.0f}px, "
                      f"stability={result.get('stability_score', 0):.3f}")
        
        print(f"🎯 Detected {len(photo_masks)} photos")
        return photo_masks
        
    except Exception as e:
        print(f"❌ SAM2 segmentation failed: {e}")
        raise RuntimeError(f"SAM2 segmentation failed: {e}")

def get_model_info() -> Optional[Dict[str, Any]]:
    """Get information about the currently loaded model"""
    return _SAM2_CONFIG

def cleanup_sam2():
    """Clean up SAM2 model to free memory"""
    global _SAM2_MODEL, _SAM2_CONFIG
    
    if _SAM2_MODEL is not None:
        del _SAM2_MODEL
        _SAM2_MODEL = None
        _SAM2_CONFIG = None
        
        # Clear GPU cache if using CUDA
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print("🧹 SAM2 model cleaned up")