#!/usr/bin/env python3
"""
Setup script to download SAM2 model checkpoint and verify installation.
Run this script after installing dependencies to prepare SAM2 for album splitting.
"""

import os
import sys
import urllib.request
from pathlib import Path

# SAM2 model configurations
MODELS = {
    'sam2_hiera_tiny': {
        'url': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt',
        'config': 'sam2_hiera_t.yaml',
        'size_mb': 155,
        'description': 'Fastest, lowest memory usage'
    },
    'sam2_hiera_small': {
        'url': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt', 
        'config': 'sam2_hiera_s.yaml',
        'size_mb': 185,
        'description': 'Good balance of speed and accuracy'
    },
    'sam2_hiera_base_plus': {
        'url': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt',
        'config': 'sam2_hiera_b+.yaml', 
        'size_mb': 320,
        'description': 'Better accuracy, moderate speed'
    },
    'sam2_hiera_large': {
        'url': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt',
        'config': 'sam2_hiera_l.yaml',
        'size_mb': 900,
        'description': 'Best accuracy, slower processing'
    }
}

DEFAULT_MODEL = 'sam2_hiera_small'  # Good balance for album processing

def download_with_progress(url: str, filepath: Path, size_mb: int):
    """Download file with progress indicator"""
    
    def progress_hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, (downloaded / total_size) * 100)
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f'\rDownloading: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)', end='', flush=True)
    
    print(f"Downloading {filepath.name} ({size_mb} MB)...")
    try:
        urllib.request.urlretrieve(url, filepath, progress_hook)
        print(f"\n✅ Download complete: {filepath}")
        return True
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        return False

def verify_sam2_installation():
    """Check if SAM2 dependencies are available"""
    try:
        import torch
        import sam2
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        print("✅ SAM2 dependencies verified")
        
        # Check device availability
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"🖥️  Compute device: {device}")
        if device == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name()}")
            print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Run: uv pip install -r requirements.txt")
        return False

def setup_model(model_name: str = None):
    """Download and setup SAM2 model"""
    
    if not verify_sam2_installation():
        return False
    
    model_name = model_name or DEFAULT_MODEL
    
    if model_name not in MODELS:
        print(f"❌ Unknown model: {model_name}")
        print(f"Available models: {', '.join(MODELS.keys())}")
        return False
    
    model_info = MODELS[model_name]
    models_dir = Path('models')
    models_dir.mkdir(exist_ok=True)
    
    checkpoint_path = models_dir / f"{model_name}.pt"
    
    # Check if model already exists
    if checkpoint_path.exists():
        print(f"✅ Model already exists: {checkpoint_path}")
        return True
    
    # Download model
    success = download_with_progress(
        model_info['url'], 
        checkpoint_path, 
        model_info['size_mb']
    )
    
    if success:
        print(f"🎯 Model ready: {model_name}")
        print(f"   Config: {model_info['config']}")
        print(f"   Description: {model_info['description']}")
        
        # Test model loading
        try:
            import torch
            from sam2.build_sam import build_sam2
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            
            print("Testing model loading...")
            model = build_sam2(model_info['config'], str(checkpoint_path), device=device)
            print("✅ Model loads successfully")
            return True
        except Exception as e:
            print(f"❌ Model loading failed: {e}")
            return False
    
    return False

def main():
    """Main setup function"""
    print("🔧 SAM2 Setup for Album Photo Splitter")
    print("=" * 50)
    
    # Parse command line arguments
    model_name = None
    if len(sys.argv) > 1:
        model_name = sys.argv[1]
    
    if model_name == '--list':
        print("Available SAM2 models:")
        for name, info in MODELS.items():
            marker = " (default)" if name == DEFAULT_MODEL else ""
            print(f"  {name}{marker}: {info['description']} ({info['size_mb']} MB)")
        return
    
    # Setup model
    success = setup_model(model_name)
    
    if success:
        print("\n🎉 SAM2 setup complete!")
        print("You can now run the album splitter with SAM2 segmentation.")
        print("\nUsage:")
        print("  uv run python split_photos.py sample_input sample_output --use-sam2")
    else:
        print("\n💥 Setup failed. Please check the error messages above.")
        sys.exit(1)

if __name__ == "__main__":
    main()