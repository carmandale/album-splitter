# Technical Stack

> Last Updated: 2025-08-28
> Version: 1.0.0

## Core Technologies

**Application Framework:** Python CLI Tool
**Database System:** n/a (file-based processing)
**JavaScript Framework:** n/a (Python-only project)  
**CSS Framework:** n/a (CLI tool)

## Package Managers (CRITICAL - DO NOT CHANGE)

**Python Package Manager:** uv
**JavaScript Package Manager:** n/a

⚠️ **IMPORTANT**: Always use the package managers specified above. 
- Python: Use `uv` (NOT pip)
- This project does not use JavaScript

## Development Environment

**Project Structure:** backend_only
**Frontend Port:** n/a
**Backend Port:** n/a (CLI tool)

### Startup Commands

**Frontend:** n/a
**Backend:** `uv run python split_photos.py <input> <output> [options]`

**Quick Start:** Run directly with uv: `uv run python split_photos.py`

### Environment Files

- **Frontend:** n/a
- **Backend:** .env (optional - no server configuration needed for CLI)

## Core Dependencies

**Computer Vision:** opencv-python>=4.8.0  
**Numerical Computing:** numpy>=1.24.0
**Python Version:** Python 3.10+ (3.11+ preferred per global standards)

## Testing Strategy

**Frontend Testing:** n/a
**Backend Testing:** pytest (following global standards)
**E2E Testing:** pytest with sample album pages

## Additional Configuration

**UI Component Library:** n/a (CLI tool)
**Font Provider:** n/a
**Icon Library:** n/a

## Input/Output

**Input Formats:** .jpg, .jpeg, .png, .tif, .tiff, .bmp, .webp
**Output Formats:** .jpg (crops), .png (overlays/masks), .html (reports), .csv/.jsonl (data)
**Processing:** Computer vision pipeline with OpenCV and NumPy

## Deployment

**Application Hosting:** n/a (distributed as Python script)
**Database Hosting:** n/a (file-based processing)
**Asset Hosting:** n/a (local file processing)
**Deployment Solution:** Git repository with requirements.txt

## Repository

**Code Repository:** Local Git repository (to be configured)

## Algorithm Stack

**Image Processing:** OpenCV (morphological operations, watershed, contour detection)
**Color Space Analysis:** Lab and HSV color spaces for photo-likelihood scoring
**Segmentation:** Otsu thresholding with morphological cleanup
**Splitting:** Watershed algorithm with sure-foreground/background markers
**Feature Detection:** Laplacian edge detection and local variance for texture analysis

---

**⚠️ AGENT OS REMINDER**: Before making ANY changes to package management, startup commands, or environment configuration, ALWAYS check this file first to maintain consistency.