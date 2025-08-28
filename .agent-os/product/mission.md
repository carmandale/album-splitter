# Product Mission

> Last Updated: 2025-08-28
> Version: 1.0.0

## Pitch

Album Page Photo Splitter is a computer vision tool that helps families, archives, and photo labs automatically split scanned album pages containing multiple photos into individual image files at scale by providing AI-powered segmentation with quality assurance reporting.

## Users

### Primary Customers

- **Families archiving personal collections**: Digitizing 70s-90s consumer photo albums with prints under plastic sleeves or glued to paper
- **Corporate and agency archives**: Digitizing printed boards, scrapbooks, and historical photo collections  
- **Photo labs and scanning services**: Processing client albums at scale with quality assurance needs

### User Personas

**Family Archivist** (35-65 years old)
- **Role:** Family member or genealogist
- **Context:** Digitizing deceased relatives' photo albums or personal collections
- **Pain Points:** Manual cropping takes hours per album, easy to make mistakes, can't handle 100s of pages efficiently
- **Goals:** Preserve family memories digitally, organize photos by individual rather than album page

**Archive Professional** (30-50 years old)  
- **Role:** Librarian, archivist, or digitization specialist
- **Context:** Converting physical collections to digital formats for preservation and access
- **Pain Points:** Volume processing requirements, need quality control, varied album formats and conditions
- **Goals:** Efficient batch processing, reliable quality assurance, preserve historical materials accurately

## The Problem

### Manual Photo Cropping is Prohibitively Slow

Processing 100-1000+ scanned album pages by manually cropping each individual photo takes days or weeks of tedious work. At 2-3 minutes per page for manual selection and cropping, a 500-page album represents 16-25 hours of labor.

**Our Solution:** Automated segmentation and cropping reduces processing time to 1-5 seconds per page with quality assurance reporting.

### Existing Tools Fail on Complex Album Layouts  

Standard photo scanning tools can't handle touching photos, varied shapes (rounded cuts, odd mounting), or faint gutters between images. They produce either one large crop per page or miss photos entirely.

**Our Solution:** Segmentation-first pipeline with watershed splitting specifically designed for album page layouts and photo detection challenges.

### No Quality Assurance for Batch Processing

When processing hundreds of pages automatically, there's no efficient way to identify and review problematic splits without manually checking every result.

**Our Solution:** Confidence scoring system with OK/CHECK/REVIEW labels plus visual QA reports highlight only problematic pages for human review.

## Differentiators

### Segmentation-First Computer Vision Approach

Unlike edge detection or template-based tools, we analyze photo-likelihood using color (Lab/HSV) and texture features to build accurate masks before cropping. This handles varied lighting, paper aging, and photo finishes that confuse simpler algorithms.

### Watershed Algorithm for Touching Photos

When photos have no visible gutters or are slightly overlapping, our watershed splitting algorithm can separate them based on photo-likelihood gradients. This succeeds where bounding box approaches fail completely.

### Integrated Quality Assurance System  

Built-in confidence scoring combines area fraction, rectangularity, border contrast, texture ratios, and saturation metrics to automatically flag problematic crops. The HTML report system lets users focus review time only on edge cases rather than checking every result.

## Key Features

### Core Features

- **Segmentation-First Photo Detection:** Uses Lab/HSV color analysis combined with texture features (Laplacian + local variance) to build photo-likelihood maps before cropping
- **Watershed Photo Splitting:** Separates touching or merged photos using watershed algorithm with sure-foreground/background markers  
- **White Border Trimming:** Automatically trims scanner borders and photo mounting borders while preserving image content with smart padding
- **Reading Order Sorting:** Orders cropped photos in row-major reading order (top-to-bottom bands, then left-to-right)

### Quality Assurance Features

- **Confidence Scoring System:** Combines multiple metrics (area fraction, rectangularity, border contrast, texture ratio, saturation lift) into confidence scores
- **Three-Tier Triage Labels:** OK (≥0.70), CHECK (0.55-0.70), REVIEW (<0.55) for efficient quality control workflow
- **Visual QA Reports:** HTML dashboard with overlay previews, crop thumbnails, and confidence bars for rapid review
- **Diagnostic Outputs:** Per-page overlays, masks, and probability maps for troubleshooting and algorithm tuning

### Workflow Features

- **Batch Recursive Processing:** Processes nested folder structures while preserving relative paths for organized output
- **Tunable Parameters:** Adjustable downscale resolution and minimum area fraction for different album types and scanning conditions  
- **Performance Optimization:** Analysis runs on downscaled copies while crops come from full-resolution originals for speed
- **Structured Output:** CSV/JSONL reports plus organized folder structure with crops, diagnostics, and metadata per page