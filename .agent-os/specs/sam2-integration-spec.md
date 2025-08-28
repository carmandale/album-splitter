# SAM2 Integration Spec

> **Status:** Active
> **Type:** Enhancement
> **Priority:** High
> **Created:** 2025-08-28

## Overview

Replace the current OpenCV-based segmentation pipeline with SAM2 (Segment Anything Model 2) to properly detect individual photos on album pages. The current algorithm detects entire pages as single photos instead of separating the 4-5 individual photos per page.

## Problem Statement

Current segmentation algorithm fails because:
- Photo-likelihood calculation doesn't differentiate white gutters from photo content  
- Morphological operations bridge gaps between photos
- Watershed algorithm receives one connected component and can't split

Sample data shows:
- Album01_0001: Should detect 4 photos, currently detects 1
- Album01_0002: Should detect 5 photos, currently detects 1  
- Album01_0003: Should detect 4 photos, currently detects 1

## Solution

Integrate SAM2 with the following approach:
1. Replace segmentation pipeline with SAM2AutomaticMaskGenerator
2. Filter SAM2 masks to photo-like regions using area, aspect ratio, stability score
3. Convert filtered masks to existing component format for downstream processing
4. Maintain existing confidence scoring, QA reporting, and file structure
5. Add fallback to original algorithm if SAM2 fails

## Success Criteria

- ✅ Detect correct number of photos: 4, 5, 4 for sample inputs
- ✅ Maintain existing output structure and QA reporting
- ✅ Processing time under 10 seconds per page
- ✅ Confidence scores remain meaningful
- ✅ Fallback strategy works when SAM2 unavailable

## Implementation Tasks

- [ ] Update dependencies with SAM2 requirements
- [ ] Download and setup SAM2 model checkpoint  
- [ ] Implement SAM2 segmentation function with photo filtering
- [ ] Integrate with existing analyze_page pipeline
- [ ] Add hybrid approach with fallback strategy
- [ ] Test and validate with sample data

## Technical Details

**Model:** SAM2 Hiera Large (`sam2_hiera_large.pt`)
**Dependencies:** sam2, torch, torchvision, pillow
**Integration Point:** Replace lines 217-242 in `analyze_page()` function
**Fallback:** Original OpenCV pipeline for error cases