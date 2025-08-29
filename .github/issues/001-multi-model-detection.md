# Multi-Model Photo Detection System Implementation

**Issue #001**  
**Status:** Open  
**Priority:** High  
**Labels:** enhancement, computer-vision, multi-model  

## Overview
Implement a multi-model ensemble system to achieve 95%+ accuracy in detecting individual photos on album pages. Current SAM2 integration achieves ~69% accuracy (9/13 photos detected correctly).

## Problem Analysis
Manual visual inspection shows perfect photo identification is possible. The challenge is translating semantic understanding into accurate bounding boxes for automated cropping.

### Current Results vs Ground Truth
| Page | Ground Truth | SAM2 Detected | Accuracy |
|------|--------------|---------------|----------|
| Album01_0001 | 4 photos | 1 photo | 25% |
| Album01_0002 | 5 photos | 2 photos | 40% |
| Album01_0003 | 4 photos | 6 photos | Over-segmentation |

## Solution Architecture

### Multi-Model Ensemble Approach
```
Input Image → VLM Analysis → Multi-Method Detection → Fusion → Validation → Output
                    ↓              ↓        ↓         ↓
             Photo Count    Proposals  Candidates  Final Boxes
```

### Core Components

1. **Vision-Language Model (VLM) Integration**
   - Use GPT-4V, Claude Vision, or open-source alternatives
   - Provide semantic understanding and ground truth photo counts
   - Validate detection results with natural language feedback

2. **Multi-Method Detection Ensemble**
   - SAM2 with variable thresholds (permissive + standard passes)
   - Rectangular detection (Hough transform or YOLO fine-tuned)
   - Edge-based segmentation (multi-threshold Canny)
   - Color clustering approach (K-means in Lab space)

3. **Intelligent Fusion System**
   - Weighted proposal generation from all methods
   - Semantic-aware Non-Maximum Suppression
   - Count validation against VLM ground truth

4. **Validation & Refinement Loop**
   - VLM verification of final results
   - Iterative refinement based on feedback
   - Fallback strategies for method failures

## Implementation Plan

### Phase 1: VLM Integration (Week 1)
- [ ] Choose and integrate VLM API (OpenAI GPT-4V recommended)
- [ ] Implement structured prompt engineering for photo analysis
- [ ] Create parsing system for VLM spatial descriptions
- [ ] Build validation loop with annotated image feedback

### Phase 2: Multi-Method Detection (Week 2)
- [ ] Enhance SAM2 with multi-pass detection
- [ ] Implement rectangular detection pipeline
- [ ] Add edge-based segmentation with Canny
- [ ] Create color clustering detection method

### Phase 3: Fusion & Validation (Week 3)
- [ ] Build weighted proposal generation system
- [ ] Implement semantic NMS with VLM guidance
- [ ] Create confidence scoring framework
- [ ] Add iterative refinement capabilities

### Phase 4: Testing & Optimization (Week 4)
- [ ] Comprehensive testing on sample dataset
- [ ] Performance optimization for speed
- [ ] Parameter tuning and documentation
- [ ] Integration with existing pipeline

## Technical Requirements

### Dependencies
```python
# Existing
opencv-python>=4.8.0
numpy>=1.24.0
sam2>=1.0.0
torch>=2.0.0

# New for multi-model system
openai>=1.0.0  # For GPT-4V API
anthropic>=0.8.0  # Alternative VLM
ultralytics>=8.0.0  # For YOLO if needed
scikit-learn>=1.3.0  # For clustering
```

### API Keys Required
- OpenAI API key for GPT-4V (recommended)
- Or Anthropic API key for Claude Vision
- Optional: Custom VLM endpoint for open-source models

## Success Criteria
- [ ] **95%+ accuracy** on test dataset of 100+ album pages
- [ ] **Perfect detection** on provided sample images (4, 5, 4 photos)
- [ ] **Processing time** under 15 seconds per page
- [ ] **Robust handling** of edge cases (touching photos, varied shapes)
- [ ] **Maintainable code** with comprehensive documentation

## Testing Strategy
1. **Unit Tests**: Each detection method independently
2. **Integration Tests**: Full pipeline with known inputs
3. **Accuracy Tests**: Ground truth comparison on diverse dataset  
4. **Performance Tests**: Speed and resource usage benchmarking
5. **User Acceptance**: Visual quality assessment of crops

## Resources
- **Sample Data**: `/sample_input/` (3 test images with known photo counts)
- **Current Implementation**: `sam2_segmentation.py`, `split_photos.py`
- **Expected Output**: High-quality individual photo crops with QA reporting
- **Documentation**: Agent OS spec in `.agent-os/specs/multi-model-detection-spec.md`

## Dependencies & Blockers
- VLM API access and rate limits
- Computational resources for multi-model inference
- Quality of training data for any fine-tuned models

---

**Ready for implementation by AI coding agent with access to VLM APIs and computer vision expertise.**