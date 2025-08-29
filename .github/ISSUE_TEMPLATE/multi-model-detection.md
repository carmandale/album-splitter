# Implement Multi-Model Photo Detection System for 95%+ Accuracy

## Problem Statement
Current SAM2 integration achieves ~69% detection accuracy (9/13 photos detected). Visual inspection shows we can identify photos with near-perfect accuracy, but automated bounding box detection needs improvement.

### Current Performance
- **Album01_0001**: Detects 1/4 photos (25% accuracy)
- **Album01_0002**: Detects 2/5 photos (40% accuracy)  
- **Album01_0003**: Detects 6/4 photos (over-segments by 50%)

## Proposed Solution
Implement a multi-model ensemble system that combines:
1. Vision-Language Model (VLM) for semantic understanding and validation
2. Multiple detection methods (SAM2, edge detection, color clustering)
3. Intelligent fusion and validation system
4. Iterative refinement based on VLM feedback

## Expected Outcomes
- **95%+ detection accuracy** on standard album layouts
- **Robust handling** of touching photos, varied shapes, poor scanning
- **Self-validating** system with VLM verification
- **5-15 second processing time** per page

## Implementation Phases

### Phase 1: VLM Integration (Priority: High)
- [ ] Integrate VLM API (GPT-4V, Claude Vision, or open-source)
- [ ] Implement structured output parsing for photo descriptions
- [ ] Create validation loop for detection verification

### Phase 2: Multi-Method Detection (Priority: High)
- [ ] Implement SAM2 multi-pass with variable thresholds
- [ ] Add rectangular detection using Hough transform or YOLO
- [ ] Implement edge-based segmentation with Canny
- [ ] Add color clustering approach with K-means

### Phase 3: Fusion System (Priority: Medium)
- [ ] Build proposal generation from all methods
- [ ] Implement semantic-aware NMS
- [ ] Create confidence scoring system
- [ ] Ensure count matching with VLM ground truth

### Phase 4: Validation & Refinement (Priority: Medium)
- [ ] Implement VLM validation loop
- [ ] Build iterative refinement system
- [ ] Add fallback strategies for method failures
- [ ] Create comprehensive logging for debugging

### Phase 5: Testing & Optimization (Priority: Low)
- [ ] Create test dataset with ground truth
- [ ] Benchmark against current methods
- [ ] Optimize for speed and accuracy
- [ ] Document parameter tuning guide

## Technical Requirements
- Python 3.11+
- OpenCV, PyTorch, SAM2 (existing)
- VLM API access (OpenAI/Anthropic/open-source)
- Optional: YOLOv8, Detectron2 for object detection

## Success Metrics
- [ ] Correctly detect 4 photos in Album01_0001
- [ ] Correctly detect 5 photos in Album01_0002
- [ ] Correctly detect 4 photos in Album01_0003
- [ ] Achieve 95%+ accuracy on 100+ test pages
- [ ] Process pages in under 15 seconds

## Related Files
- `sam2_segmentation.py` - Current SAM2 implementation
- `split_photos.py` - Main processing pipeline
- `.agent-os/specs/multi-model-detection-spec.md` - Detailed specification

## Labels
- enhancement
- computer-vision
- multi-model
- high-priority

## Assignee
@ai-agent

## References
- Original SAM2 integration: #[previous-pr-number]
- Sample test data: `/sample_input/`
- Current accuracy report: `/sample_output_sam2/_reports/`