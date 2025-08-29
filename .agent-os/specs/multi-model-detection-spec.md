# Multi-Model Photo Detection System

> **Status:** Active  
> **Type:** Enhancement  
> **Priority:** High  
> **Created:** 2025-08-28  
> **GitHub Issue:** #001

## Overview

Implement a multi-model ensemble system to achieve 95%+ accuracy in detecting individual photos on scanned album pages. This addresses the current limitation where SAM2 integration achieves only ~69% accuracy (9/13 photos correctly detected).

## Problem Statement

### Current State
- **SAM2 Integration**: Successfully replaced OpenCV segmentation but with accuracy issues
- **Detection Results**: 
  - Album01_0001: Detects 1/4 photos (25% accuracy)
  - Album01_0002: Detects 2/5 photos (40% accuracy) 
  - Album01_0003: Detects 6/4 photos (150% over-segmentation)

### Root Causes
1. **Single-model limitation**: SAM2 alone lacks semantic understanding
2. **Filtering issues**: Current `is_photo_like_region()` filters are too strict/loose
3. **No validation**: No mechanism to verify detection accuracy
4. **Edge cases**: Touching photos, varied shapes, mounting angles

## Solution Architecture

### Multi-Model Ensemble System
```
Input Image → VLM Analysis → Multi-Detection → Fusion → Validation → Refined Output
                    ↓             ↓           ↓         ↓
             Semantic Guide   Proposals   Candidates  Final Boxes
```

### Core Components

#### 1. Vision-Language Model (VLM) Integration
**Purpose**: Provide semantic understanding and ground truth validation

```python
class VLMAnalyzer:
    def analyze_album_page(self, image):
        """
        Returns structured analysis:
        {
            'photo_count': int,
            'descriptions': [
                {
                    'location': 'top-left',
                    'size': 'medium',
                    'shape': 'rectangular',
                    'content': 'couple portrait'
                }
            ]
        }
        """
```

**Implementation Options**:
- **Primary**: OpenAI GPT-4V API
- **Alternative**: Anthropic Claude Vision API
- **Fallback**: Open-source LLaVA/CogVLM
- **Local**: BLIP-2 for basic description

#### 2. Multi-Method Detection Ensemble
**Purpose**: Generate diverse photo region proposals

```python
class MultiMethodDetector:
    def detect_all_methods(self, image):
        methods = {
            'sam2_multipass': self.sam2_multipass_detect,
            'rectangular': self.rectangular_detect,
            'edge_based': self.edge_based_detect,
            'color_clustering': self.color_cluster_detect
        }
        
        proposals = {}
        for name, method in methods.items():
            proposals[name] = method(image)
        
        return proposals
```

**Detection Methods**:

1. **SAM2 Multi-Pass**
   - Pass 1: Very permissive (stability=0.75, min_area=0.001)
   - Pass 2: Standard thresholds (stability=0.90, min_area=0.005)
   - Combine results with deduplication

2. **Rectangular Detection**
   - Hough line detection for rectangles
   - Or fine-tuned YOLO for photo detection
   - Focus on geometric photo shapes

3. **Edge-Based Segmentation**
   - Multi-threshold Canny edge detection
   - Contour analysis for closed shapes
   - Morphological operations for cleanup

4. **Color Clustering**
   - K-means clustering in Lab color space
   - Merge similar adjacent clusters
   - Extract coherent regions as photo candidates

#### 3. Intelligent Fusion System
**Purpose**: Combine proposals into optimal detection results

```python
class ProposalFusion:
    def fuse_proposals(self, proposals, vlm_analysis):
        # Weight proposals by method reliability
        weighted_proposals = self.weight_proposals(proposals)
        
        # Cluster overlapping proposals
        clusters = self.cluster_overlapping(weighted_proposals)
        
        # Select best from each cluster
        candidates = self.select_best_candidates(clusters)
        
        # Ensure count matches VLM analysis
        final_boxes = self.match_vlm_count(candidates, vlm_analysis)
        
        return final_boxes
```

**Fusion Logic**:
- **Proposal Weighting**: SAM2 (35%), Rectangular (25%), Edge (20%), Color (20%)
- **Overlap Clustering**: Group proposals with IoU > 0.3
- **Best Selection**: Prefer proposals matching VLM descriptions
- **Count Validation**: Ensure final count matches VLM ground truth

#### 4. Validation & Refinement Loop
**Purpose**: Verify and improve detection results

```python
class ValidationLoop:
    def validate_and_refine(self, image, boxes, max_iterations=3):
        for iteration in range(max_iterations):
            feedback = self.vlm_validate(image, boxes)
            
            if feedback['all_correct']:
                break
                
            boxes = self.refine_based_feedback(boxes, feedback)
        
        return boxes
```

**Validation Process**:
- Draw bounding boxes on image
- Ask VLM to verify completeness and accuracy
- Parse feedback for missed regions or false positives
- Iteratively refine detection parameters

## Implementation Plan

### Phase 1: VLM Integration (Week 1)
**Goal**: Establish semantic understanding foundation

**Tasks**:
- [ ] Choose VLM provider (OpenAI GPT-4V recommended)
- [ ] Implement structured prompting for photo analysis
- [ ] Create output parsing for spatial descriptions
- [ ] Build validation loop with annotated feedback

**Deliverables**:
- `vlm_analyzer.py` module
- Prompt templates for photo analysis
- VLM response parsing utilities
- Basic validation workflow

### Phase 2: Multi-Method Detection (Week 2)  
**Goal**: Implement diverse detection approaches

**Tasks**:
- [ ] Enhance SAM2 with multi-pass detection
- [ ] Implement rectangular detection pipeline
- [ ] Add Canny edge-based segmentation
- [ ] Create K-means color clustering method

**Deliverables**:
- `multi_method_detector.py` module
- Each detection method as separate function
- Unified proposal format across methods
- Performance benchmarking for each method

### Phase 3: Fusion & Validation (Week 3)
**Goal**: Combine methods intelligently

**Tasks**:
- [ ] Build weighted proposal generation
- [ ] Implement semantic NMS with VLM guidance
- [ ] Create comprehensive confidence scoring
- [ ] Add iterative refinement capabilities

**Deliverables**:
- `proposal_fusion.py` module
- `validation_loop.py` module  
- Confidence scoring framework
- Iterative refinement system

### Phase 4: Integration & Testing (Week 4)
**Goal**: Complete system integration and validation

**Tasks**:
- [ ] Integrate with existing `split_photos.py` pipeline
- [ ] Comprehensive testing on sample dataset
- [ ] Performance optimization and parameter tuning
- [ ] Documentation and usage guides

**Deliverables**:
- Updated main pipeline
- Test suite with ground truth validation
- Performance benchmarks
- User documentation

## Technical Specifications

### File Structure
```
album-splitter/
├── vlm_analyzer.py           # VLM integration
├── multi_method_detector.py  # Detection ensemble  
├── proposal_fusion.py        # Fusion logic
├── validation_loop.py        # Refinement system
├── multi_model_pipeline.py   # Main orchestration
└── tests/
    ├── test_vlm_analyzer.py
    ├── test_detectors.py
    └── test_integration.py
```

### Configuration
```python
# config.py
MULTI_MODEL_CONFIG = {
    'vlm_provider': 'openai',  # 'openai', 'anthropic', 'local'
    'detection_methods': ['sam2', 'rectangular', 'edge', 'color'],
    'fusion_weights': {
        'sam2': 0.35,
        'rectangular': 0.25, 
        'edge': 0.20,
        'color': 0.20
    },
    'max_refinement_iterations': 3,
    'enable_validation_loop': True
}
```

### API Integration
```python
# Command line interface
uv run python split_photos.py input output --use-multi-model
uv run python split_photos.py input output --vlm-provider openai
uv run python split_photos.py input output --validation-loops 3
```

## Success Criteria

### Accuracy Requirements
- [ ] **Album01_0001**: Detect all 4 photos correctly
- [ ] **Album01_0002**: Detect all 5 photos correctly  
- [ ] **Album01_0003**: Detect all 4 photos correctly (no over-segmentation)
- [ ] **Overall**: 95%+ accuracy on diverse test dataset

### Performance Requirements
- [ ] **Processing time**: Under 15 seconds per page (including VLM calls)
- [ ] **API costs**: Reasonable VLM usage (under $0.10 per page)
- [ ] **Resource usage**: Efficient memory management
- [ ] **Reliability**: Graceful fallback when VLM unavailable

### Quality Requirements
- [ ] **Crop quality**: Clean photo boundaries with minimal background
- [ ] **QA reporting**: Enhanced confidence scores and decision reasons
- [ ] **User experience**: Clear progress indicators and error messages
- [ ] **Maintainability**: Well-documented, modular code structure

## Testing Strategy

### Test Dataset
- **Sample data**: 3 provided images with known ground truth
- **Extended dataset**: 100+ diverse album pages for validation
- **Edge cases**: Touching photos, unusual shapes, poor scan quality

### Test Types
1. **Unit tests**: Each component independently
2. **Integration tests**: Full pipeline end-to-end
3. **Accuracy tests**: Ground truth comparison
4. **Performance tests**: Speed and resource benchmarking  
5. **Cost tests**: VLM API usage optimization

### Validation Metrics
- **Detection accuracy**: Correct photo count per page
- **Localization accuracy**: IoU with ground truth bounding boxes
- **Crop quality**: Visual assessment of extracted photos
- **Processing speed**: Time per page including all components

## Risk Mitigation

### Technical Risks
- **VLM API limits**: Implement rate limiting and caching
- **Cost concerns**: Optimize prompts and use local models when possible
- **Performance**: Parallel processing and efficient algorithms
- **Accuracy plateau**: Ensemble approach provides multiple fallbacks

### Operational Risks
- **API downtime**: Multiple VLM provider options and local fallbacks
- **Model changes**: Version pinning and compatibility testing
- **Resource constraints**: Scalable architecture with configurable components

## Future Enhancements

### Phase 5: Advanced Features (Future)
- **Learning system**: Improve from user corrections over time
- **Custom model training**: Fine-tune detection models on album data
- **Batch optimization**: Process multiple pages efficiently
- **GUI integration**: Visual interface for manual corrections

---

**Ready for implementation by experienced AI agent with computer vision and API integration expertise.**