# AI Coding Agent Implementation Prompt

## Mission: Implement Multi-Model Photo Detection System

You are an expert AI coding agent tasked with implementing a sophisticated multi-model ensemble system to achieve 95%+ accuracy in detecting individual photos on scanned album pages.

## Current Context & Problem

### Existing System
- **Codebase**: Album photo splitter with SAM2 integration
- **Current accuracy**: ~69% (detects 9/13 photos correctly)
- **Technical stack**: Python, OpenCV, SAM2, PyTorch
- **Working components**: SAM2 segmentation, confidence scoring, QA reporting

### Specific Accuracy Issues
```
Test Results (Ground Truth → Current Detection):
- Album01_0001: 4 photos → 1 detected (25% accuracy)
- Album01_0002: 5 photos → 2 detected (40% accuracy)  
- Album01_0003: 4 photos → 6 detected (over-segmentation)
```

### Key Insight
Manual visual inspection achieves near-perfect photo identification. The challenge is translating semantic understanding into accurate bounding boxes for automated cropping.

## Your Implementation Task

### Architecture to Implement
```
Input Image → VLM Analysis → Multi-Method Detection → Fusion → Validation → Output
                    ↓              ↓        ↓         ↓
             Photo Count    Proposals  Candidates  Final Boxes
```

### Required Components

#### 1. VLM Integration (`vlm_analyzer.py`)
**Purpose**: Provide semantic understanding and validation

```python
class VLMAnalyzer:
    """Integration with Vision-Language Models for photo analysis"""
    
    def __init__(self, provider='openai'):
        """Initialize with chosen VLM provider"""
        
    def analyze_album_page(self, image):
        """
        Analyze album page and return structured data:
        {
            'photo_count': 4,
            'descriptions': [
                {
                    'id': 1,
                    'location': 'top-left',
                    'size': 'medium', 
                    'shape': 'rectangular',
                    'content': 'couple portrait',
                    'approximate_bbox': [x, y, w, h]  # rough estimate
                }
            ]
        }
        """
        
    def validate_detection(self, image, bounding_boxes):
        """
        Validate detection results with VLM feedback:
        {
            'all_correct': bool,
            'missed_regions': [descriptions],
            'false_positives': [box_indices],
            'feedback': 'natural language explanation'
        }
        """
```

**VLM Prompt Engineering**:
```python
ANALYSIS_PROMPT = """
Analyze this scanned album page and provide a structured analysis:

1. Count the total number of distinct photos
2. For each photo, describe:
   - Location (top-left, center, bottom-right, etc.)
   - Relative size (small/medium/large)  
   - Shape (rectangular/square/oval/irregular)
   - Brief content description
   - Approximate position as percentage of image

Be precise with the count - this is critical for automation.
Format as JSON with clear structure.
"""

VALIDATION_PROMPT = """
I've drawn bounding boxes on this album page for detected photos.

Please verify:
1. Are all photos correctly outlined?
2. Any photos missed completely? 
3. Any false positive boxes (not actually photos)?
4. Overall assessment: correct/needs_improvement

Provide specific feedback for corrections.
"""
```

#### 2. Multi-Method Detection (`multi_method_detector.py`)
**Purpose**: Generate diverse photo region proposals

```python
class MultiMethodDetector:
    """Ensemble of detection methods"""
    
    def detect_all_methods(self, image, vlm_guidance=None):
        """Run all detection methods and return proposals"""
        
    def sam2_multipass_detect(self, image):
        """Enhanced SAM2 with multiple threshold passes"""
        # Pass 1: Very permissive (catch everything)
        # Pass 2: Standard thresholds  
        # Combine and deduplicate
        
    def rectangular_detect(self, image):
        """Detect rectangular photo shapes using Hough transform"""
        
    def edge_based_detect(self, image):
        """Multi-threshold Canny edge detection with contour analysis"""
        
    def color_cluster_detect(self, image):
        """K-means color clustering for coherent regions"""
```

#### 3. Intelligent Fusion (`proposal_fusion.py`)
**Purpose**: Combine proposals optimally

```python
class ProposalFusion:
    """Intelligent combination of detection results"""
    
    def fuse_proposals(self, proposals, vlm_analysis):
        """
        Combine all detection proposals into final results
        
        Args:
            proposals: dict of {method_name: [proposals]}
            vlm_analysis: VLM ground truth analysis
            
        Returns:
            final_boxes: List of refined bounding boxes
        """
        
    def weight_proposals(self, proposals):
        """Apply method-specific confidence weights"""
        
    def semantic_nms(self, proposals, vlm_descriptions):
        """Non-max suppression guided by VLM semantics"""
        
    def match_vlm_count(self, candidates, expected_count):
        """Ensure final count matches VLM analysis"""
```

#### 4. Validation Loop (`validation_loop.py`)
**Purpose**: Iterative refinement

```python
class ValidationLoop:
    """Iterative refinement based on VLM feedback"""
    
    def validate_and_refine(self, image, boxes, vlm_analyzer, max_iterations=3):
        """
        Iteratively improve detection using VLM feedback
        
        Returns:
            refined_boxes: Final validated bounding boxes
            confidence_scores: Per-box confidence metrics
        """
```

### Integration Requirements

#### Update Main Pipeline (`split_photos.py`)
```python
# Add new command line arguments
p.add_argument("--use-multi-model", action="store_true", 
               help="Use multi-model detection system")
p.add_argument("--vlm-provider", choices=['openai', 'anthropic', 'local'],
               default='openai', help="VLM provider for analysis")
p.add_argument("--validation-loops", type=int, default=3,
               help="Max validation/refinement iterations")

# Replace SAM2-only detection with multi-model system
if params.get("use_multi_model", False):
    masks, method_used, debug_data = multi_model_segment_photos(
        page_small, params, vlm_provider=args.vlm_provider
    )
else:
    # Existing SAM2/OpenCV fallback
    masks, method_used, debug_data = segment_photos(page_small, params)
```

### Implementation Guidelines

#### Code Quality Requirements
1. **Modular design**: Each component in separate file
2. **Error handling**: Graceful fallbacks for API failures
3. **Configuration**: Easy parameter tuning via config file
4. **Logging**: Comprehensive debugging information
5. **Testing**: Unit tests for each component

#### Performance Optimization
1. **Parallel processing**: Run detection methods concurrently
2. **Caching**: Cache VLM responses to reduce API calls
3. **Efficient algorithms**: Optimize image processing operations
4. **Resource management**: Proper memory cleanup

#### API Integration Best Practices
1. **Rate limiting**: Respect VLM API limits
2. **Error handling**: Retry logic with exponential backoff  
3. **Cost optimization**: Efficient prompt design
4. **Fallback providers**: Multiple VLM options

### Expected Test Results

#### Success Criteria
After implementation, the system should achieve:
```
# Perfect detection on test cases
Album01_0001: 4/4 photos detected (100% accuracy)
Album01_0002: 5/5 photos detected (100% accuracy)
Album01_0003: 4/4 photos detected (100% accuracy)

# Performance requirements
Processing time: < 15 seconds per page
VLM API cost: < $0.10 per page
Overall accuracy: 95%+ on diverse dataset
```

#### Validation Command
```bash
# Test the new system
uv run python split_photos.py sample_input sample_output_multi \
  --use-multi-model --vlm-provider openai --validation-loops 3

# Expected output: 13 total crops (4+5+4) instead of current 9
# All crops should be high-quality individual photos
```

## Implementation Priority

### Phase 1 (Critical): Basic Multi-Model System
1. **VLM integration** with OpenAI GPT-4V
2. **Enhanced SAM2** multi-pass detection  
3. **Basic fusion** of SAM2 + VLM validation
4. **Command line interface** integration

### Phase 2 (High): Full Ensemble
1. **Additional detection methods** (edge, color, rectangular)
2. **Sophisticated fusion** with weighted proposals
3. **Iterative refinement** validation loop
4. **Performance optimization**

### Phase 3 (Medium): Polish & Testing
1. **Comprehensive testing** on diverse dataset
2. **Error handling** and fallback strategies  
3. **Documentation** and usage guides
4. **Cost optimization** for VLM usage

## Resources Available

### Existing Codebase
- `sam2_segmentation.py`: Working SAM2 implementation
- `split_photos.py`: Main processing pipeline  
- `setup_sam2.py`: Model setup utilities
- Sample data: 3 test images with known ground truth

### External APIs
- **OpenAI GPT-4V**: Recommended primary VLM
- **Anthropic Claude Vision**: Alternative VLM option
- **Open-source models**: LLaVA, BLIP-2 for local processing

### Development Environment
- Python 3.11+ with uv package manager
- Existing dependencies: OpenCV, PyTorch, SAM2
- Agent OS workflow for structured development

## Success Metrics & Validation

Your implementation will be considered successful when:
1. **Accuracy**: Correctly detects 4, 5, 4 photos in test images
2. **Integration**: Seamlessly works with existing pipeline  
3. **Performance**: Processes pages in under 15 seconds
4. **Reliability**: Handles edge cases and API failures gracefully
5. **Maintainability**: Clean, documented, testable code

---

**Start implementation with Phase 1 focusing on VLM integration and enhanced SAM2 detection. This will provide immediate accuracy improvements while establishing the foundation for the full ensemble system.**

**Key Implementation Note**: Focus on getting the VLM validation loop working first - this single addition could dramatically improve accuracy by providing ground truth photo counts and validation feedback.