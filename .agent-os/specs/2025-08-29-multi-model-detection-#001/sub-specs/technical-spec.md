# Technical Specification: Multi-Model Photo Detection System

## Technical Requirements

### System Architecture
```
Input Image → VLM Analysis → Multi-Detection → Fusion → Validation → Refined Output
                    ↓             ↓           ↓         ↓
             Semantic Guide   Proposals   Candidates  Final Boxes
```

### Core Components

#### 1. VLM Integration Module (`vlm_analyzer.py`)
- **Purpose**: Provide semantic understanding and validation
- **API Integration**: OpenAI GPT-4V with structured JSON responses  
- **Input**: Raw album page images
- **Output**: Structured photo analysis with count, descriptions, and approximate locations

```python
class VLMAnalyzer:
    def analyze_album_page(self, image) -> Dict[str, Any]:
        """Return structured analysis with photo count and descriptions"""
        
    def validate_detection(self, image, bounding_boxes) -> Dict[str, Any]: 
        """Validate detection results with feedback"""
```

#### 2. Multi-Method Detection (`multi_method_detector.py`)
- **SAM2 Multi-Pass**: Variable threshold passes (permissive + standard)
- **Rectangular Detection**: Hough line detection or fine-tuned YOLO
- **Edge-Based**: Multi-threshold Canny with contour analysis  
- **Color Clustering**: K-means in Lab color space with region merging

#### 3. Proposal Fusion (`proposal_fusion.py`)  
- **Weighted Combination**: SAM2 (35%), Rectangular (25%), Edge (20%), Color (20%)
- **Semantic NMS**: VLM-guided Non-Maximum Suppression
- **Count Matching**: Ensure final results match VLM ground truth

#### 4. Validation Loop (`validation_loop.py`)
- **Iterative Refinement**: Up to 3 validation cycles with VLM feedback
- **Parameter Adjustment**: Dynamic threshold tuning based on feedback
- **Fallback Strategies**: Graceful degradation if methods fail

### Performance Requirements
- **Processing Time**: Under 15 seconds per page including VLM calls
- **Memory Usage**: Efficient handling of high-resolution album scans
- **API Rate Limits**: Respect OpenAI API limits with exponential backoff
- **Cost Optimization**: Under $0.10 per page in VLM API costs

## Approach Options

### Option 1: VLM + Multi-Method Ensemble (Recommended)
**Pros:**
- Highest accuracy potential (95%+ target achievable)
- Self-validating with VLM feedback loop
- Robust handling of edge cases through diverse detection methods
- Semantic understanding addresses SAM2's current limitations

**Cons:**
- API dependency and costs (~$0.05-0.10 per page)
- Increased processing time (10-15 seconds vs 2-3 seconds)
- More complex architecture requiring multiple integration points

**Rationale:** This approach addresses the fundamental limitation of SAM2-only detection by adding semantic understanding. The ensemble approach provides fallback options and the VLM validation ensures quality.

### Option 2: Enhanced SAM2 Only
**Pros:**
- Lower complexity and faster processing
- No external API dependencies
- Builds on existing successful SAM2 integration

**Cons:**
- Limited accuracy improvement potential (70-80% ceiling)
- No semantic validation capability
- Vulnerable to same edge cases as current implementation

**Rationale:** Rejected because manual inspection shows perfect photo identification is possible, indicating the bottleneck is semantic understanding rather than segmentation capability.

### Option 3: Custom Model Training
**Pros:**  
- Potentially highest accuracy on album-specific data
- No ongoing API costs once trained
- Full control over model behavior

**Cons:**
- Requires large labeled dataset (thousands of album pages)
- Significant training time and computational resources
- Model maintenance and versioning complexity
- Limited generalization to varied album styles

**Rationale:** Rejected due to resource requirements and timeline constraints. The VLM approach provides immediate semantic understanding without training overhead.

## External Dependencies

### Required APIs
- **OpenAI GPT-4V API**: Primary VLM provider for photo analysis and validation
  - **Justification**: Most reliable vision-language understanding currently available
  - **Fallback**: Anthropic Claude Vision API as secondary option
  - **Rate Limits**: 500 requests/minute, managed with exponential backoff

### New Python Dependencies
```python
openai>=1.0.0           # GPT-4V API integration  
anthropic>=0.8.0        # Backup VLM provider
scikit-learn>=1.3.0     # K-means clustering for color detection
ultralytics>=8.0.0      # Optional YOLO for rectangular detection
```

### Infrastructure Requirements
- **API Keys**: OpenAI API key with GPT-4V access
- **Storage**: Temporary image storage for VLM API calls
- **Network**: Reliable internet connection for API calls
- **Memory**: 4GB+ RAM for processing high-resolution album scans

## Integration Points

### Command Line Interface
```bash
# Enable multi-model detection
uv run python split_photos.py input output --use-multi-model

# Choose VLM provider  
uv run python split_photos.py input output --vlm-provider openai

# Configure validation loops
uv run python split_photos.py input output --validation-loops 3
```

### Configuration System
```python
# config.py additions
MULTI_MODEL_CONFIG = {
    'vlm_provider': 'openai',
    'detection_methods': ['sam2', 'rectangular', 'edge', 'color'],
    'fusion_weights': {'sam2': 0.35, 'rectangular': 0.25, 'edge': 0.20, 'color': 0.20},
    'max_refinement_iterations': 3,
    'enable_validation_loop': True
}
```

### Error Handling Strategy
- **VLM API Failures**: Graceful fallback to SAM2-only mode with user notification
- **Method Failures**: Individual detection method failures don't break entire pipeline
- **Rate Limiting**: Exponential backoff with jitter for API rate limit handling
- **Memory Issues**: Automatic image resizing for large album scans

## Security Considerations
- **API Key Management**: Secure storage of OpenAI/Anthropic API keys
- **Image Privacy**: Temporary image uploads to VLM APIs, automatic cleanup
- **Error Logging**: Sanitize logs to avoid exposing sensitive API responses
- **Input Validation**: Proper validation of image inputs and API responses