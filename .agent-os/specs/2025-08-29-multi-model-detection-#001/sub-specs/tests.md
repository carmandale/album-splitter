# Testing Specification: Multi-Model Photo Detection System

## Unit Tests

### VLM Analyzer Tests (`test_vlm_analyzer.py`)

#### Test Coverage
- **API Integration**: Mock OpenAI GPT-4V responses and test parsing
- **Error Handling**: API failures, malformed responses, rate limiting
- **Response Validation**: JSON structure validation and data type checking
- **Prompt Engineering**: Verify prompt templates generate expected outputs

```python
def test_analyze_album_page_success():
    """Test successful VLM analysis with mock response"""
    
def test_analyze_album_page_api_failure():
    """Test graceful handling of VLM API failures"""
    
def test_validate_detection_feedback():
    """Test detection validation with mock VLM feedback"""
    
def test_prompt_template_generation():
    """Test structured prompt creation for different image types"""
```

#### Mocking Strategy
- Mock OpenAI API calls with realistic response structures
- Use test images with known photo counts for validation
- Mock rate limiting scenarios and error conditions

### Multi-Method Detection Tests (`test_multi_method_detector.py`)

#### Test Coverage
- **SAM2 Multi-Pass**: Test different threshold combinations
- **Edge Detection**: Canny threshold variations and contour filtering
- **Color Clustering**: K-means parameter tuning and region merging
- **Rectangular Detection**: Hough transform accuracy and YOLO integration

```python
def test_sam2_multipass_detection():
    """Test SAM2 with multiple threshold passes"""
    
def test_edge_based_detection():
    """Test Canny edge detection with contour analysis"""
    
def test_color_clustering_detection():
    """Test K-means clustering in Lab color space"""
    
def test_rectangular_detection():
    """Test Hough line and YOLO rectangular detection"""
```

#### Test Data
- Sample album pages with known photo boundaries
- Synthetic test images with controlled photo layouts
- Edge cases: touching photos, irregular shapes, poor quality scans

### Proposal Fusion Tests (`test_proposal_fusion.py`)

#### Test Coverage
- **Weighted Combination**: Test proposal weighting algorithms
- **Overlap Clustering**: IoU-based clustering with various thresholds
- **Semantic NMS**: VLM-guided Non-Maximum Suppression
- **Count Matching**: Ensure output matches VLM ground truth count

```python
def test_proposal_weighting():
    """Test weighted combination of detection proposals"""
    
def test_overlap_clustering():
    """Test IoU-based proposal clustering"""
    
def test_semantic_nms():
    """Test VLM-guided Non-Maximum Suppression"""
    
def test_count_validation():
    """Test final count matching with VLM analysis"""
```

### Validation Loop Tests (`test_validation_loop.py`)

#### Test Coverage
- **Iterative Refinement**: Test feedback loop convergence
- **Parameter Adjustment**: Dynamic threshold tuning validation  
- **Termination Conditions**: Early stopping and max iteration limits
- **Feedback Parsing**: VLM feedback interpretation and action generation

```python
def test_iterative_refinement():
    """Test validation loop with simulated VLM feedback"""
    
def test_parameter_adjustment():
    """Test dynamic parameter tuning based on feedback"""
    
def test_termination_conditions():
    """Test early stopping and iteration limits"""
```

## Integration Tests

### Full Pipeline Tests (`test_integration.py`)

#### Test Scenarios
- **End-to-End Processing**: Complete workflow from input image to final crops
- **API Integration**: Real VLM API calls with test images (rate-limited)
- **Fallback Behavior**: VLM API failure scenarios with SAM2 fallback
- **Configuration Testing**: Different VLM providers and parameter combinations

```python
def test_full_pipeline_success():
    """Test complete multi-model detection pipeline"""
    
def test_vlm_api_integration():
    """Test real VLM API calls with test images"""
    
def test_fallback_behavior():
    """Test graceful fallback to SAM2-only mode"""
    
def test_configuration_variations():
    """Test different provider and parameter combinations"""
```

#### Test Data Requirements
- **Known Ground Truth**: Sample album pages with manually verified photo counts
- **Diverse Layouts**: Various photo arrangements, sizes, and orientations
- **Edge Cases**: Touching photos, irregular shapes, poor scan quality
- **Performance Benchmarks**: Processing time and accuracy baselines

### Command Line Interface Tests (`test_cli.py`)

#### Test Coverage
- **Argument Parsing**: All new command line options
- **File I/O**: Input validation and output directory creation
- **Error Messages**: User-friendly error reporting and help text
- **Progress Reporting**: Status updates and completion notifications

```python
def test_multi_model_flag():
    """Test --use-multi-model command line flag"""
    
def test_vlm_provider_selection():
    """Test --vlm-provider argument parsing"""
    
def test_validation_loops_config():
    """Test --validation-loops parameter"""
```

## Feature Tests (End-to-End)

### Accuracy Validation Tests

#### Ground Truth Comparison
- **Sample Album Pages**: Test on provided album pages with known photo counts
- **Expected Results**: 
  - Album01_0001: Detect all 4 photos correctly
  - Album01_0002: Detect all 5 photos correctly  
  - Album01_0003: Detect all 4 photos correctly (no over-segmentation)

```python
def test_sample_album_accuracy():
    """Test accuracy on provided sample album pages"""
    
def test_ground_truth_validation():
    """Compare detection results against manual annotations"""
```

#### Success Criteria
- **Detection Accuracy**: 95%+ correct photo identification
- **Localization Accuracy**: IoU > 0.8 with ground truth bounding boxes
- **No False Positives**: Avoid detecting non-photo regions as photos
- **No False Negatives**: Detect all actual photos on each page

### Performance Tests

#### Processing Time Validation
```python
def test_processing_speed():
    """Test processing time under 15 seconds per page"""
    
def test_memory_usage():
    """Test memory consumption with high-resolution images"""
    
def test_api_cost_tracking():
    """Monitor VLM API costs per page"""
```

#### Performance Benchmarks
- **Processing Speed**: Under 15 seconds per page including VLM calls
- **Memory Usage**: Efficient handling without memory leaks
- **API Cost**: Under $0.10 per page in VLM API usage

### Reliability Tests

#### Error Handling Validation
```python
def test_api_failure_recovery():
    """Test graceful handling of VLM API failures"""
    
def test_malformed_image_handling():
    """Test robustness with corrupted or invalid images"""
    
def test_resource_cleanup():
    """Test proper cleanup of temporary files and API connections"""
```

## Mocking Requirements

### VLM API Mocking
- **OpenAI GPT-4V**: Mock structured JSON responses for photo analysis
- **Rate Limiting**: Simulate API rate limits and backoff behavior
- **Error Conditions**: Network failures, invalid API keys, malformed responses

### File System Mocking
- **Image I/O**: Mock image loading and saving operations
- **Temporary Files**: Mock temporary file creation and cleanup
- **Directory Operations**: Mock output directory creation and validation

### External Dependencies Mocking
- **SAM2 Model**: Mock model loading and inference for faster tests
- **OpenCV Operations**: Mock expensive image processing operations
- **Network Requests**: Mock all external API calls for offline testing

## Test Data Management

### Test Image Collection
- **Sample Albums**: Provided test images with known ground truth
- **Synthetic Images**: Generated test cases with controlled parameters
- **Edge Cases**: Challenging scenarios for robustness testing

### Ground Truth Annotations
- **Bounding Boxes**: Manual annotation of photo boundaries
- **Photo Counts**: Verified photo counts for each test image
- **Quality Metrics**: Expected crop quality and boundary precision

### Test Environment Setup
- **API Keys**: Test API keys with appropriate rate limits
- **Model Files**: Test model downloads and setup procedures
- **Configuration**: Test configuration files and environment variables

## Continuous Integration

### Test Automation
- **Unit Test Suite**: Fast tests for all individual components
- **Integration Tests**: Slower tests with real API calls (rate-limited)
- **Performance Benchmarks**: Automated performance regression detection

### Quality Gates
- **Code Coverage**: Minimum 80% test coverage for all new modules
- **Performance Regression**: No degradation in processing speed
- **Accuracy Maintenance**: Maintain 95%+ accuracy on test dataset