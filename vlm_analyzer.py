"""
VLM (Vision-Language Model) Analyzer for Multi-Model Photo Detection System

This module integrates with Vision-Language Models (primarily OpenAI GPT-4V) to provide
semantic understanding and validation for photo detection on album pages.
"""

import base64
import json
import logging
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
import time

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    openai = None

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    anthropic = None

# Configure logging
logger = logging.getLogger(__name__)

# Pydantic models for structured responses
class PhotoDescription(BaseModel):
    """Individual photo description from VLM analysis"""
    id: int = Field(description="Photo identifier number")
    location: str = Field(description="Spatial location description (e.g., 'top-left', 'center')")
    size: str = Field(description="Relative size (small/medium/large)")
    shape: str = Field(description="Shape description (rectangular/square/oval/irregular)")
    content: str = Field(description="Brief content description")
    approximate_bbox: Optional[List[float]] = Field(None, description="Rough bounding box as [x, y, w, h] percentages")

class AlbumPageAnalysis(BaseModel):
    """Structured VLM analysis of an album page"""
    photo_count: int = Field(description="Total number of distinct photos detected")
    descriptions: List[PhotoDescription] = Field(description="List of individual photo descriptions")
    confidence: float = Field(default=0.0, description="Analysis confidence score 0-1")
    notes: Optional[str] = Field(None, description="Additional observations or notes")

class ValidationResult(BaseModel):
    """VLM validation of detection results"""
    all_correct: bool = Field(description="Whether all photos are correctly detected")
    missed_regions: List[str] = Field(default_factory=list, description="Descriptions of missed photo regions")
    false_positives: List[int] = Field(default_factory=list, description="Indices of false positive detections")
    feedback: str = Field(description="Natural language feedback for improvements")
    suggested_adjustments: Optional[Dict[str, Any]] = Field(None, description="Specific parameter adjustments")

class VLMAnalyzer:
    """Vision-Language Model analyzer for photo detection"""
    
    # Prompt templates
    ANALYSIS_PROMPT = """Analyze this scanned album page and provide a structured analysis of the individual photos.

Look carefully at the image and identify each distinct photograph. Photos may be:
- Rectangular, square, oval, or irregular shapes
- Various sizes from small snapshots to large portraits
- Mounted with or without borders
- Sometimes touching or overlapping

For each photo you identify, describe:
1. Its location on the page (using terms like top-left, center, bottom-right, etc.)
2. Relative size (small/medium/large)
3. Shape (rectangular/square/oval/irregular)
4. Brief content description
5. Approximate position as percentage of image (optional)

Be precise with the count - this is critical for automation.
Ignore any text, decorations, or album page backgrounds - only count actual photographs.

Respond with a JSON object matching this structure:
{
  "photo_count": <total number of distinct photos>,
  "descriptions": [
    {
      "id": 1,
      "location": "top-left",
      "size": "medium",
      "shape": "rectangular", 
      "content": "couple portrait",
      "approximate_bbox": [10, 15, 40, 35]
    }
  ],
  "confidence": 0.95,
  "notes": "Clear album page with well-defined photo boundaries"
}"""

    VALIDATION_PROMPT = """I've drawn bounding boxes on this album page showing detected photo regions.

Please verify the detection results:
1. Are all actual photos correctly outlined with bounding boxes?
2. Are there any photos that were missed completely?
3. Are there any bounding boxes that don't actually contain photos (false positives)?
4. Overall assessment: are the detections correct?

If you find issues, please provide specific feedback about:
- Which regions were missed (describe their location and content)
- Which bounding boxes are false positives (by their approximate position)
- Suggestions for improving the detection

Respond with a JSON object:
{
  "all_correct": true/false,
  "missed_regions": ["description of missed photo 1", "description of missed photo 2"],
  "false_positives": [1, 3], 
  "feedback": "detailed feedback for improvements",
  "suggested_adjustments": {"parameter": "value"}
}"""
    
    def __init__(self, provider: str = 'openai', api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize VLM analyzer
        
        Args:
            provider: VLM provider ('openai' or 'anthropic')
            api_key: API key (if None, will use environment variable)
            model: Specific model name (uses provider default if None)
        """
        self.provider = provider.lower()
        self.api_key = api_key
        self.model = model
        self.client = None
        
        # Default models
        if self.model is None:
            if self.provider == 'openai':
                self.model = 'gpt-4-vision-preview'
            elif self.provider == 'anthropic':
                self.model = 'claude-3-sonnet-20240229'
        
        # Initialize API client
        self._initialize_client()
        
        # Rate limiting tracking
        self.last_request_time = 0
        self.min_request_interval = 1.0  # Minimum seconds between requests
        
    def _initialize_client(self):
        """Initialize the appropriate API client"""
        if self.provider == 'openai':
            if not OPENAI_AVAILABLE:
                raise ImportError("OpenAI package not installed. Run: uv add openai")
            
            if self.api_key:
                self.client = openai.OpenAI(api_key=self.api_key)
            else:
                self.client = openai.OpenAI()  # Uses OPENAI_API_KEY env var
                
        elif self.provider == 'anthropic':
            if not ANTHROPIC_AVAILABLE:
                raise ImportError("Anthropic package not installed. Run: uv add anthropic")
            
            if self.api_key:
                self.client = anthropic.Anthropic(api_key=self.api_key)
            else:
                self.client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var
        else:
            raise ValueError(f"Unsupported provider: {self.provider}. Use 'openai' or 'anthropic'")
    
    def _encode_image(self, image: Union[np.ndarray, str, Path]) -> str:
        """
        Encode image to base64 string for API consumption
        
        Args:
            image: Image as numpy array, file path, or Path object
            
        Returns:
            Base64 encoded image string
        """
        if isinstance(image, (str, Path)):
            # Load image from file
            image_path = Path(image)
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            with open(image_path, 'rb') as f:
                image_bytes = f.read()
        else:
            # Convert numpy array to bytes
            if isinstance(image, np.ndarray):
                # Convert BGR to RGB if needed
                if len(image.shape) == 3 and image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Convert to PIL Image
                pil_image = Image.fromarray(image)
                
                # Convert to bytes
                buffer = BytesIO()
                pil_image.save(buffer, format='JPEG', quality=85)
                image_bytes = buffer.getvalue()
            else:
                raise TypeError("Image must be numpy array, file path, or Path object")
        
        return base64.b64encode(image_bytes).decode('utf-8')
    
    def _rate_limit_check(self):
        """Ensure minimum interval between API requests"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            logger.debug(f"Rate limiting: sleeping {sleep_time:.2f} seconds")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    @retry(
        retry=retry_if_exception_type((Exception,)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    def _make_api_request(self, prompt: str, image_b64: str) -> str:
        """
        Make API request with retry logic
        
        Args:
            prompt: Text prompt for the VLM
            image_b64: Base64 encoded image
            
        Returns:
            Raw response text from the VLM
        """
        self._rate_limit_check()
        
        try:
            if self.provider == 'openai':
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_b64}",
                                        "detail": "high"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=1000,
                    temperature=0.1
                )
                return response.choices[0].message.content
                
            elif self.provider == 'anthropic':
                message = self.client.messages.create(
                    model=self.model,
                    max_tokens=1000,
                    temperature=0.1,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/jpeg",
                                        "data": image_b64
                                    }
                                },
                                {"type": "text", "text": prompt}
                            ]
                        }
                    ]
                )
                return message.content[0].text
                
        except Exception as e:
            logger.error(f"API request failed: {str(e)}")
            raise
    
    def _parse_json_response(self, response_text: str, model_class: BaseModel) -> BaseModel:
        """
        Parse and validate JSON response from VLM
        
        Args:
            response_text: Raw response text from VLM
            model_class: Pydantic model class for validation
            
        Returns:
            Validated Pydantic model instance
        """
        try:
            # Try to extract JSON from response (handle cases where VLM adds extra text)
            response_text = response_text.strip()
            
            # Look for JSON object in the response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            
            if json_start == -1 or json_end == 0:
                raise ValueError("No JSON object found in response")
            
            json_text = response_text[json_start:json_end]
            parsed_data = json.loads(json_text)
            
            # Validate with Pydantic model
            return model_class(**parsed_data)
            
        except (json.JSONDecodeError, ValidationError) as e:
            logger.error(f"Failed to parse VLM response: {str(e)}")
            logger.error(f"Raw response: {response_text}")
            raise ValueError(f"Invalid JSON response from VLM: {str(e)}")
    
    def analyze_album_page(self, image: Union[np.ndarray, str, Path]) -> AlbumPageAnalysis:
        """
        Analyze album page to count and describe photos
        
        Args:
            image: Album page image (numpy array, file path, or Path object)
            
        Returns:
            Structured analysis of photos on the page
        """
        logger.info(f"Analyzing album page with {self.provider} {self.model}")
        
        try:
            # Encode image for API
            image_b64 = self._encode_image(image)
            
            # Make API request
            response_text = self._make_api_request(self.ANALYSIS_PROMPT, image_b64)
            
            # Parse and validate response
            analysis = self._parse_json_response(response_text, AlbumPageAnalysis)
            
            logger.info(f"Analysis complete: {analysis.photo_count} photos detected")
            return analysis
            
        except Exception as e:
            logger.error(f"Album page analysis failed: {str(e)}")
            # Return fallback analysis
            return AlbumPageAnalysis(
                photo_count=0,
                descriptions=[],
                confidence=0.0,
                notes=f"Analysis failed: {str(e)}"
            )
    
    def validate_detection(self, image: Union[np.ndarray, str, Path], 
                          bounding_boxes: List[List[float]]) -> ValidationResult:
        """
        Validate detection results by overlaying bounding boxes and getting VLM feedback
        
        Args:
            image: Original album page image
            bounding_boxes: List of bounding boxes as [x, y, w, h] in pixels
            
        Returns:
            Validation feedback from VLM
        """
        logger.info(f"Validating {len(bounding_boxes)} detections with {self.provider}")
        
        try:
            # Create image with bounding boxes overlay
            if isinstance(image, (str, Path)):
                img_array = cv2.imread(str(image))
            else:
                img_array = image.copy()
            
            # Draw bounding boxes
            for i, bbox in enumerate(bounding_boxes):
                x, y, w, h = [int(coord) for coord in bbox]
                cv2.rectangle(img_array, (x, y), (x + w, y + h), (0, 255, 0), 3)
                cv2.putText(img_array, str(i + 1), (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Encode annotated image
            image_b64 = self._encode_image(img_array)
            
            # Make API request  
            response_text = self._make_api_request(self.VALIDATION_PROMPT, image_b64)
            
            # Parse and validate response
            validation = self._parse_json_response(response_text, ValidationResult)
            
            logger.info(f"Validation complete: {'PASSED' if validation.all_correct else 'FAILED'}")
            return validation
            
        except Exception as e:
            logger.error(f"Detection validation failed: {str(e)}")
            # Return fallback validation
            return ValidationResult(
                all_correct=False,
                missed_regions=[],
                false_positives=[],
                feedback=f"Validation failed: {str(e)}"
            )
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current VLM configuration
        
        Returns:
            Dictionary with model configuration details
        """
        return {
            'provider': self.provider,
            'model': self.model,
            'available': self.client is not None,
            'openai_available': OPENAI_AVAILABLE,
            'anthropic_available': ANTHROPIC_AVAILABLE
        }

# Convenience functions for easy integration
def analyze_album_page(image: Union[np.ndarray, str, Path], 
                      provider: str = 'openai') -> AlbumPageAnalysis:
    """
    Quick analysis of an album page
    
    Args:
        image: Album page image
        provider: VLM provider to use
        
    Returns:
        Photo analysis results
    """
    analyzer = VLMAnalyzer(provider=provider)
    return analyzer.analyze_album_page(image)

def validate_detection(image: Union[np.ndarray, str, Path],
                      bounding_boxes: List[List[float]],
                      provider: str = 'openai') -> ValidationResult:
    """
    Quick validation of detection results
    
    Args:
        image: Album page image
        bounding_boxes: Detection results to validate
        provider: VLM provider to use
        
    Returns:
        Validation feedback
    """
    analyzer = VLMAnalyzer(provider=provider)
    return analyzer.validate_detection(image, bounding_boxes)