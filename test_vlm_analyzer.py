"""
Unit tests for VLM Analyzer module

Tests the Vision-Language Model integration for photo detection and validation.
Uses mocked API responses to avoid actual API calls during testing.
"""

import pytest
import json
from unittest.mock import Mock, patch, MagicMock
import numpy as np
from pathlib import Path

from vlm_analyzer import (
    VLMAnalyzer, 
    AlbumPageAnalysis, 
    ValidationResult,
    PhotoDescription,
    analyze_album_page,
    validate_detection
)


class TestVLMAnalyzer:
    """Test cases for VLMAnalyzer class"""
    
    def test_init_openai_provider(self):
        """Test initialization with OpenAI provider"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer(provider='openai')
            
            assert analyzer.provider == 'openai'
            assert analyzer.model == 'gpt-4-vision-preview'
            assert analyzer.client is not None
    
    def test_init_anthropic_provider(self):
        """Test initialization with Anthropic provider"""
        with patch('vlm_analyzer.anthropic') as mock_anthropic:
            mock_anthropic.Anthropic.return_value = MagicMock()
            
            analyzer = VLMAnalyzer(provider='anthropic')
            
            assert analyzer.provider == 'anthropic'
            assert analyzer.model == 'claude-3-sonnet-20240229'
            assert analyzer.client is not None
    
    def test_init_invalid_provider(self):
        """Test initialization with invalid provider raises error"""
        with pytest.raises(ValueError, match="Unsupported provider"):
            VLMAnalyzer(provider='invalid')
    
    def test_encode_image_numpy_array(self):
        """Test encoding numpy array to base64"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer()
            
            # Create test image (small RGB array)
            test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            
            result = analyzer._encode_image(test_image)
            
            assert isinstance(result, str)
            assert len(result) > 0
            # Base64 encoded image should be much longer than original
            assert len(result) > 100
    
    def test_encode_image_file_path(self):
        """Test encoding image from file path"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer()
            
            # Mock file reading
            with patch('builtins.open', mock_open_file_bytes(b'fake_image_data')):
                with patch.object(Path, 'exists', return_value=True):
                    result = analyzer._encode_image('/fake/path/image.jpg')
            
            assert isinstance(result, str)
            assert len(result) > 0
    
    def test_encode_image_file_not_found(self):
        """Test encoding non-existent file raises error"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer()
            
            with pytest.raises(FileNotFoundError):
                analyzer._encode_image('/nonexistent/file.jpg')
    
    @patch('vlm_analyzer.time.time')
    @patch('vlm_analyzer.time.sleep')
    def test_rate_limit_check(self, mock_sleep, mock_time):
        """Test rate limiting functionality"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer()
            
            # Simulate times that require rate limiting
            mock_time.side_effect = [0, 0.5, 1.5]  # last_request=0, current=0.5, after_sleep=1.5
            
            analyzer.last_request_time = 0
            analyzer._rate_limit_check()
            
            # Should sleep for 0.5 seconds (1.0 - 0.5)
            mock_sleep.assert_called_once_with(0.5)
    
    @patch('vlm_analyzer.openai')
    def test_make_api_request_openai_success(self, mock_openai):
        """Test successful OpenAI API request"""
        # Mock OpenAI response
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "test response"
        mock_openai.OpenAI.return_value.chat.completions.create.return_value = mock_response
        
        analyzer = VLMAnalyzer(provider='openai')
        
        result = analyzer._make_api_request("test prompt", "fake_base64_image")
        
        assert result == "test response"
        mock_openai.OpenAI.return_value.chat.completions.create.assert_called_once()
    
    @patch('vlm_analyzer.anthropic')
    def test_make_api_request_anthropic_success(self, mock_anthropic):
        """Test successful Anthropic API request"""
        # Mock Anthropic response
        mock_response = MagicMock()
        mock_response.content[0].text = "test response"
        mock_anthropic.Anthropic.return_value.messages.create.return_value = mock_response
        
        analyzer = VLMAnalyzer(provider='anthropic')
        
        result = analyzer._make_api_request("test prompt", "fake_base64_image")
        
        assert result == "test response"
        mock_anthropic.Anthropic.return_value.messages.create.assert_called_once()
    
    def test_parse_json_response_valid(self):
        """Test parsing valid JSON response"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer()
            
            # Test data matching AlbumPageAnalysis schema
            test_response = '''
            {
                "photo_count": 3,
                "descriptions": [
                    {
                        "id": 1,
                        "location": "top-left",
                        "size": "medium",
                        "shape": "rectangular",
                        "content": "family portrait"
                    }
                ],
                "confidence": 0.95,
                "notes": "Clear album page"
            }
            '''
            
            result = analyzer._parse_json_response(test_response, AlbumPageAnalysis)
            
            assert isinstance(result, AlbumPageAnalysis)
            assert result.photo_count == 3
            assert len(result.descriptions) == 1
            assert result.descriptions[0].location == "top-left"
            assert result.confidence == 0.95
    
    def test_parse_json_response_with_extra_text(self):
        """Test parsing JSON response with extra text around JSON"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer()
            
            # Response with extra text before and after JSON
            test_response = '''
            Here is my analysis:
            
            {
                "photo_count": 2,
                "descriptions": [],
                "confidence": 0.8
            }
            
            I hope this helps!
            '''
            
            result = analyzer._parse_json_response(test_response, AlbumPageAnalysis)
            
            assert isinstance(result, AlbumPageAnalysis)
            assert result.photo_count == 2
            assert result.confidence == 0.8
    
    def test_parse_json_response_invalid(self):
        """Test parsing invalid JSON response raises error"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer()
            
            with pytest.raises(ValueError, match="Invalid JSON response"):
                analyzer._parse_json_response("invalid json", AlbumPageAnalysis)
    
    @patch.object(VLMAnalyzer, '_make_api_request')
    @patch.object(VLMAnalyzer, '_encode_image')
    def test_analyze_album_page_success(self, mock_encode, mock_api):
        """Test successful album page analysis"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            # Setup mocks
            mock_encode.return_value = "fake_base64"
            mock_api.return_value = json.dumps({
                "photo_count": 4,
                "descriptions": [
                    {
                        "id": 1,
                        "location": "top-left",
                        "size": "large",
                        "shape": "rectangular",
                        "content": "wedding photo"
                    }
                ],
                "confidence": 0.92,
                "notes": "High quality scan"
            })
            
            analyzer = VLMAnalyzer()
            test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            
            result = analyzer.analyze_album_page(test_image)
            
            assert isinstance(result, AlbumPageAnalysis)
            assert result.photo_count == 4
            assert len(result.descriptions) == 1
            assert result.descriptions[0].content == "wedding photo"
            assert result.confidence == 0.92
    
    @patch.object(VLMAnalyzer, '_make_api_request')
    @patch.object(VLMAnalyzer, '_encode_image')
    def test_analyze_album_page_api_failure(self, mock_encode, mock_api):
        """Test album page analysis with API failure"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            # Setup mocks
            mock_encode.return_value = "fake_base64"
            mock_api.side_effect = Exception("API Error")
            
            analyzer = VLMAnalyzer()
            test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            
            result = analyzer.analyze_album_page(test_image)
            
            # Should return fallback analysis
            assert isinstance(result, AlbumPageAnalysis)
            assert result.photo_count == 0
            assert result.confidence == 0.0
            assert "Analysis failed" in result.notes
    
    @patch.object(VLMAnalyzer, '_make_api_request')
    @patch.object(VLMAnalyzer, '_encode_image')
    def test_validate_detection_success(self, mock_encode, mock_api):
        """Test successful detection validation"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            # Setup mocks
            mock_encode.return_value = "fake_base64"
            mock_api.return_value = json.dumps({
                "all_correct": True,
                "missed_regions": [],
                "false_positives": [],
                "feedback": "All detections look correct"
            })
            
            analyzer = VLMAnalyzer()
            test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            test_boxes = [[10, 20, 30, 40], [50, 60, 70, 80]]
            
            result = analyzer.validate_detection(test_image, test_boxes)
            
            assert isinstance(result, ValidationResult)
            assert result.all_correct is True
            assert len(result.missed_regions) == 0
            assert len(result.false_positives) == 0
            assert "correct" in result.feedback
    
    def test_get_model_info(self):
        """Test getting model configuration info"""
        with patch('vlm_analyzer.openai') as mock_openai:
            mock_openai.OpenAI.return_value = MagicMock()
            
            analyzer = VLMAnalyzer(provider='openai')
            info = analyzer.get_model_info()
            
            assert info['provider'] == 'openai'
            assert info['model'] == 'gpt-4-vision-preview'
            assert info['available'] is True
            assert 'openai_available' in info
            assert 'anthropic_available' in info


class TestConvenienceFunctions:
    """Test convenience functions"""
    
    @patch('vlm_analyzer.VLMAnalyzer')
    def test_analyze_album_page_function(self, mock_analyzer_class):
        """Test convenience analyze_album_page function"""
        mock_analyzer = MagicMock()
        mock_analyzer_class.return_value = mock_analyzer
        
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        analyze_album_page(test_image, provider='openai')
        
        mock_analyzer_class.assert_called_once_with(provider='openai')
        mock_analyzer.analyze_album_page.assert_called_once_with(test_image)
    
    @patch('vlm_analyzer.VLMAnalyzer')
    def test_validate_detection_function(self, mock_analyzer_class):
        """Test convenience validate_detection function"""
        mock_analyzer = MagicMock()
        mock_analyzer_class.return_value = mock_analyzer
        
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        test_boxes = [[10, 20, 30, 40]]
        
        validate_detection(test_image, test_boxes, provider='anthropic')
        
        mock_analyzer_class.assert_called_once_with(provider='anthropic')
        mock_analyzer.validate_detection.assert_called_once_with(test_image, test_boxes)


# Helper function for mocking file operations
def mock_open_file_bytes(read_data):
    """Create a mock for opening files in binary mode"""
    mock_open = MagicMock()
    mock_file = MagicMock()
    mock_file.read.return_value = read_data
    mock_file.__enter__.return_value = mock_file
    mock_open.return_value = mock_file
    return mock_open


if __name__ == '__main__':
    pytest.main([__file__, '-v'])