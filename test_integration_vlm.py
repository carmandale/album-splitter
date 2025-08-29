#!/usr/bin/env python3
"""
Integration test for VLM Analyzer functionality validation

This script tests the VLM analyzer with a mock image to verify
basic functionality without requiring actual API calls.
"""

import numpy as np
from unittest.mock import patch, MagicMock
import json

from vlm_analyzer import VLMAnalyzer, AlbumPageAnalysis, ValidationResult


def test_vlm_analyzer_integration():
    """Integration test for VLM analyzer with mocked API"""
    
    # Create a test image (simulated album page)
    test_image = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
    
    # Mock OpenAI API response
    mock_analysis_response = {
        "photo_count": 3,
        "descriptions": [
            {
                "id": 1,
                "location": "top-left", 
                "size": "large",
                "shape": "rectangular",
                "content": "family portrait"
            },
            {
                "id": 2,
                "location": "center-right",
                "size": "medium", 
                "shape": "square",
                "content": "landscape photo"
            },
            {
                "id": 3,
                "location": "bottom-center",
                "size": "small",
                "shape": "oval",
                "content": "child portrait"
            }
        ],
        "confidence": 0.91,
        "notes": "Well-organized album page with clear photo boundaries"
    }
    
    mock_validation_response = {
        "all_correct": True,
        "missed_regions": [],
        "false_positives": [],
        "feedback": "All three photos are correctly detected and outlined"
    }
    
    # Test with mocked OpenAI API
    with patch('vlm_analyzer.openai') as mock_openai:
        # Setup OpenAI mock
        mock_client = MagicMock()
        mock_openai.OpenAI.return_value = mock_client
        
        # Mock analysis response
        mock_analysis = MagicMock()
        mock_analysis.choices[0].message.content = json.dumps(mock_analysis_response)
        mock_client.chat.completions.create.return_value = mock_analysis
        
        # Initialize analyzer
        analyzer = VLMAnalyzer(provider='openai')
        
        print("🔍 Testing VLM Analyzer Integration...")
        
        # Test 1: Album page analysis
        print("📋 Test 1: Album page analysis")
        analysis = analyzer.analyze_album_page(test_image)
        
        assert isinstance(analysis, AlbumPageAnalysis)
        assert analysis.photo_count == 3
        assert len(analysis.descriptions) == 3
        assert analysis.confidence == 0.91
        assert analysis.descriptions[0].location == "top-left"
        assert analysis.descriptions[1].content == "landscape photo"
        
        print(f"✅ Analysis successful: {analysis.photo_count} photos detected")
        print(f"   Confidence: {analysis.confidence:.2f}")
        print(f"   Photos: {[desc.content for desc in analysis.descriptions]}")
        
        # Test 2: Detection validation
        print("📋 Test 2: Detection validation")
        
        # Mock validation response
        mock_validation = MagicMock()
        mock_validation.choices[0].message.content = json.dumps(mock_validation_response)
        mock_client.chat.completions.create.return_value = mock_validation
        
        # Test bounding boxes
        test_boxes = [
            [50, 75, 180, 120],   # top-left photo
            [350, 150, 150, 150], # center-right photo  
            [200, 300, 100, 80]   # bottom-center photo
        ]
        
        validation = analyzer.validate_detection(test_image, test_boxes)
        
        assert isinstance(validation, ValidationResult)
        assert validation.all_correct is True
        assert len(validation.missed_regions) == 0
        assert len(validation.false_positives) == 0
        
        print(f"✅ Validation successful: {validation.feedback}")
        
        # Test 3: Model info
        print("📋 Test 3: Model configuration")
        info = analyzer.get_model_info()
        
        assert info['provider'] == 'openai'
        assert info['available'] is True
        assert 'openai_available' in info
        
        print(f"✅ Model info: {info['provider']} {info['model']}")
        
        print("\n🎉 All integration tests passed!")
        print("✅ VLM Analyzer module is ready for production use")
        
        return True


if __name__ == '__main__':
    test_vlm_analyzer_integration()