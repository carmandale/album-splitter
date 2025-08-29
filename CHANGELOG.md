# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Multi-Model Photo Detection System specification (#1)
  - Agent OS spec with VLM integration architecture
  - Comprehensive testing strategy for 95%+ accuracy target
  - Implementation tasks broken down into 6 phases
  - GitHub issue tracking for feature development

### Enhanced
- SAM2 integration with Segment Anything Model 2
  - Improved photo detection accuracy from ~25% to ~69%
  - Multi-pass detection with variable thresholds
  - Graceful fallback to OpenCV segmentation

### Technical
- Added Agent OS workflow structure
- Created proper specification documentation system
- Integrated GitHub issue tracking with cross-references

## [1.0.0] - 2025-08-28

### Added
- Initial album photo splitter implementation
- OpenCV-based photo detection and segmentation
- SAM2 model integration with automatic setup
- QA reporting system with confidence metrics
- Command-line interface with multiple options
- Sample test data with ground truth validation

### Technical
- Python 3.11+ support with uv package manager
- PyTorch integration for deep learning models
- Comprehensive error handling and logging
- Modular architecture for extensibility