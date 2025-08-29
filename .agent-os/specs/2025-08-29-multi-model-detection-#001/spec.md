# Multi-Model Photo Detection System

**Created:** 2025-08-29  
**GitHub Issue:** [#1](https://github.com/carmandale/album-splitter/issues/1)  
**Status:** Planning

## Overview

Implement a multi-model ensemble system combining Vision-Language Models (VLM) with multiple detection methods to achieve 95%+ accuracy in detecting individual photos on scanned album pages, addressing current SAM2 limitations of ~69% accuracy.

## User Stories

### Story 1: Accurate Multi-Photo Detection
**As a** user processing scanned album pages  
**I want** the system to correctly identify all individual photos on each page  
**So that** I can extract high-quality crops of every photo without manual intervention

**Workflow:**
1. User runs `uv run python split_photos.py sample_input sample_output --use-multi-model`
2. System analyzes each album page using VLM to count and describe photos
3. Multiple detection methods generate region proposals (SAM2, edge detection, color clustering)
4. Intelligent fusion combines proposals using VLM guidance
5. Validation loop verifies results and refines if needed
6. System outputs individual photo crops with confidence scores

**Success Criteria:**
- Album01_0001: Detects all 4 photos (currently detects 1)
- Album01_0002: Detects all 5 photos (currently detects 2)
- Album01_0003: Detects all 4 photos without over-segmentation (currently detects 6)

### Story 2: Self-Validating Detection
**As a** user processing diverse album layouts  
**I want** the system to validate its own detection results  
**So that** I can trust the output quality without manual verification

**Workflow:**
1. System generates initial detection proposals from multiple methods
2. VLM analyzes the original image to provide ground truth photo count and descriptions
3. System draws bounding boxes on image and asks VLM for validation feedback
4. If validation fails, system iteratively refines detection parameters
5. Process repeats until VLM confirms all photos are correctly detected
6. System outputs final results with detailed confidence reporting

### Story 3: Robust Edge Case Handling
**As a** user with varied album scanning quality  
**I want** the system to handle challenging cases like touching photos and poor scan quality  
**So that** I can process any album without preprocessing requirements

**Workflow:**
1. User processes albums with challenging characteristics (touching photos, varied shapes, poor scans)
2. Ensemble detection methods provide diverse perspectives on photo boundaries
3. VLM provides semantic understanding to disambiguate complex cases
4. Fusion system intelligently combines proposals based on contextual relevance
5. System maintains 95%+ accuracy even on challenging edge cases

## Spec Scope

1. **VLM Integration Module**: OpenAI GPT-4V API integration with structured prompts for photo analysis and validation
2. **Multi-Method Detection Ensemble**: SAM2 multi-pass, edge-based segmentation, color clustering, and rectangular detection methods
3. **Intelligent Proposal Fusion**: Weighted combination system with semantic Non-Maximum Suppression guided by VLM insights
4. **Validation & Refinement Loop**: Iterative improvement system with VLM feedback for detection quality assurance
5. **Pipeline Integration**: Seamless integration with existing split_photos.py workflow with new command line options

## Out of Scope

- Custom model training or fine-tuning (using pre-trained models only)
- Real-time processing optimization (batch processing focus)
- GUI interface development (command-line interface only)
- Support for non-photo content detection (documents, text, etc.)
- Batch processing optimization across multiple album pages

## Expected Deliverable

1. **Perfect Sample Detection**: System correctly identifies 4, 5, and 4 photos respectively in the three provided sample album pages with 100% accuracy
2. **Production-Ready Integration**: Multi-model system integrates seamlessly with existing pipeline, accessible via `--use-multi-model` flag with graceful fallback to SAM2-only mode
3. **Comprehensive Quality Assurance**: Enhanced QA reporting includes confidence scores, method contributions, VLM validation results, and processing time metrics for full transparency

## Spec Documentation

This specification is supported by the following detailed documentation:

- **Main Specification**: `.agent-os/specs/2025-08-29-multi-model-detection-#001/spec.md` (this file)
- **Technical Implementation**: `.agent-os/specs/2025-08-29-multi-model-detection-#001/sub-specs/technical-spec.md`
- **Testing Strategy**: `.agent-os/specs/2025-08-29-multi-model-detection-#001/sub-specs/tests.md`
- **Implementation Tasks**: `.agent-os/specs/2025-08-29-multi-model-detection-#001/tasks.md`
- **GitHub Issue**: `.github/issues/001-multi-model-detection.md`
- **AI Implementation Guide**: `AI_AGENT_PROMPT.md`