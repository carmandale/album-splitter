# Product Roadmap

> Last Updated: 2025-08-28
> Version: 1.0.0
> Status: Planning

## Phase 1: Core MVP Consolidation (1 week)

**Goal:** Stabilize and document the existing core functionality
**Success Criteria:** All core features work reliably, comprehensive documentation, basic testing framework

### Must-Have Features

- [ ] Code review and refactoring of split_photos.py - Clean up existing implementation `S`
- [ ] Comprehensive CLI argument validation and error handling `S` 
- [ ] Basic test suite with sample album pages `M`
- [ ] Performance benchmarking and optimization `M`
- [ ] Complete API documentation and code comments `S`

### Should-Have Features  

- [ ] Input format validation and error messages `S`
- [ ] Progress indicators for batch processing `S`
- [ ] Memory usage optimization for large images `M`

### Dependencies

- Existing codebase analysis and cleanup
- Sample test datasets for validation

## Phase 2: Enhanced Quality Assurance (2 weeks)

**Goal:** Improve confidence scoring accuracy and QA reporting system  
**Success Criteria:** >95% accuracy in confidence scoring, improved HTML reports, better edge case handling

### Must-Have Features

- [ ] Refined confidence scoring algorithm with more weight factors `L`
- [ ] Enhanced HTML report with sorting and filtering capabilities `M`
- [ ] Copy non-OK overlays to _reports/needs_review/ directory `S`
- [ ] Batch statistics and processing summaries `M`
- [ ] Algorithm parameter auto-tuning based on dataset analysis `L`

### Should-Have Features

- [ ] Interactive HTML report with zoom and comparison tools `L`
- [ ] Export problematic cases for manual review workflow `M`  
- [ ] Confidence threshold customization per project `S`

### Dependencies

- Phase 1 stable core functionality
- Real-world testing datasets

## Phase 3: Scale and Polish (2 weeks)

**Goal:** Handle large-scale processing and improve user experience
**Success Criteria:** Process 1000+ pages reliably, parallel processing, robust error recovery

### Must-Have Features

- [ ] Parallel processing with multiprocessing for batch operations `L`
- [ ] Resume functionality for interrupted processing sessions `M`
- [ ] Robust error recovery and skipped file handling `M`
- [ ] Console entry point: `uv run split_photos <input> <output>` `S`
- [ ] Comprehensive logging and debugging options `M`

### Should-Have Features

- [ ] Processing time estimation and ETA display `S`
- [ ] Disk space monitoring and cleanup utilities `S`
- [ ] Automated backup of original files option `M`

### Dependencies

- Phase 2 QA improvements
- Large-scale testing datasets

## Phase 4: Advanced Features (3 weeks)

**Goal:** Add intelligent features and workflow improvements
**Success Criteria:** Smart cropping assistance, advanced splitting algorithms, workflow integration

### Must-Have Features

- [ ] Face/pose detection fallback for ambiguous splits `XL`
- [ ] Smart border detection for irregular photo shapes `L`
- [ ] Batch processing with different parameter sets per folder `M`
- [ ] Integration with common photo management tools `L`
- [ ] Advanced texture analysis for better photo detection `L`

### Should-Have Features

- [ ] ML-based confidence scoring improvements `XL`
- [ ] Custom photo shape detection (circles, ovals) `L`
- [ ] Metadata preservation from original scans `M`

### Dependencies

- Phase 3 scale improvements
- Advanced computer vision research
- User feedback from real-world usage

## Phase 5: Enterprise and GUI Features (3+ weeks)

**Goal:** Enterprise-grade features and optional GUI for complex workflows
**Success Criteria:** GUI review mode, enterprise deployment options, advanced workflow integration

### Must-Have Features

- [ ] GUI review mode with lasso selection for manual adjustments `XL`
- [ ] Batch processing server with REST API `XL`
- [ ] Integration with scanning software workflows `L`
- [ ] Enterprise reporting and analytics dashboard `L`
- [ ] Multi-user processing and review workflows `XL`

### Should-Have Features

- [ ] Cloud processing integration (AWS, Google Cloud) `XL`  
- [ ] Mobile app for field review and quality control `XL`
- [ ] Advanced ML model training pipeline `XL`

### Dependencies

- Phase 4 advanced features
- Enterprise user requirements
- Cloud infrastructure setup
- GUI framework selection

---

## Overall Timeline: 11-13 weeks

**Milestones:**
- **Week 1:** Core MVP stable
- **Week 3:** Enhanced QA system  
- **Week 5:** Scale processing capabilities
- **Week 8:** Advanced intelligent features
- **Week 11+:** Enterprise and GUI capabilities

**Success Metrics:**
- **Accuracy:** >90% pages split correctly on first pass
- **Performance:** <5s per page processing time  
- **Reliability:** Handle 1000+ page batches without failure
- **Usability:** Non-technical users can operate successfully