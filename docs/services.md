# Services

All services are in `src/arb/services/`. They contain **pure business logic** with no PySide6 imports (exception: `PreviewService`). Services are instantiated or used via static methods.

## Image & Atlas I/O

| Service | File | Purpose | Key Methods |
|---|---|---|---|
| `ImageLoader` | `image_loader.py` | Load TIFF files with metadata extraction | `load(path)` → `LoadedImage` |
| `AtlasFolderService` | `atlas_loader.py` | Discover/load atlas PNGs from folder | `discover_atlases(folder)`, `load_atlas(path)` |
| `FileDiscoveryService` | `file_discovery_service.py` | Discover image files for batch processing | `discover_files(folder, recursive)` |
| `TiffWritingService` | `tiff_writing_service.py` | Write numpy arrays to TIFF with OME metadata | `write(array, path, metadata)`, `write_multipage(...)` |
| `PngWritingService` | `png_writing_service.py` | Write numpy arrays to PNG | `write(array, path)`, `write_overlay(overlay, path)` |
| `AtomicWriteService` | `atomic_write_service.py` | Atomic file writes (temp → rename) | `write(path, data, mode)` |

## Alignment & Transform

| Service | File | Purpose | Key Methods |
|---|---|---|---|
| `TransformService` | `transform_service.py` | Build affine transform matrices for atlas overlay | `build_transform_matrix(transform, img_shape, atlas_shape)`, `apply_transform(points, matrix)` |
| `BoundaryService` | `boundary_service.py` | Extract brain boundaries from atlas contours | `extract_boundary(atlas_array, settings)`, `apply_boundary_to_image(...)` |

## Segmentation

| Service | File | Purpose | Key Methods |
|---|---|---|---|
| `SegmentService` | `segment_service.py` | Create/edit/manage polygon segments | `create_segment(name, points)`, `edit_segment(...)`, `create_mask_from_segment(points, shape)` |

## Export

| Service | File | Purpose | Key Methods |
|---|---|---|---|
| `ExportService` | `export_service.py` | Export alignment + segment results | `export_all(image, atlas, transform, segments, boundary, settings)` |
| `OutputPathService` | `output_path_service.py` | Manage output directory hierarchy | `get_output_folder(base, subfolder)` |
| `OutputVerificationService` | `output_verification_service.py` | Verify output file integrity | `verify(path)`, `verify_all(files)` |
| `FilenameService` | `filename_service.py` | Build standardized output filenames | `build_basename(metadata, suffix)`, `build_filename(metadata, stage, ext)` |

## Validation & Metadata

| Service | File | Purpose | Key Methods |
|---|---|---|---|
| `DatasetValidationService` | `dataset_validation_service.py` | Validate files for processing readiness | `validate_file(path)`, `validate_all(files)` |
| `DuplicateDetectionService` | `duplicate_detection_service.py` | Detect duplicate files (SHA-256) | `find_duplicates(files)`, `hash_file(path)` |
| `MetadataLoadingService` | `metadata_loading_service.py` | Load metadata from saved JSON state | `load(path)`, `load_all(folder)` |
| `MetadataSerializationService` | `metadata_serialization_service.py` | Serialize metadata to JSON | `serialize(metadata)`, `save(metadata, path)` |
| `CropMaskPairingService` | `crop_mask_pairing_service.py` | Pair crop regions with segment masks | `pair(crops, masks)`, `validate(pairs)` |

## Phase 2 Processing Pipeline

### Background Correction

| Service | File | Purpose | Methods |
|---|---|---|---|
| `BackgroundCorrectionService` | `background_correction_service.py` | 6 background correction methods | `correct(image, config)` — dispatches to rolling_ball, morphological, gaussian, median, top_hat, dark_corner |
| `BackgroundEstimationService` | `background_estimation_service.py` | Estimate background/noise stats | `estimate_background(image, mask)`, `estimate_noise_std(image, mask)` |

### Intensity Normalization

| Service | File | Purpose | Methods |
|---|---|---|---|
| `IntensityNormalizationService` | `intensity_normalization_service.py` | 7 normalization methods, 7 scopes | `normalize(image, config, reference)` — min_max, percentile, z_score, mad, robust, gamma, etc. |

### Thresholding & Axon Detection

| Service | File | Purpose | Methods |
|---|---|---|---|
| `AxonThresholdingService` | `axon_thresholding_service.py` | 9 threshold methods for axon detection | `process_single(id, image, mask, config)` — manual, otsu, triangle, yen, li, local_adaptive, background_median, hysteresis, axon_puncta_hybrid |
| `StructureAwareDetectionService` | `structure_aware_detection_service.py` | Full structure-aware axon detection pipeline | `process_single(id, image, mask, config)`, `process_batch(records, config, callback)` |

**Structure-Aware Pipeline steps (inside `process_single`):**
1. Denoise (Gaussian, configurable sigma)
2. Multi-scale ridge enhancement (Meijering / Frangi / Sato)
3. Structure-tensor orientation & coherence
4. Observed-score map = ridge_response × coherence
5. Fragment mask by thresholding score + min-area cleanup
6. Cleanup (opening, min object area, fill holes, morph ops, border clearing)

### State & Save

| Service | File | Purpose | Methods |
|---|---|---|---|
| `ProcessingStateService` | `processing_state_service.py` | In-memory processing pipeline state | `get_state()`, `set_state(state)`, `reset()` |
| `ProcessingSaveService` | `processing_save_service.py` | Save intermediate results to disk | `save_bc_result(...)`, `save_norm_result(...)`, `save_threshold_result(...)`, `save_diagnostic_maps(...)` |
| `BatchConfigService` | `batch_config_service.py` | Load/save batch processing config (JSON) | Load/save `BcConfig`, `NormalizationConfig`, `ThresholdConfig` |
| `PreviewService` | `preview_service.py` | Convert numpy arrays to displayable Qt images | `normalize_for_display(arr)`, `array_to_qimage(arr)`, `array_to_pixmap(arr)` |
| `ChannelExtractionService` | `channel_extraction_service.py` | Extract specific channels from multi-channel images | `extract(image, config)` |
| `BrightnessContinuityDetectionService` | `brightness_continuity_detection_service.py` | QC — detect brightness continuity issues | `detect(image)`, `score(image)` |

## Exception: PreviewService

`PreviewService` is the **only** service that imports PySide6 (`PySide6.QtGui` for `QImage`/`QPixmap`). This is a pragmatic exception — pixel format conversion must happen somewhere, and putting it in the widget layer would make it unreachable from batch processing code.
