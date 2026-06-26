# Architecture

## Layer Diagram

```
┌──────────────────────────────────────────────────┐
│  main_window.py (QMainWindow)                    │
│  ├── QStackedWidget (nav list ↔ dataset panel)   │
│  └── QStackedWidget (pages)                      │
├──────────────────────────────────────────────────┤
│  pages/  (top-level views)                       │
│  ├── AtlasAlignmentPage    (Phase 1)             │
│  └── ImageProcessingPage  (Phase 2)              │
├──────────────────────────────────────────────────┤
│  widgets/  (reusable UI components)              │
│  ├── image_viewer / overlay_viewer               │
│  ├── atlas_browser / alignment_controls          │
│  ├── segment_drawing_panel / export_panel        │
│  ├── dataset_panel / workspace                   │
│  ├── axon_thresholding_panel / bc_panel / ...    │
│  └── threshold_controls_panel (5-step UI)        │
├──────────────────────────────────────────────────┤
│  services/  (pure logic, no Qt imports*)          │
│  ├── image_loader / atlas_loader                 │
│  ├── transform_service / boundary_service        │
│  ├── segment_service / export_service            │
│  ├── background_correction_service               │
│  ├── intensity_normalization_service             │
│  ├── axon_thresholding_service                   │
│  ├── structure_aware_detection_service           │
│  └── file_discovery / metadata / output / ...    │
├──────────────────────────────────────────────────┤
│  models/  (dataclasses + enums)                  │
│  ├── image_data / atlas_data / alignment         │
│  ├── segment / boundary / export / session       │
│  ├── processing / stages / workflow              │
│  └── processed_segment                           │
└──────────────────────────────────────────────────┘
```

*Exception: `PreviewService` imports `PySide6.QtGui` for `numpy`→`QImage` conversion.

## Data Flow

1. **User interacts** with a page (e.g., clicks "Load TIFF")
2. **Page controller** calls the relevant service method
3. **Service** processes data using models for I/O
4. **Result models** flow back to the page
5. **Page** updates widgets with the results

Services never know about widgets; widgets never call services directly — pages are the wiring layer.

## Key Design Decisions

### Service isolation
All 31 services live in `src/arb/services/` with zero PySide6 imports (except `PreviewService`). This makes them independently testable and reuseable.

### Dataclass-heavy models
Models use Python `dataclasses` with `field(default_factory=...)` for mutable defaults. Frozen dataclasses (`AlignmentTransform`, `ImageMetadata`) enforce immutability for value objects.

### Signal-based widget communication
Widgets expose PySide6 signals; pages connect them to service calls and to other widgets. No widget-to-widget direct coupling.

### Two-phase workflow
Phase 1 and Phase 2 are architecturally independent — they share models and widgets but have no code coupling at the page level.

### Pure numpy morphology (Phase 1)
Boundary extraction in Phase 1 uses pure numpy for connected-component labeling, dilation/erosion, and gap closing — no `scipy` dependency. Phase 2 services use `scipy.ndimage` and `scikit-image` freely.

## Entry Point

```
python -m arb
  → src/arb/__main__.py::main()
    → MainWindow (main_window.py)
      → AtlasAlignmentPage (index 0)
      → ImageProcessingPage (index 1, Escape/Ctrl+Shift+M to return)
      → Quantification (placeholder, index 2)
      → Statistics (placeholder, index 3)
```

## Navigation

Atlas Alignment uses the left panel as a nav list. Image Processing **replaces** the nav list with a `DatasetPanel` in the same `QStackedWidget` slot. `Escape` or `Ctrl+Shift+M` returns to Atlas Alignment.
