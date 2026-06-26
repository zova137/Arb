# Pages (Views)

All pages live in `src/arb/pages/` and are the **wiring layer** — they connect widgets to services via PySide6 signals.

## AtlasAlignmentPage (`atlas_alignment.py`)

**File:** `src/arb/pages/atlas_alignment.py` (~1,400 lines)

**Purpose:** Phase 1 — single-image atlas registration, manual segmentation, boundary extraction, and export.

**Layout:** 3-panel layout (left controls, center viewer, right viewer).

**Key responsibilities:**
- Load TIFF via `ImageLoader`
- Browse atlas PNGs via `AtlasFolderService` + `AtlasBrowser`
- Superimpose atlas on TIFF with configurable transform (translate, rotate, scale, opacity)
- Boundary extraction via `BoundaryService` with 4 modes (Alpha, Dark, Light, Auto)
- Manual segment drawing (polygon-based) via `SegmentService`
- Export to TIFF/PNG via `ExportService`

**Widgets used:**
- `ImageViewer` (×2: main image + atlas reference)
- `OverlayViewer` (segment/boundary overlays)
- `AtlasBrowser`, `AlignmentControls`, `SegmentDrawingPanel`
- `BoundaryPreview`, `ExportPanel`, `ActionFooter`

**Signals wired (extensive):**
- ~50+ signal/slot connections between widgets and services

## ImageProcessingPage (`image_processing_page.py`)

**File:** `src/arb/pages/image_processing_page.py` (~1,500 lines)

**Purpose:** Phase 2 — batch processing pipeline: file discovery → background correction → normalization → axon thresholding → export.

**Layout:** Left `DatasetPanel` sidebar, right `ImageProcessingWorkspace` (preview top, tabbed panels bottom).

**Key responsibilities:**
- Discover and import image files from Phase 1 export folders
- Validate dataset readiness
- Background correction (6 methods)
- Intensity normalization (7 methods, 7 scopes)
- Axon thresholding (9 methods including hybrid axon+puncta)
- Structure-Aware Axon Detection (5-step guided workflow)
- Compare all threshold methods side-by-side
- Save/load processing state
- Export results

**Widgets used:**
- `DatasetPanel` (file list with status icons)
- `ImageProcessingWorkspace` with tabs:
  - Metadata tab
  - `BackgroundCorrectionPanel`
  - `IntensityNormalizationPanel`
  - `AxonThresholdingPanel` (with `ThresholdComparisonDialog`)
- `SharedBeforeAfterPreview` (16 diagnostic modes)
- `LinkedViewerController` (synchronized viewers)

**Signals wired:**
- `back_to_main_requested` (connected to `MainWindow._on_back_to_main`)
- Dataset selection → workspace update
- Processing panel → service pipeline

## Placeholder Pages

`Quantification` and `Statistics` are disabled in the nav list (`ENABLED_PAGES` in `main_window.py`). They show a centered label with the page name.
