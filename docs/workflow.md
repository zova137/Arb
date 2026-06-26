# Workflows

## Phase 1: Atlas Alignment & Segmentation

```
Load TIFF → Browse Atlas → Superimpose → Align → Draw Segments → Extract Boundary → Export
```

Each step lives in `AtlasAlignmentPage`:

1. **Load TIFF** — File dialog → `ImageLoader.load(path)` → display in `ImageViewer`
2. **Browse Atlas** — Folder picker → `AtlasFolderService.discover_atlases(folder)` → `AtlasBrowser` thumbnail grid
3. **Superimpose** — Overlays atlas on TIFF at 50% opacity via separate `QGraphicsPixmapItem`
4. **Align** — `AlignmentControls` → `TransformService.build_transform_matrix()` → real-time overlay update
   - Transform order: centroid → scale → rotate → image center → user offset
   - Undo/redo: 50-step transform history
5. **Draw Segments** — `SegmentDrawingPanel` → polygon points → `SegmentService`
6. **Extract Boundary** — `BoundaryService.extract_boundary()` with 4 modes (Alpha/Dark/Light/Auto)
7. **Export** — `ExportPanel` → `ExportService.export_all()` → TIFF/PNG with OME metadata

**Navigation:** `Escape` or `Ctrl+Shift+M` returns to Atlas Alignment from anywhere.

## Phase 2: Image Processing Pipeline

```
Import Dataset → Validate → Background Correct → Normalize → Threshold / Detect Axons → Export
```

Each step lives in `ImageProcessingPage`:

1. **Import Dataset** — `FileDiscoveryService` scans Phase 1 export folders → `DatasetPanel` shows file list
2. **Validate** — `DatasetValidationService` checks readability, dimensions, bit depth
3. **Background Correct** — 6 methods (Rolling Ball, Morphological, Gaussian, Median, Top-Hat, Dark Corner)
4. **Normalize** — 7 methods × 7 scopes (per-segment, per-rat, per-group, global, etc.)
5. **Threshold / Detect** — Two paths:

   ### Path A: Classic Thresholding (9 methods)
   - `AxonThresholdingPanel` → `AxonThresholdingService`
   - Methods: Manual, Otsu, Triangle, Yen, Li, Local Adaptive, Background Median, Hysteresis, Axon+Puncta Hybrid
   - "Compare Methods" button runs all 9 in parallel in `ThresholdComparisonDialog`

   ### Path B: Structure-Aware Detection (5-step guided workflow)
   - `ThresholdControlsPanel` → `StructureAwareDetectionService`
   - Steps:
     1. **Enhance** — Denoise + multi-scale ridge filter (Meijering/Frangi/Sato)
     2. **Detect Fragments** — Structure tensor → observed-score → threshold → min-area
     3. **Connect** — Skeleton analysis → endpoint matching → beam-search bridging
     4. **Detect Dots** — Puncta detection (bright spots above noise)
     5. **Final** — Combine axons + bridges + puncta → cleanup → overlay

6. **Export** — Save intermediate results per stage + final output

**Dataset panel** replaces the nav list in the left sidebar. Selecting a file in the dataset updates the workspace tabs with that file's processing panels.

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Escape` / `Ctrl+Shift+M` | Return to Atlas Alignment |
| Arrow keys (in atlas browser) | Navigate atlas images |
| Scroll wheel (in image viewer) | Zoom in/out |
| Click+ drag (in image viewer) | Pan |
| `+` / `−` (image viewer toolbar) | Zoom in/out |
