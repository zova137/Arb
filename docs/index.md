# Arb V0 — Documentation

**Arb** is a PySide6 desktop application for atlas registration, brain quantification, and axon detection from microscopy images.

## Assessment — Current State

The codebase is mature and actively developed, organized into four clean layers:

| Layer | Files | Lines (est.) | Role |
|---|---|---|---|
| `src/arb/models/` | 13 | ~1,500 | Immutable dataclasses and enums |
| `src/arb/services/` | 31 | ~5,000 | Pure business logic (no Qt) |
| `src/arb/widgets/` | 29 | ~9,000 | Reusable PySide6 UI components |
| `src/arb/pages/` | 2 + main | ~3,000 | Top-level views wiring widgets ↔ services |
| `tests/` | 35 | ~6,500 | pytest + pytest-qt |

**Two independent workflow phases** share the same data models and UI infrastructure but operate on different data:

- **Phase 1** (`atlas_alignment.py`): Load a single TIFF, browse atlas PNGs, overlay + manually align, draw segment polygons, extract boundaries, export.
- **Phase 2** (`image_processing_page.py`): Batch processing of many image files — discover, validate, background-correct, normalize, threshold/detect axons, export.

**Strengths:** Clean service isolation, comprehensive test coverage (35 test files), well-structured widget hierarchy, thorough parameter models with enums.

**Known gaps:**
- `Quantification` and `Statistics` pages are disabled placeholders (stubs in `main_window.py`)
- `PreviewService` is the sole service that imports PySide6 (for `numpy`→`QPixmap` conversion) — a minor layering violation
- No `scipy` dependency for morphological ops in the Phase 1 boundary service (pure numpy), but Phase 2 services do use `scipy.ndimage` and `scikit-image`

## Doc Map

| Document | Contents |
|---|---|
| [Architecture](architecture.md) | Layers, data flow, patterns, key design decisions |
| [Pages](pages.md) | AtlasAlignmentPage, ImageProcessingPage, navigation |
| [Services](services.md) | All 31 services with signatures and responsibilities |
| [Models](models.md) | All 13 data model files |
| [Widgets](widgets.md) | All 29 widget components |
| [Workflow](workflow.md) | Phase 1 and Phase 2 end-to-end workflows |
| [Testing](tests.md) | Test structure, patterns, fixtures |
