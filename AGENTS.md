# AGENTS.md — Arb App

PySide6 scientific desktop app for atlas registration and brain quantification.

## Docs

Comprehensive reference in `docs/` — start here for depth:

| File | Covers |
|---|---|
| `docs/index.md` | Assessment summary, doc map |
| `docs/architecture.md` | Layer diagram, data flow, design decisions, entry point |
| `docs/pages.md` | AtlasAlignmentPage, ImageProcessingPage wiring |
| `docs/services.md` | All 31 services, signatures, responsibilities |
| `docs/models.md` | 13 model files, key patterns, transform order |
| `docs/widgets.md` | 29 widgets by feature area |
| `docs/workflow.md` | Phase 1 & Phase 2 end-to-end flows |
| `docs/tests.md` | Test structure, fixtures, run commands |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

**PySide6 Windows long-path workaround:** If `pip install PySide6` fails with `OSError` on a deeply nested QML path, manually create the missing directory tree under `site-packages\PySide6\qml\Qt\labs\assetdownloader\objects-Debug\.qt\rcc\` with an empty file and retry.

## Run / Test

```powershell
python -m arb          # entrypoint (src/arb/__main__.py)
pytest                 # tests (pytest-qt via tests/conftest.py)
```

## Architecture

- **Source layout:** `src/arb/` (setuptools `find = ["src"]`), requires **Python >= 3.10**
- **Entrypoint:** `src/arb/__main__.py` → `main_window.py`
- **Pages (views):** `src/arb/pages/` — only `AtlasAlignmentPage` and `ImageProcessingPage` are enabled; `Quantification` and `Statistics` are disabled placeholders
- **Services (pure logic, no GUI):** `src/arb/services/` — 31 files covering image loading, atlas loading, transforms, boundary extraction, segmentation, export, etc. Never import PySide6.
- **Models (data classes):** `src/arb/models/` — 13 files (alignment, boundary, segment, session, workflow stages, etc.)
- **Widgets (reusable UI):** `src/arb/widgets/` — 29 files (image viewer, atlas browser, alignment controls, segment drawing, etc.)
- **Image Processing** uses a **left sidebar dataset panel** (swapped into `QStackedWidget` instead of nav list); `Escape` / `Ctrl+Shift+M` returns to Atlas Alignment
- **No lockfiles** — no constraint pinning

## Dependencies

`PySide6`, `tifffile`, `numpy`, `Pillow`, `scipy`, `scikit-image`

Morphological operations are in **pure numpy** (no scipy dependency for connected-components, dilation/erosion, gap closing).

## Conventions

- **Service isolation:** Transforms, boundary extraction, image loading, atlas loading, segmentation — all implemented as services with zero GUI imports
- **Transform order:** Translate atlas centroid → Scale X/Y → Rotate → Translate to TIFF center → User translation X/Y
- **Source arrays are never modified** — display-normalized copies only
- **TIFF parsing:** `src/arb/services/image_loader.py` — supports 8/16-bit, grayscale/RGB, multi-page
- **Atlas discovery:** `src/arb/services/atlas_loader.py` — PNG folder scanned, sorted in natural filename order

## OpenCode-specific

- **UI agents:** `.opencode/agents/ui-ux-designer.md` (review only) and `.opencode/agents/ui-ux-builder.md` (can edit) — builder must not change scientific algorithms, measurements, or output formats
- **UI commands:** `.opencode/commands/ui-review.md` (checklist) and `.opencode/commands/fix-ui.md` (cumulative fix log; run `pytest path/to/related/tests -x -q` after fixing)
- **CI:** `.github/workflows/opencode.yml` — triggers on `/oc` or `/opencode` in issue/PR comments
