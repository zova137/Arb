# Arb

Atlas registration and brain quantification.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

*Windows long-path note:* If `pip install PySide6` fails with `OSError` on a deeply nested QML file, manually create the missing directory tree under `site-packages\PySide6\qml\Qt\labs\assetdownloader\objects-Debug\.qt\rcc\` with an empty file and re-run.

## Run

```bash
python -m arb
```

## Tests

```bash
pytest
```

## Phase 1.1 — Brain TIFF loading and display

- The **Atlas Alignment** page is the only active navigation item.
- Click **Load TIFF** to open a file dialog for `.tif` / `.tiff` files.
- Supports 8-bit, 16-bit, grayscale, RGB, and multi-page TIFFs.
- Zoom with scroll wheel, `+` / `−` buttons, and **Fit**.
- Pan by dragging the image.
- TIFF parsing is isolated in `src/arb/services/image_loader.py`.

## Phase 1.2 — Atlas PNG folder loading and browsing

- Right side of the page has the **Atlas Browser**.
- Click **Load Atlas Folder** to select a folder of `.png` atlas images.
- PNG files are discovered and sorted in natural filename order (`Atlas_1`, `Atlas_2`, `Atlas_10`).
- Navigate via **Previous** / **Next** buttons, thumbnail strip, or arrow keys.
- Atlas-folder discovery and PNG loading are implemented in `src/arb/services/atlas_loader.py`.

## Phase 1.3 — Atlas superimposition and manual alignment

- Click **Superimpose** (enabled when both a TIFF and an atlas are loaded) to overlay the selected atlas on the TIFF.
- The atlas is initially centered on the TIFF with 50% opacity.
- Alignment controls appear below the viewer:
  - **Translate X / Y**: sliders + numeric inputs (pixels)
  - **Rotation**: slider + numeric input (degrees, around atlas center)
  - **Scale X / Y**: independent sliders + numeric inputs
  - **Lock aspect ratio**: links scale X and Y
  - **Opacity**: slider + percent input
  - **Show overlay**: checkbox to toggle visibility without losing transform
  - **Reset**: restores all parameters to defaults
  - **Undo / Redo**: full transform history (up to 50 steps)
- The overlay is rendered via a separate `QGraphicsPixmapItem` — view zoom/pan does not alter atlas transform.
- Selecting a new atlas after alignment warns and resets the transform.
- Loading a new TIFF clears the overlay.
- Transform calculation is isolated in `src/arb/services/transform_service.py` (no GUI code).
- Transform order (documented):
  1. Translate atlas center to origin
  2. Apply Scale X and Scale Y
  3. Apply rotation
  4. Translate to TIFF center
  5. Apply user Translation X and Translation Y
- Source TIFF and atlas arrays are never modified.

## Phase 1.4 — Atlas boundary extraction and preview

- When superimpose is active, the **Boundary Extraction** panel appears below alignment controls.
- **Mode** radio buttons: Alpha, Dark, Light, Auto.
  - *Alpha* — threshold on the atlas alpha channel (for RGBA PNGs).
  - *Dark* — selects pixels darker than the threshold (standard for brightfield atlas lines).
  - *Light* — selects pixels brighter than the threshold.  
  - *Auto* — picks alpha (if meaningful transparency exists), otherwise dark or light based on median intensity. The detected mode is shown as a label.
- **Controls**:
  - Threshold slider / spin (0–255)
  - Line thickness (display width of rendered boundary lines)
  - Small-object removal (px) — removes connected components below the threshold
  - Gap-closing distance (px) — morphological closing to bridge small breaks; large gaps remain open
  - Invert checkbox — flips the extracted mask
  - Show raw atlas / Show extracted boundaries — independent visibility toggles
  - Boundary opacity slider
  - Reset button — restores all boundary settings to defaults
- The extracted boundary mask is warped from atlas coordinates to TIFF coordinates using the current alignment transform (nearest-neighbor interpolation via Pillow `Image.AFFINE`).
- Boundary rendering uses a separate `QGraphicsPixmapItem` with `Qt.FastTransformation` for crisp edges.
- Boundary extraction is isolated in `src/arb/services/boundary_service.py` (no GUI code).
- All morphological operations (connected-component labeling, disk dilation/erosion, gap closing) are implemented in pure numpy — no `scipy` dependency.
- Source TIFF and atlas arrays are never modified.
