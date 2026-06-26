# Fix UI — Apply review findings

Fix the issues identified by the `ui-review` command. Apply all fixes then re-run the review.

All fixes from the previous round (page header, tooltips, labels, QFormLayout, dead code, QC placement) have been applied.

## Thresholding-specific fixes (applied this round)

### 1. Remove preview tabs max-height cap (BLOCKING — 1b)

**Applied.** Removed `setMaximumHeight(300)` from preview_tabs in `axon_thresholding_panel.py`. Preview now expands via `root.addWidget(preview_container, 2)` (stretch 2 vs scroll stretch 1).

### 2. Shorten action button text (HIGH — 2a)

**Applied.** Changed from "Preview Selected Segment" → "Preview" and "Apply Thresholding to All Segments" → "Apply to Included". Updated test assertion.

### 3. Add "Apply to Selected" button (HIGH — H1)

**Applied.** Added `apply_selected_requested` signal, `btn_apply_selected` button in action bar, page handler `_on_threshold_apply_selected` that processes + saves a single record. Updated tests.

### 4. Add hybrid method to comparison dialog (HIGH — H2)

**Applied.** Added `AXON_PUNCTA_HYBRID` to `_METHOD_LABELS`, added config entry in `_build_configs()`, changed grid from 2-col to 3-col to fit 9 methods. Updated tooltip to "Compare all 9 methods".

### 5. Processing feedback on Preview (HIGH — H3)

**Applied.** Added `set_preview_busy(bool)` method. Button shows "Previewing…" and is disabled during background processing. Restored on `preview_done` / `preview_error`.

### 6. Increase preview area stretch (HIGH — H4)

**Applied.** Preview container now uses stretch factor 2 vs scroll area stretch 1 via `root.addWidget(preview_container, 2)`.

### 7. Move QC label out of scroll area (BLOCKING — B3)

**Applied.** Moved `lbl_qc` from inside `_scroll_layout` to the preview container (below tab widget). QC text is now always visible without scrolling.

### 8. Signal connection leak fix (BLOCKING — B4)

**Applied.** Added `_threshold_batch_connected` guard flag (same pattern as `_threshold_preview_connected`) so batch progress/completion/error signals are connected exactly once, not on every call.

### 9. `processEvents` in threshold batch (MEDIUM — P4)

**Applied.** Added `QGuiApplication.processEvents()` call after `set_progress` in the batch progress lambda.

### 10. QC font-size 13px (MEDIUM — A2)

**Applied.** Changed from 12px to 13px.

### 11. Add section heading (LOW — 3a)

**Applied.** "Axon Thresholding" heading already present (applied in previous round).

## Deferred findings (documented, not implemented)

### B1 — No side-by-side comparison (CRITICAL)

**Deferred.** The 12 preview tabs (5 standard + 7 hybrid) are tab-separated rather than side-by-side. User must click through tabs to compare raw vs cleaned vs overlay.

**Why deferred:** Changing from `QTabWidget` to a splitter/layout with multiple simultaneous preview panes requires:
1. A layout redesign of `axon_thresholding_panel.py` (`_build_ui`)
2. Changes to both `show_preview()` and `show_hybrid_preview()` to accept multiple display slots
3. Significant refactoring of the preview update pipeline in `image_processing_page.py`

This is best addressed as a dedicated task (restructure of preview display).

### B2 — No zoom/pan on threshold previews (CRITICAL)

**Deferred.** All 12 preview tabs use static `QLabel` with 280×280 scaled `QPixmap`. Users cannot inspect pixel-level detail of threshold boundaries.

**Why deferred:** Replacing `QLabel`-based previews with `QGraphicsView`-based `ZoomablePreview` (available in `threshold_comparison_dialog.py`) requires:
1. Each preview label converted to a `QGraphicsView` wrapper class
2. The `_set_preview_label()` method replaced with a `zoomable_preview.set_image(array)` call
3. Size management (QGraphicsView expands to fill space vs QLabel with fixed scaled pixmap)
4. Testing all 12 preview types (standard + hybrid) for correct zoom/pan behavior

This is a medium-sized refactor best done as a separate task.

## Run after fixes

```bash
python -m pytest tests/test_axon_thresholding_panel.py tests/test_axon_thresholding_service.py tests/test_image_processing_page.py tests/test_intensity_normalization_panel.py tests/test_phase2_2_services.py -x -q
```
