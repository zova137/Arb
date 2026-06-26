# Widgets

All widgets are in `src/arb/widgets/` — reusable PySide6 UI components. They communicate via PySide6 signals and are wired together by pages.

## Image Display

| Widget | File | Purpose | Signals |
|---|---|---|---|
| `ImageViewer` | `image_viewer.py` | `QGraphicsView`-based viewer with zoom/pan/fit/scale bar | zoom_changed, pan_changed |
| `OverlayViewer` | `overlay_viewer.py` | Extends `ImageViewer` with multi-layer overlay support | — |
| `LinkedViewerController` | `linked_viewer_controller.py` | Synchronizes two `ImageViewer` zoom/pan | — |
| `SharedBeforeAfterPreview` | `shared_preview.py` | Side-by-side before/after with 16 diagnostic mode selector | diagnostic_mode_changed(str) |
| `ZoomablePreview` | `threshold_comparison_dialog.py` | Mini zoomable preview for method comparison dialog | — |

## Phase 1 Widgets

| Widget | File | Purpose | Key Signals |
|---|---|---|---|
| `AtlasBrowser` | `atlas_browser.py` | Grid of atlas thumbnails with selection | atlas_selected(str) |
| `AlignmentControls` | `alignment_controls.py` | Translate/rotate/scale/opacity sliders + reset/undo/redo | transform_changed |
| `SegmentDrawingPanel` | `segment_drawing_panel.py` | 16 signals for segment draw/edit/delete/export workflow | draw_segment_clicked, finish_segment_clicked, segment_selected, etc. |
| `SegmentListItemWidget` | `segment_list_item.py` | Single segment row (export checkbox + visibility + name) | visibility_changed(str, bool), export_changed(str, bool) |
| `BoundaryPreview` | `boundary_preview.py` | Boundary extraction preview with method/parameter controls | — |
| `ExportPanel` | `export_panel.py` | Export format/compression/boundary controls | export_requested(ExportSettings) |
| `ActionFooter` | `action_footer.py` | Bottom action bar (Back/Next/Apply/Cancel) | — |

## Phase 2 Widgets

| Widget | File | Purpose | Key Signals |
|---|---|---|---|
| `DatasetPanel` | `dataset_panel.py` | File list with status icons, import/select nav | selection_changed, import_requested |
| `ImageProcessingWorkspace` | `workspace.py` | Splitter: preview top, tabbed panels bottom | tab_changed(int) |
| `BackgroundCorrectionPanel` | `background_correction_panel.py` | 6 BC methods with parameter controls + preview | apply_requested, preview_requested |
| `IntensityNormalizationPanel` | `intensity_normalization_panel.py` | 7 norm methods, 7 scopes, parameter controls | apply_requested, preview_requested |
| `AxonThresholdingPanel` | `axon_thresholding_panel.py` | 9 threshold methods, compare dialog, preview | apply_requested, preview_requested, compare_requested |
| `ThresholdControlsPanel` | `threshold_controls_panel.py` | 5-step guided workflow (largest widget, ~1,200 lines) | step_preview_requested, step_accepted, apply_all_requested |
| `ThresholdComparisonDialog` | `threshold_comparison_dialog.py` | Modal: runs all 9 methods concurrently, shows grid of cards | method_selected(method) |

## Help & Education

| Widget | File | Purpose |
|---|---|---|
| `AxonThresholdHelp` | `axon_threshold_help.py` | Help dialog with threshold diagrams |
| `AxonThresholdDiagrams` | `axon_threshold_diagrams.py` | Painted diagrams for threshold methods |
| `BCHelpDialog` | `bc_help_dialog.py` | Help dialog for background correction |
| `BCHelpDiagrams` | `bc_help_diagrams.py` | Painted diagrams for BC methods |
| `NormHelpDialog` | `norm_help_dialog.py` | Help dialog for normalization |
| `NormHelpDiagrams` | `norm_help_diagrams.py` | Painted diagrams for normalization |

## Layout Utilities

| Widget | File | Purpose |
|---|---|---|
| `ParameterGrid` | `parameter_grid.py` | `ParameterCard`, `ParameterSection` (collapsible), `ResponsiveParameterGrid` (auto-wrap), `CompactCheckboxRow` |
| `ScrollablePanel` | `scrollable_panel.py` | Styled `QScrollArea` wrapper |
| `StepNavigator` | `pipeline_overview.py` | Horizontal step indicators (5-step pipeline) with color-coded status |
| `ParameterGrid` (continued) | `parameter_grid.py` | Reusable compact parameter layout components |

## Key Pattern: Widgets Use Signals, Not Service Calls

All widgets expose PySide6 signals and accept data through setter methods. They never import services directly. Example:

```python
class AlignmentControls(QWidget):
    transform_changed = Signal(AlignmentTransform)

    def _on_slider_moved(self):
        self.transform_changed.emit(self.current_transform())
```

Pages connect these signals to service method calls.
