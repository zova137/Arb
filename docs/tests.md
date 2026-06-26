# Testing

**Framework:** pytest + pytest-qt (registered via `tests/conftest.py`)

**Configuration** (`pyproject.toml`):
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
```

**Run:**
```powershell
pytest                          # all tests
pytest -x -q                    # fail fast, quiet
pytest tests/test_foo.py -x -q  # single file
pytest -k "keyword"             # filter by test name
```

## Test Structure

35 test files in `tests/`, organized by component:

### Phase 1 Tests

| Test File | Component | Key Patterns |
|---|---|---|
| `test_atlas_alignment_page.py` | Full page | `qtbot`, `tmp_path` TIFF fixtures, programmatic `load_path()` |
| `test_main_window.py` | MainWindow | Navigation, page instantiation |
| `test_atlas_browser.py` | AtlasBrowser widget | Atlas loading, selection signals |
| `test_atlas_loader.py` | AtlasFolderService | Natural sort, PNG loading |
| `test_alignment_transform.py` | AlignmentTransform model | Transform matrix computation |
| `test_alignment_overlay.py` | Overlay compositing | Pixel-level overlay verification |
| `test_alignment_controls.py` | AlignmentControls widget | Slider/spinbox interaction |
| `test_boundary_extraction.py` | BoundaryService | Mode switching, threshold effects |
| `test_boundary_preview.py` | BoundaryPreview widget | Live preview updates |
| `test_segment_models.py` | ManualSegment model | Serialization, area calculation |
| `test_segment_service.py` | SegmentService | CRUD, mask generation |
| `test_segment_drawing_panel.py` | SegmentDrawingPanel | Draw/finish/cancel signals |
| `test_export_models.py` | Export models | Settings, results |
| `test_export_service.py` | ExportService | Multi-format export, boundary modes |
| `test_image_loader.py` | ImageLoader | 8/16-bit, RGB, multi-page TIFF |
| `test_phase1_session.py` | Phase1Session | Full session state round-trip |

### Phase 2 Tests

| Test File | Component | Key Patterns |
|---|---|---|
| `test_image_processing_page.py` | Full page | `qtbot`, `tmp_path` export folder fixtures, `QMessageBox.question` monkeypatch |
| `test_phase2_services.py` | 9 services | File discovery, validation, dedup, metadata, preview, crop-mask pairing |
| `test_phase2_2_services.py` | Remaining services | Background correction, normalization, threshold services |
| `test_intensity_normalization_service.py` | Normalization service | Method-specific tests, scope variants |
| `test_intensity_normalization_panel.py` | Norm panel | UI interaction, method switching |
| `test_intensity_norm_help.py` | Norm help | Dialog display |
| `test_axon_thresholding_service.py` | Threshold service | All 9 methods, edge cases |
| `test_axon_thresholding_panel.py` | Threshold panel | UI interaction, compare dialog |
| `test_axon_threshold_help.py` | Threshold help | Dialog display |
| `test_brightness_continuity_detection.py` | Continuity detection | Detection logic |
| `test_structure_aware_detection_service.py` | Structure-Aware service | Pipeline steps, fixtures for synthetic axon images |
| `test_structure_aware_panel.py` | 5-step panel | Step navigation, parameter changes |
| `test_workflow_naming_selection.py` | Workflow naming | Naming convention compliance |

### Cross-Cutting Tests

| Test File | Purpose |
|---|---|
| `test_action_button_consolidation.py` | Action button consistency audit |
| `test_contextual_help.py` | Help dialog system |
| `test_filename_service.py` | Filename generation |
| `test_linked_viewer.py` | Synchronized viewer behavior |
| `test_processing_save.py` | Save/load processing state |

## Test Fixtures

Common patterns:

```python
# Synthetic test images (Phase 1)
@pytest.fixture
def tmp_tiff(tmp_path):
    data = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    path = tmp_path / "test.tif"
    tifffile.imwrite(str(path), data)
    return path

# Synthetic test images (Phase 2)
@pytest.fixture
def export_folder(tmp_path):
    """Creates a realistic Phase 1 export folder with one segment."""
    seg_dir = tmp_path / "segmentNo1"
    seg_dir.mkdir()
    # ... creates .tif, _mask.tif, segments.json

# Synthetic axon images (Structure-Aware tests)
@pytest.fixture
def straight_axon_image():
    """64×64 image with a bright horizontal line simulating an axon."""
    img = np.random.default_rng(42).normal(0.1, 0.05, (64, 64)).astype(np.float64)
    img[30:34, 10:54] = 0.8
    return np.clip(img, 0, 1)
```

## Testing Patterns

1. **Qt tests use `qtbot`** fixture from `pytest-qt` (registered in `conftest.py`)
2. **Phase 1 page tests** use `page.load_path(path)` for programmatic TIFF loading (avoids file dialog)
3. **Phase 2 page tests** monkeypatch `QMessageBox.question` to suppress confirmations
4. **Service tests** use synthetic numpy arrays, never real image files
5. **Export tests** write to `tmp_path` and verify output files exist + are readable
6. **`from __future__ import annotations`** used in newer test files
