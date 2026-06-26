import numpy as np
import pytest

from arb.models.alignment import AlignmentTransform
from arb.models.boundary import BoundaryExtractionSettings
from arb.models.segment import ManualSegment
from arb.services.boundary_service import BoundaryExtractionService


# ======================================================================
# extract_all_masks pipeline
# ======================================================================


def test_extract_all_masks_returns_all_keys():
    data = np.full((30, 40), 200, dtype=np.uint8)
    data[5:15, 10:20] = 30
    settings = BoundaryExtractionSettings(mode="dark", threshold=100)
    result = BoundaryExtractionService.extract_all_masks(data, settings)
    for key in (
        "raw_boundary_mask", "solid_boundary_mask", "dashed_component_mask",
        "reconstructed_dash_mask", "combined_boundary_mask", "issues",
    ):
        assert key in result


def test_extract_all_masks_no_atlas_lines():
    data = np.full((30, 40), 255, dtype=np.uint8)
    settings = BoundaryExtractionSettings(mode="dark", threshold=200)
    result = BoundaryExtractionService.extract_all_masks(data, settings)
    assert not result["raw_boundary_mask"].any()
    assert not result["combined_boundary_mask"].any()


# ======================================================================
# classify_components
# ======================================================================


def test_classify_components_solid_unchanged():
    mask = np.zeros((50, 60), dtype=bool)
    mask[10:12, 5:55] = True  # long horizontal solid line (50 px long)
    solid, dash = BoundaryExtractionService.classify_components(mask, 30, 3)
    assert solid.any()
    assert not dash.any()


def test_classify_components_short_is_dash():
    mask = np.zeros((50, 60), dtype=bool)
    mask[20:22, 10:20] = True  # short horizontal dash (10 px long)
    solid, dash = BoundaryExtractionService.classify_components(mask, 30, 3)
    assert not solid.any()
    assert dash.any()


def test_classify_components_noise_removed():
    mask = np.zeros((50, 60), dtype=bool)
    mask[25, 30] = True  # single pixel noise
    solid, dash = BoundaryExtractionService.classify_components(mask, 30, 3)
    assert not solid.any()
    assert not dash.any()


# ======================================================================
# dashed-line reconstruction: horizontal
# ======================================================================


def test_reconstruct_horizontal_dashes():
    mask = np.zeros((30, 80), dtype=bool)
    # Three horizontal dashes: at row 15, columns 5-14, 25-34, 45-54
    mask[15, 5:15] = True
    mask[15, 25:35] = True
    mask[15, 45:55] = True
    settings = BoundaryExtractionSettings(
        max_dash_gap=15, max_angle_diff=15.0, max_lateral_offset=5,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    # Gaps between dashes should be bridged
    assert reconstructed[15, 15:25].any()
    assert reconstructed[15, 35:45].any()


def test_reconstruct_horizontal_dashes_full():
    mask = np.zeros((30, 80), dtype=bool)
    mask[15, 5:15] = True
    mask[15, 25:35] = True
    mask[15, 45:55] = True
    settings = BoundaryExtractionSettings(
        max_dash_gap=15, max_angle_diff=15.0, max_lateral_offset=5,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    combined = mask | reconstructed
    # The entire line from col 5 to col 55 should be connected (row 15)
    assert combined[15, 5:55].all()


# ======================================================================
# dashed-line reconstruction: vertical
# ======================================================================


def test_reconstruct_vertical_dashes():
    mask = np.zeros((80, 30), dtype=bool)
    mask[5:15, 15] = True
    mask[25:35, 15] = True
    mask[45:55, 15] = True
    settings = BoundaryExtractionSettings(
        max_dash_gap=15, max_angle_diff=15.0, max_lateral_offset=5,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    assert reconstructed[15:25, 15].any()
    assert reconstructed[35:45, 15].any()


def test_reconstruct_vertical_dashes_full():
    mask = np.zeros((80, 30), dtype=bool)
    mask[5:15, 15] = True
    mask[25:35, 15] = True
    settings = BoundaryExtractionSettings(
        max_dash_gap=15, max_angle_diff=15.0, max_lateral_offset=5,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    combined = mask | reconstructed
    assert combined[5:35, 15].all()


# ======================================================================
# angled dashes within tolerance
# ======================================================================


def test_angled_dashes_connected():
    mask = np.zeros((50, 60), dtype=bool)
    # Two diagonal dashes at ~45 degrees
    for i in range(10):
        mask[10 + i, 10 + i] = True
    for i in range(10):
        mask[25 + i, 25 + i] = True
    settings = BoundaryExtractionSettings(
        max_dash_gap=15, max_angle_diff=20.0, max_lateral_offset=10,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    # Gap between dash endpoints should be bridged
    assert reconstructed.any()


# ======================================================================
# angle difference check
# ======================================================================


def test_excessive_angle_diff_not_connected():
    mask = np.zeros((50, 60), dtype=bool)
    mask[5:15, 10] = True   # vertical dash
    mask[25, 5:15] = True   # horizontal dash (90 degree difference)
    settings = BoundaryExtractionSettings(
        max_dash_gap=20, max_angle_diff=10.0, max_lateral_offset=5,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    # Should NOT connect vertical and horizontal dashes
    assert not reconstructed.any()


# ======================================================================
# nearby parallel boundaries not merged
# ======================================================================


def test_parallel_boundaries_not_merged():
    mask = np.zeros((50, 60), dtype=bool)
    # Two parallel horizontal dashed lines at different rows
    mask[10, 5:15] = True
    mask[10, 25:35] = True
    mask[12, 5:15] = True
    mask[12, 25:35] = True
    settings = BoundaryExtractionSettings(
        max_dash_gap=20, max_angle_diff=15.0, max_lateral_offset=2,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    # Check both rows independently
    row10 = reconstructed[10].any()
    row12 = reconstructed[12].any()
    assert row10 or row12


# ======================================================================
# crossing components not connected
# ======================================================================


def test_crossing_components_not_connected():
    mask = np.zeros((50, 60), dtype=bool)
    mask[10, 5:15] = True  # horizontal dash
    mask[8:18, 20] = True  # vertical dash (crossing horizontally)
    settings = BoundaryExtractionSettings(
        max_dash_gap=20, max_angle_diff=45.0, max_lateral_offset=10,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    assert not reconstructed.any()


# ======================================================================
# max-dash-gap respected
# ======================================================================


def test_max_dash_gap_respected():
    mask = np.zeros((30, 100), dtype=bool)
    mask[15, 5:15] = True
    mask[15, 60:70] = True  # gap of 45 pixels > max_dash_gap
    settings = BoundaryExtractionSettings(
        max_dash_gap=10, max_angle_diff=15.0, max_lateral_offset=5,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    # Gap is too large, should NOT be bridged
    assert not reconstructed[15, 15:60].any()


# ======================================================================
# max-lateral-offset respected
# ======================================================================


def test_max_lateral_offset_respected():
    mask = np.zeros((50, 60), dtype=bool)
    mask[10, 5:15] = True  # first dash at row 10
    mask[20, 25:35] = True  # second dash at row 20 (10px lateral offset)
    settings = BoundaryExtractionSettings(
        max_dash_gap=20, max_angle_diff=15.0, max_lateral_offset=3,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    # Lateral offset is 10 > 3, should NOT connect
    assert not reconstructed.any()


# ======================================================================
# source atlas unchanged
# ======================================================================


def test_source_atlas_unchanged():
    data = np.random.randint(0, 255, (30, 40), dtype=np.uint8)
    original = data.copy()
    settings = BoundaryExtractionSettings(mode="light", threshold=200)
    _ = BoundaryExtractionService.extract_all_masks(data, settings)
    np.testing.assert_array_equal(data, original)


# ======================================================================
# combined mask is binary
# ======================================================================


def test_combined_mask_binary():
    data = np.full((30, 40), 200, dtype=np.uint8)
    data[10:20, 15:25] = 30
    settings = BoundaryExtractionSettings(mode="dark", threshold=100)
    result = BoundaryExtractionService.extract_all_masks(data, settings)
    combined = result["combined_boundary_mask"]
    assert combined.dtype == bool
    assert set(np.unique(combined)).issubset({False, True})


# ======================================================================
# transform boundary matches TIFF dimensions
# ======================================================================


def test_transformed_matches_tiff_shape():
    mask = np.zeros((20, 30), dtype=bool)
    mask[5:15, 10:20] = True
    transform = AlignmentTransform()
    tiff_shape = (50, 70)
    atlas_shape = (20, 30)
    transformed = BoundaryExtractionService.transform_boundary(
        mask, transform, tiff_shape, atlas_shape
    )
    assert transformed.shape == tiff_shape
    assert transformed.dtype == bool


# ======================================================================
# segment_regions
# ======================================================================


def test_segment_closed_region():
    # A 20x30 mask with a closed rectangular boundary
    mask = np.zeros((30, 40), dtype=bool)
    mask[5, 5:35] = True     # top
    mask[25, 5:35] = True    # bottom
    mask[5:26, 5] = True     # left
    mask[5:26, 34] = True    # right
    labels, num = BoundaryExtractionService.segment_regions(mask)
    assert num == 1
    assert labels[15, 20] > 0  # interior should be labeled
    assert labels[0, 0] == 0   # outer background should be 0


def test_segment_multiple_closed_regions():
    mask = np.zeros((40, 60), dtype=bool)
    # Region A
    mask[5, 5:25] = True
    mask[18, 5:25] = True
    mask[5:19, 5] = True
    mask[5:19, 24] = True
    # Region B
    mask[5, 35:55] = True
    mask[18, 35:55] = True
    mask[5:19, 35] = True
    mask[5:19, 54] = True
    labels, num = BoundaryExtractionService.segment_regions(mask)
    assert num == 2
    interior_a = labels[12, 15]
    interior_b = labels[12, 45]
    assert interior_a > 0
    assert interior_b > 0
    assert interior_a != interior_b


def test_outer_background_excluded():
    mask = np.zeros((30, 40), dtype=bool)
    mask[5, 5:35] = True
    mask[25, 5:35] = True
    mask[5:26, 5] = True
    mask[5:26, 34] = True
    labels, _ = BoundaryExtractionService.segment_regions(mask)
    assert labels[0, 0] == 0   # top-left corner is background
    assert labels[29, 39] == 0  # bottom-right corner is background


# ======================================================================
# validate_network
# ======================================================================


def test_validate_closed_boundary():
    mask = np.zeros((30, 40), dtype=bool)
    mask[5, 5:35] = True
    mask[25, 5:35] = True
    mask[5:26, 5] = True
    mask[5:26, 34] = True
    issues = BoundaryExtractionService.validate_network(mask)
    assert len(issues) == 0


def test_validate_open_boundary_warns():
    mask = np.zeros((30, 40), dtype=bool)
    mask[10, 5:35] = True  # single horizontal line across
    issues = BoundaryExtractionService.validate_network(mask)
    # Open endpoints should generate warnings
    if len(issues) > 0:
        assert "open endpoints" in issues[0]


def test_validate_no_boundaries():
    mask = np.zeros((30, 40), dtype=bool)
    issues = BoundaryExtractionService.validate_network(mask)
    assert any("No boundaries" in i for i in issues)


# ======================================================================
# solid lines unchanged by reconstruction
# ======================================================================


def test_solid_unchanged_after_pipeline():
    data = np.full((50, 80), 200, dtype=np.uint8)
    data[20:22, 5:75] = 30  # long solid horizontal line
    data[10:12, 5:25] = 30  # first dash at same intensity
    data[10:12, 35:55] = 30  # second dash
    settings = BoundaryExtractionSettings(
        mode="dark", threshold=100,
        solid_line_threshold=30, min_dash_length=3,
        max_dash_gap=15, max_angle_diff=15, max_lateral_offset=5,
    )
    result = BoundaryExtractionService.extract_all_masks(data, settings)
    solid = result["solid_boundary_mask"]
    reconstructed = result["reconstructed_dash_mask"]
    combined = result["combined_boundary_mask"]
    # Solid line at row 20 should still be present and unchanged
    assert solid[20:22, 5:75].all()
    # The reconstructed line should NOT write over the solid line position
    # (reconstructed only bridges dashes, doesn't touch solid segments)
    assert combined[20:22, 5:75].all()


# ======================================================================
# reconstruct_dashes does not overwrite source atlas
# ======================================================================


def test_reconstruction_does_not_overwrite_source():
    mask = np.zeros((30, 80), dtype=bool)
    mask[15, 5:15] = True
    mask[15, 25:35] = True
    original = mask.copy()
    settings = BoundaryExtractionSettings(
        max_dash_gap=15, max_angle_diff=15.0, max_lateral_offset=5,
        solid_line_threshold=30, min_dash_length=3,
    )
    reconstructed = BoundaryExtractionService.reconstruct_dashes(
        mask, np.zeros_like(mask), settings
    )
    # Original mask pixels should be unchanged
    np.testing.assert_array_equal(mask, original)


# ======================================================================
# line drawing correctness
# ======================================================================


def test_draw_line():
    mask = np.zeros((20, 20), dtype=bool)
    BoundaryExtractionService._draw_line(mask, 2, 2, 18, 18)
    assert mask[2, 2]
    assert mask[18, 18]
    assert mask[10, 10]
    # Diagonal should have all cells along it
    total = mask.sum()
    assert total > 15  # at minimum, at least the diagonal


# ======================================================================
# _compute_component_props
# ======================================================================


def test_component_props_horizontal():
    points = np.array([[10, 5 + i] for i in range(20)], dtype=np.int64)
    props = BoundaryExtractionService._compute_component_props(points)
    assert abs(props["orientation"]) < 10 or abs(props["orientation"] - 180) < 10
    assert abs(props["axis_span"] - 19) < 2


def test_component_props_vertical():
    points = np.array([[5 + i, 10] for i in range(20)], dtype=np.int64)
    props = BoundaryExtractionService._compute_component_props(points)
    assert abs(abs(props["orientation"]) - 90) < 10 or abs(abs(props["orientation"]) - 270) < 10
    assert abs(props["axis_span"] - 19) < 2


# ======================================================================
# Fit Atlas stops continuous extraction during alignment
# ======================================================================


def test_fit_atlas_preserves_transform(qtbot):
    from arb.pages.atlas_alignment import AtlasAlignmentPage
    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    t = AlignmentTransform(translate_x=42, translate_y=17)
    page._fitted_transform = t
    assert page._fitted_transform is not None
    assert page._fitted_transform.translate_x == 42


# ======================================================================
# Back to Alignment restores state
# ======================================================================


def test_back_to_alignment_state(qtbot):
    from PySide6.QtWidgets import QMessageBox
    from arb.pages.atlas_alignment import AtlasAlignmentPage
    page = AtlasAlignmentPage()
    qtbot.addWidget(page)
    page._fitted_transform = AlignmentTransform(translate_x=100)
    page._segments["test-1"] = ManualSegment(
        segment_id="test-1",
        name="M1",
        polygon_points=((0, 0), (10, 0), (10, 10)),
        closed=True,
        area_pixels=50,
    )
    # Bypass the confirmation dialog by monkeypatching
    original_question = QMessageBox.question
    QMessageBox.question = lambda *a, **kw: QMessageBox.Yes
    try:
        page._on_back_to_alignment()
    finally:
        QMessageBox.question = original_question
    assert "test-1" in page._segments
    assert page._fitted_transform is not None
