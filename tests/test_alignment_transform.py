import numpy as np
import pytest

from arb.models.alignment import AlignmentTransform
from arb.services.transform_service import TransformService


# ---------------------------------------------------------------------------
# model defaults
# ---------------------------------------------------------------------------


def test_default_transform_values():
    t = AlignmentTransform()
    assert t.translate_x == 0.0
    assert t.translate_y == 0.0
    assert t.rotation_deg == 0.0
    assert t.scale_x == 1.0
    assert t.scale_y == 1.0
    assert t.opacity == 0.5


def test_transform_is_immutable():
    t = AlignmentTransform()
    with pytest.raises(AttributeError):
        t.translate_x = 10  # noqa


# ---------------------------------------------------------------------------
# center alignment
# ---------------------------------------------------------------------------


def test_center_alignment():
    t = AlignmentTransform()
    tiff_shape = (40, 60)  # H, W
    atlas_shape = (20, 30)  # H, W
    mat = TransformService.compute_affine_matrix(t, tiff_shape, atlas_shape)
    # Atlas center (15, 10) should map to TIFF center (30, 20)
    atlas_center = np.array([15.0, 10.0, 1.0])
    expected = np.array([30.0, 20.0])
    result = mat @ atlas_center
    np.testing.assert_allclose(result, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# translation
# ---------------------------------------------------------------------------


def test_translation_x():
    t = AlignmentTransform(translate_x=10.0)
    tiff_shape = (40, 60)
    atlas_shape = (20, 30)
    mat = TransformService.compute_affine_matrix(t, tiff_shape, atlas_shape)
    atlas_center = np.array([15.0, 10.0, 1.0])
    result = mat @ atlas_center
    expected = np.array([40.0, 20.0])  # TIFF center (30, 20) + (10, 0)
    np.testing.assert_allclose(result, expected, atol=1e-5)


def test_translation_y():
    t = AlignmentTransform(translate_y=-5.0)
    tiff_shape = (40, 60)
    atlas_shape = (20, 30)
    mat = TransformService.compute_affine_matrix(t, tiff_shape, atlas_shape)
    atlas_center = np.array([15.0, 10.0, 1.0])
    result = mat @ atlas_center
    expected = np.array([30.0, 15.0])  # TIFF center (30, 20) + (0, -5)
    np.testing.assert_allclose(result, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# rotation
# ---------------------------------------------------------------------------


def test_rotation_around_atlas_center():
    t = AlignmentTransform(rotation_deg=90.0)
    tiff_shape = (40, 60)
    atlas_shape = (20, 30)
    mat = TransformService.compute_affine_matrix(t, tiff_shape, atlas_shape)
    # Atlas center should stay at TIFF center (it's the pivot)
    atlas_center = np.array([15.0, 10.0, 1.0])
    result = mat @ atlas_center
    expected = np.array([30.0, 20.0])
    np.testing.assert_allclose(result, expected, atol=1e-5)

    # Atlas top-left (0, 0) after 90° rotation around center (15, 10):
    # First T(-15, -10): (-15, -10)
    # Then R(90°): (10, -15)
    # Then T(30, 20): (40, 5)
    tl = np.array([0.0, 0.0, 1.0])
    result_tl = mat @ tl
    np.testing.assert_allclose(result_tl, np.array([40.0, 5.0]), atol=1e-5)


# ---------------------------------------------------------------------------
# independent scale
# ---------------------------------------------------------------------------


def test_scale_x_independent():
    t = AlignmentTransform(scale_x=2.0, scale_y=1.0)
    tiff_shape = (40, 60)
    atlas_shape = (20, 30)
    mat = TransformService.compute_affine_matrix(t, tiff_shape, atlas_shape)
    # A point 10px right of atlas center in atlas coords
    pt = np.array([25.0, 10.0, 1.0])  # center (15,10) + 10 in x
    result = mat @ pt
    # After scale X=2: point is 20px right of atlas center in scaled coords
    # Then translate to TIFF center: (30+20, 20+0) = (50, 20)
    expected = np.array([50.0, 20.0])
    np.testing.assert_allclose(result, expected, atol=1e-5)


def test_scale_y_independent():
    t = AlignmentTransform(scale_x=1.0, scale_y=0.5)
    tiff_shape = (40, 60)
    atlas_shape = (20, 30)
    mat = TransformService.compute_affine_matrix(t, tiff_shape, atlas_shape)
    pt = np.array([15.0, 20.0, 1.0])  # center (15,10) + 10 in y
    result = mat @ pt
    # After scale Y=0.5: point is 5px below atlas center
    expected = np.array([30.0, 25.0])  # (30, 20+5)
    np.testing.assert_allclose(result, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# deterministic
# ---------------------------------------------------------------------------


def test_transform_matrix_is_deterministic():
    t = AlignmentTransform(translate_x=5, translate_y=-3, rotation_deg=15,
                           scale_x=1.2, scale_y=0.8, opacity=0.3)
    tiff_shape = (50, 70)
    atlas_shape = (25, 35)
    m1 = TransformService.compute_affine_matrix(t, tiff_shape, atlas_shape)
    m2 = TransformService.compute_affine_matrix(t, tiff_shape, atlas_shape)
    np.testing.assert_array_equal(m1, m2)


# ---------------------------------------------------------------------------
# source arrays unchanged
# ---------------------------------------------------------------------------


def test_source_arrays_unchanged():
    atlas_data = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    tiff_data = np.random.randint(0, 255, (40, 60), dtype=np.uint8)
    atlas_copy = atlas_data.copy()
    tiff_copy = tiff_data.copy()
    _ = TransformService.compute_affine_matrix(
        AlignmentTransform(), tiff_data.shape, atlas_data.shape
    )
    np.testing.assert_array_equal(atlas_data, atlas_copy)
    np.testing.assert_array_equal(tiff_data, tiff_copy)
