import os
import tempfile

import numpy as np
import pytest
import tifffile

from arb.models.image_data import ImageMetadata, LoadedImage
from arb.services.image_loader import ImageLoader, TiffLoadError


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_tiff():
    tmpdir = tempfile.mkdtemp()
    files = {}

    def _make(filename, data):
        path = os.path.join(tmpdir, filename)
        tifffile.imwrite(path, data)
        files[filename] = path
        return path

    yield _make

    for p in files.values():
        try:
            os.remove(p)
        except OSError:
            pass
    try:
        os.rmdir(tmpdir)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# image loader tests
# ---------------------------------------------------------------------------


def test_load_8bit_grayscale(tmp_tiff):
    data = np.random.randint(0, 255, (30, 40), dtype=np.uint8)
    path = tmp_tiff("test_8bit.tif", data)
    loader = ImageLoader()
    result = loader.load(path)
    assert isinstance(result, LoadedImage)
    assert np.array_equal(result.data, data)
    assert result.metadata.width == 40
    assert result.metadata.height == 30
    assert result.metadata.pixel_type == "uint8"
    assert result.metadata.num_pages == 1


def test_load_16bit_grayscale(tmp_tiff):
    data = np.random.randint(0, 65535, (30, 40), dtype=np.uint16)
    path = tmp_tiff("test_16bit.tif", data)
    loader = ImageLoader()
    result = loader.load(path)
    assert np.array_equal(result.data, data)
    assert result.metadata.pixel_type == "uint16"


def test_load_rgb(tmp_tiff):
    data = np.random.randint(0, 255, (30, 40, 3), dtype=np.uint8)
    path = tmp_tiff("test_rgb.tif", data)
    loader = ImageLoader()
    result = loader.load(path)
    assert np.array_equal(result.data, data)
    assert result.metadata.width == 40
    assert result.metadata.height == 30
    assert result.metadata.pixel_type == "uint8 RGB"
    assert result.metadata.num_pages == 1


def test_load_multipage(tmp_tiff):
    data_3d = np.random.randint(0, 255, (3, 20, 30), dtype=np.uint8)
    path = tmp_tiff("multi.tif", data_3d)
    # Re-write with explicit multi-page setting
    tifffile.imwrite(path, data_3d, photometric="minisblack")
    loader = ImageLoader()
    result = loader.load(path)
    assert result.metadata.num_pages == 3
    assert result.metadata.width == 30
    assert result.metadata.height == 20
    assert result.metadata.pixel_type == "uint8"
    assert np.array_equal(result.data, data_3d)


def test_preserves_original_dtype_and_dims(tmp_tiff):
    data = np.random.randint(0, 65535, (50, 60), dtype=np.uint16)
    path = tmp_tiff("dtype_test.tif", data)
    loader = ImageLoader()
    result = loader.load(path)
    assert result.data.dtype == np.uint16
    assert result.data.shape == (50, 60)


def test_rejects_invalid_tiff():
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, "bad.txt")
    with open(path, "w") as f:
        f.write("not a tiff file")
    loader = ImageLoader()
    with pytest.raises(TiffLoadError):
        loader.load(path)
    os.remove(path)
    os.rmdir(tmpdir)


def test_display_conversion_does_not_modify_original(tmp_tiff):
    data = np.random.randint(0, 65535, (20, 30), dtype=np.uint16)
    path = tmp_tiff("orig_test.tif", data)
    loader = ImageLoader()
    result = loader.load(path)
    original_copy = result.data.copy()
    display = loader.normalize_for_display(result.data)
    assert display.dtype == np.uint8
    assert np.array_equal(result.data, original_copy)


def test_changing_page_updates_display(tmp_tiff):
    data_3d = np.array(
        [[[50] * 10] * 10, [[200] * 10] * 10], dtype=np.uint8
    )
    path = tmp_tiff("pages.tif", data_3d)
    tifffile.imwrite(path, data_3d, photometric="minisblack")
    loader = ImageLoader()
    result = loader.load(path)
    assert result.metadata.num_pages == 2

    page0 = loader.get_page(result, 0)
    page1 = loader.get_page(result, 1)

    assert page0.shape == (10, 10)
    assert page1.shape == (10, 10)
    assert np.all(page0 == 50)
    assert np.all(page1 == 200)
    assert page0[0, 0] != page1[0, 0]
