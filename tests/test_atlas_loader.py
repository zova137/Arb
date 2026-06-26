import os

import numpy as np
import pytest
from PIL import Image

from arb.services.atlas_loader import AtlasFolderService


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_png(path, array):
    im = Image.fromarray(array)
    im.save(path)


# ---------------------------------------------------------------------------
# discovery & sorting
# ---------------------------------------------------------------------------


def test_discover_png_files(tmp_path):
    for name in ("a.png", "b.png", "c.png"):
        _make_png(os.path.join(tmp_path, name), np.zeros((5, 5), dtype=np.uint8))
    files = AtlasFolderService.discover_files(str(tmp_path))
    assert len(files) == 3
    assert all(f.suffix == ".png" for f in files)


def test_ignores_non_png(tmp_path):
    _make_png(os.path.join(tmp_path, "valid.png"), np.zeros((5, 5), dtype=np.uint8))
    with open(os.path.join(tmp_path, "notes.txt"), "w") as f:
        f.write("not an image")
    with open(os.path.join(tmp_path, "data.csv"), "w") as f:
        f.write("a,b,c")
    files = AtlasFolderService.discover_files(str(tmp_path))
    assert len(files) == 1
    assert files[0].name == "valid.png"


def test_natural_sorting(tmp_path):
    names = ["Atlas_10.png", "Atlas_2.png", "Atlas_1.png", "Atlas_20.png"]
    for n in names:
        _make_png(os.path.join(tmp_path, n), np.zeros((5, 5), dtype=np.uint8))
    files = AtlasFolderService.discover_files(str(tmp_path))
    sorted_names = [f.name for f in files]
    assert sorted_names == [
        "Atlas_1.png",
        "Atlas_2.png",
        "Atlas_10.png",
        "Atlas_20.png",
    ]


def test_handle_empty_folder(tmp_path):
    files = AtlasFolderService.discover_files(str(tmp_path))
    assert files == []


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def test_load_valid_grayscale_png(tmp_path):
    data = np.random.randint(0, 255, (30, 40), dtype=np.uint8)
    path = os.path.join(tmp_path, "gray.png")
    _make_png(path, data)
    atlas = AtlasFolderService.load_single(path)
    assert atlas.filename == "gray.png"
    assert np.array_equal(atlas.data, data)
    assert atlas.width == 40
    assert atlas.height == 30
    assert atlas.mode == "L"


def test_load_valid_rgba_png(tmp_path):
    data = np.random.randint(0, 255, (30, 40, 4), dtype=np.uint8)
    path = os.path.join(tmp_path, "rgba.png")
    _make_png(path, data)
    atlas = AtlasFolderService.load_single(path)
    assert atlas.mode == "RGBA"
    assert atlas.width == 40
    assert atlas.height == 30
    assert np.array_equal(atlas.data, data)


def test_handle_corrupt_png(tmp_path):
    path = os.path.join(tmp_path, "corrupt.png")
    with open(path, "wb") as f:
        f.write(b"not a real png file content")
    with pytest.raises(Exception):
        AtlasFolderService.load_single(path)


# ---------------------------------------------------------------------------
# display separation
# ---------------------------------------------------------------------------


def test_display_conversion_does_not_modify_original(tmp_path):
    data = np.random.randint(0, 255, (20, 30), dtype=np.uint8)
    path = os.path.join(tmp_path, "disp.png")
    _make_png(path, data)
    atlas = AtlasFolderService.load_single(path)
    original_copy = atlas.data.copy()
    display = AtlasFolderService.normalize_for_display(atlas.data)
    assert display.dtype == np.uint8
    assert np.array_equal(atlas.data, original_copy)


# ---------------------------------------------------------------------------
# load_all
# ---------------------------------------------------------------------------


def test_load_all_returns_collection(tmp_path):
    for n in ("img_1.png", "img_2.png", "img_3.png"):
        _make_png(
            os.path.join(tmp_path, n), np.zeros((10, 10), dtype=np.uint8)
        )
    collection = AtlasFolderService.load_all(str(tmp_path))
    assert len(collection.images) == 3
    assert collection.folder_path == str(tmp_path)
    assert collection.selected_index == 0
    assert collection.images[0].filename == "img_1.png"


def test_load_all_empty_folder(tmp_path):
    collection = AtlasFolderService.load_all(str(tmp_path))
    assert len(collection.images) == 0
    assert collection.selected_index == -1
