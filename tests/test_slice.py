import sys, os, tempfile
from pathlib import Path
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from slice import compute_tiles, slice_image

TILE_W, TILE_H = 490, 430
STEP_X, STEP_Y = 392, 344


def test_compute_tiles_count():
    # 2890x2930: cols=ceil((2890-490)/392)+1=8, rows=ceil((2930-430)/344)+1=9 → 72
    tiles = compute_tiles(2890, 2930, TILE_W, TILE_H, STEP_X, STEP_Y)
    assert len(tiles) == 72


def test_compute_tiles_first_tile_origin():
    tiles = compute_tiles(2890, 2930, TILE_W, TILE_H, STEP_X, STEP_Y)
    x, y, w, h = tiles[0]
    assert (x, y) == (0, 0)
    assert (w, h) == (TILE_W, TILE_H)


def test_compute_tiles_all_within_bounds():
    tiles = compute_tiles(2890, 2930, TILE_W, TILE_H, STEP_X, STEP_Y)
    for x, y, w, h in tiles:
        assert x + w <= 2890
        assert y + h <= 2930


def test_compute_tiles_covers_full_image():
    tiles = compute_tiles(2890, 2930, TILE_W, TILE_H, STEP_X, STEP_Y)
    # Last tile must reach the right and bottom edges
    last_x, last_y, w, h = tiles[-1]
    assert last_x + w == 2890
    assert last_y + h == 2930


def test_compute_tiles_small_image():
    # Image smaller than one tile: should return exactly 1 tile
    tiles = compute_tiles(400, 300, TILE_W, TILE_H, STEP_X, STEP_Y)
    assert len(tiles) == 1


def test_slice_image_output_count():
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new("RGB", (2890, 2930), color=(128, 128, 128))
        src = os.path.join(tmpdir, "test.jpg")
        img.save(src)
        out = os.path.join(tmpdir, "out")
        os.makedirs(out)
        slice_image(src, out, TILE_W, TILE_H, STEP_X, STEP_Y)
        files = list(Path(out).glob("*.jpg"))
        assert len(files) == 72


def test_slice_image_filename_pattern():
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new("RGB", (490, 430), color=(0, 0, 0))
        src = os.path.join(tmpdir, "myimage.jpg")
        img.save(src)
        out = os.path.join(tmpdir, "out")
        os.makedirs(out)
        slice_image(src, out, TILE_W, TILE_H, STEP_X, STEP_Y)
        files = sorted(Path(out).glob("*.jpg"))
        assert files[0].name == "myimage_grid_0.jpg"


def test_slice_image_tile_dimensions():
    with tempfile.TemporaryDirectory() as tmpdir:
        img = Image.new("RGB", (1000, 900), color=(0, 0, 0))
        src = os.path.join(tmpdir, "test.jpg")
        img.save(src)
        out = os.path.join(tmpdir, "out")
        os.makedirs(out)
        slice_image(src, out, TILE_W, TILE_H, STEP_X, STEP_Y)
        tile = Image.open(os.path.join(out, "test_grid_0.jpg"))
        assert tile.size == (TILE_W, TILE_H)
