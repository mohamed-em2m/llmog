"""Unit tests for crop composite helpers."""

import numpy as np
import pytest

from auto_annotation.crop_composite import (
    build_crop_with_original,
    build_multi_crop_grid,
)


def test_build_crop_with_original_shapes():
    full = np.zeros((400, 600, 3), dtype=np.uint8)
    crop = np.full((100, 120, 3), 128, dtype=np.uint8)
    out = build_crop_with_original(full, crop, box_xyxy=(10, 20, 130, 120), target_height=200, gap=10)
    assert out.shape[0] == 200
    assert out.shape[2] == 3
    assert out.shape[1] == 300 + 10 + 240


def test_build_multi_crop_grid_shapes():
    crops = [np.full((80, 100, 3), i * 40, dtype=np.uint8) for i in range(4)]
    grid = build_multi_crop_grid(crops, cols=2, cell_size=128, gap=4)
    assert grid.shape == (2 * 128 + 3 * 4, 2 * 128 + 3 * 4, 3)


def test_build_multi_crop_grid_empty_raises():
    with pytest.raises(ValueError):
        build_multi_crop_grid([])
