"""Resampling a 2D array three ways, so the difference can be measured instead of asserted.

Nearest takes the closest source pixel and leaves blocky edges. Bilinear weights the four neighbours
around the sample point, which smooths but softens. Bicubic uses a 4x4 neighbourhood with the
Catmull-Rom kernel, which keeps more edge contrast at the cost of a little ringing. PSNR against the
original is the measurement: round-trip a real image through each method and compare.
"""
from __future__ import annotations

import numpy as np


def _image(data) -> np.ndarray:
    array = np.asarray(data, dtype=float)
    if array.ndim != 2:
        raise ValueError("expected a two-dimensional grayscale image")
    if array.size == 0:
        raise ValueError("image is empty")
    return array


def _check_size(height: int, width: int) -> None:
    if height < 1 or width < 1:
        raise ValueError("target size must be positive")


def _coordinates(source: int, target: int) -> np.ndarray:
    """Source coordinate for each target pixel, aligned to pixel centres."""
    scale = source / target
    return (np.arange(target) + 0.5) * scale - 0.5


def nearest(image, height: int, width: int) -> np.ndarray:
    data = _image(image)
    _check_size(height, width)
    rows = np.clip(np.floor(_coordinates(data.shape[0], height) + 0.5).astype(int), 0, data.shape[0] - 1)
    cols = np.clip(np.floor(_coordinates(data.shape[1], width) + 0.5).astype(int), 0, data.shape[1] - 1)
    return data[np.ix_(rows, cols)]


def _weights(positions: np.ndarray, kernel, radius: int):
    base = np.floor(positions).astype(int)
    offsets = np.arange(-radius + 1, radius + 1)
    indexes = base[:, None] + offsets[None, :]
    distances = positions[:, None] - indexes
    return indexes, kernel(distances)


def _catmull_rom(t: np.ndarray) -> np.ndarray:
    a = np.abs(t)
    return np.where(a <= 1, 1.5 * a ** 3 - 2.5 * a ** 2 + 1,
                    np.where(a < 2, -0.5 * a ** 3 + 2.5 * a ** 2 - 4 * a + 2, 0.0))


def _linear(t: np.ndarray) -> np.ndarray:
    a = np.abs(t)
    return np.clip(1 - a, 0, None)


def _resample(image, height: int, width: int, kernel, radius: int) -> np.ndarray:
    data = _image(image)
    _check_size(height, width)
    rows, row_weights = _weights(_coordinates(data.shape[0], height), kernel, radius)
    cols, col_weights = _weights(_coordinates(data.shape[1], width), kernel, radius)
    rows = np.clip(rows, 0, data.shape[0] - 1)
    cols = np.clip(cols, 0, data.shape[1] - 1)
    # weights must be renormalised where clamping repeated an edge pixel
    row_weights = row_weights / row_weights.sum(axis=1, keepdims=True)
    col_weights = col_weights / col_weights.sum(axis=1, keepdims=True)
    gathered_rows = data[rows]                                  # (target height, taps, width)
    intermediate = np.einsum("it,itx->ix", row_weights, gathered_rows)
    gathered_cols = intermediate[:, cols]                       # (height, target width, taps)
    return np.einsum("ijt,jt->ij", gathered_cols, col_weights)


def bilinear(image, height: int, width: int) -> np.ndarray:
    return _resample(image, height, width, _linear, 1)


def bicubic(image, height: int, width: int) -> np.ndarray:
    return _resample(image, height, width, _catmull_rom, 2)


def psnr(reference, test) -> float:
    first = _image(reference)
    second = _image(test)
    if first.shape != second.shape:
        raise ValueError("images must have the same shape")
    error = np.mean((first - second) ** 2)
    if error == 0:
        return float("inf")
    peak = max(float(first.max()), float(second.max()), 1.0)
    return float(10 * np.log10(peak ** 2 / error))
