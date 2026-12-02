"""Cut a full image into the EuroSAT-sized patch grid, and put per-patch values back on it."""
from __future__ import annotations

import numpy as np

from sat.eurosat import PATCH_SIZE


def tile(image: np.ndarray, patch: int = PATCH_SIZE) -> tuple[np.ndarray, int, int]:
    """(C, H, W) -> (rows * cols, C, patch, patch) in row-major order, plus rows and cols.

    Pixels that do not fill a whole patch are dropped from the right and bottom edges, so patch
    (r, c) covers image[:, r*patch:(r+1)*patch, c*patch:(c+1)*patch].
    """
    c, h, w = image.shape
    rows, cols = h // patch, w // patch
    if rows == 0 or cols == 0:
        raise ValueError(f"image {h}x{w} is smaller than one {patch}x{patch} patch")
    x = image[:, :rows * patch, :cols * patch]
    x = x.reshape(c, rows, patch, cols, patch).transpose(1, 3, 0, 2, 4)
    return np.ascontiguousarray(x.reshape(rows * cols, c, patch, patch)), rows, cols


def valid_fraction(patches: np.ndarray) -> np.ndarray:
    """Share of pixels per patch with data in every band (0 DN = no data), shape (N,)."""
    return (patches > 0).all(axis=1).mean(axis=(1, 2))
