"""Model input preparation shared by EuroSAT and the Cluj imagery."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from sat.bands import BANDS, RGB_BANDS, composite

# What DINOv2 was trained with.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DINOV2_SIZE = 224  # 16 x 16 tiles of 14 px


def dinov2_input(images: np.ndarray, source_bands: Sequence[str] = BANDS, size: int = DINOV2_SIZE) -> torch.Tensor:
    """(N, C, H, W) raw DNs (reflectance x 10000, no offset) -> (N, 3, size, size) float32 for DINOv2.

    Channels are red, green, blue, picked by name from `source_bands`. Brightness uses the fixed
    reflectance ceiling of `sat.bands.composite`, so it is comparable across datasets and years.
    """
    rgb = np.stack([composite(im, RGB_BANDS, source_bands=source_bands) for im in images])  # (N, H, W, 3)
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std
