import numpy as np
import torch

from sat.bands import BANDS
from sat.normalize import IMAGENET_MEAN, IMAGENET_STD, dinov2_input


def _patch(**dn):
    """One constant-valued 13-band patch; bands not named are 9999, so picking a wrong one shows."""
    img = np.full((1, len(BANDS), 64, 64), 9999, dtype=np.uint16)
    for band, value in dn.items():
        img[0, BANDS.index(band)] = value
    return img


def test_dinov2_input_shape_order_and_values():
    x = dinov2_input(_patch(B04=600, B03=1500, B02=2400))
    assert x.shape == (1, 3, 224, 224) and x.dtype == torch.float32
    # reflectance / 0.3: red 0.2, green 0.5, blue 0.8, then ImageNet normalisation
    expected = [(v - m) / s for v, m, s in zip((0.2, 0.5, 0.8), IMAGENET_MEAN, IMAGENET_STD)]
    assert torch.allclose(x.mean(dim=(0, 2, 3)), torch.tensor(expected), atol=1e-4)


def test_dinov2_input_selects_bands_by_name():
    img = np.random.default_rng(0).integers(0, 4000, (2, len(BANDS), 64, 64)).astype(np.uint16)
    order = list(reversed(range(len(BANDS))))
    shuffled = dinov2_input(img[:, order], source_bands=[BANDS[i] for i in order])
    assert torch.equal(dinov2_input(img), shuffled)


def test_dinov2_input_clips_bright_pixels():
    x = dinov2_input(_patch(B04=3000, B03=3000, B02=3000))
    assert torch.allclose(x, dinov2_input(_patch(B04=9000, B03=9000, B02=9000)))
