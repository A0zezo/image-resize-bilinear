import numpy as np
import pytest

from resizelite import bicubic, bilinear, nearest, psnr


def ramp(height=16, width=16):
    return np.tile(np.linspace(0, 255, width), (height, 1))


def test_identity_resize_keeps_the_image():
    image = ramp()
    for method in (nearest, bilinear, bicubic):
        assert np.allclose(method(image, 16, 16), image)


def test_shapes():
    image = ramp()
    for method in (nearest, bilinear, bicubic):
        assert method(image, 8, 32).shape == (8, 32)


def test_constant_image_stays_constant():
    image = np.full((10, 10), 42.0)
    for method in (nearest, bilinear, bicubic):
        result = method(image, 25, 25)
        assert np.allclose(result, 42.0, atol=1e-9)


def test_nearest_repeats_pixels():
    image = np.array([[0.0, 100.0], [200.0, 255.0]])
    result = nearest(image, 4, 4)
    assert set(np.unique(result)) == {0.0, 100.0, 200.0, 255.0}
    assert np.allclose(result[:2, :2], 0.0)


def test_bilinear_keeps_a_linear_ramp_linear():
    image = ramp(8, 8)
    upscaled = bilinear(image, 32, 32)
    row = upscaled[0]
    assert np.all(np.diff(row) >= -1e-9)                 # monotone, as the source is
    ideal = np.linspace(0, 255, 32)
    assert np.abs(row - ideal).max() < 12                # follows the straight line, within resampling error


def test_bicubic_overshoots_on_a_step_edge():
    image = np.zeros((16, 16))
    image[:, 8:] = 255.0
    result = bicubic(image, 64, 64)
    assert result.max() > 255.0 or result.min() < 0.0     # ringing at the edge


def test_psnr_edges():
    image = ramp()
    assert psnr(image, image) == float("inf")
    assert 20 < psnr(image, image + 5) < 40


def test_validation():
    with pytest.raises(ValueError):
        nearest(np.zeros((2, 2, 2)), 4, 4)
    with pytest.raises(ValueError):
        bilinear(ramp(), 0, 4)
    with pytest.raises(ValueError):
        psnr(np.zeros((2, 2)), np.zeros((3, 3)))
