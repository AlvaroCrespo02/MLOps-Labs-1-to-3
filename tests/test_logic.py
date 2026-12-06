"""Logic tests for mylib/mylib.py."""

import pytest
from PIL import Image

from mylib.mylib import CLASS_NAMES, predict_class, resize_image, to_grayscale


@pytest.fixture
def rgb_image():
    return Image.new("RGB", (100, 50), color=(255, 0, 0))


def test_predict_class_returns_known_class(rgb_image):
    assert predict_class(rgb_image) in CLASS_NAMES


def test_resize_image_returns_requested_size(rgb_image):
    assert resize_image(rgb_image, 64, 32).size == (64, 32)


@pytest.mark.parametrize("width, height", [(0, 10), (10, 0), (-1, 10), (10, -5)])
def test_resize_image_rejects_non_positive_dimensions(rgb_image, width, height):
    with pytest.raises(ValueError, match="must be positive"):
        resize_image(rgb_image, width, height)


def test_to_grayscale_returns_mode_l_with_same_size(rgb_image):
    gray = to_grayscale(rgb_image)
    assert gray.mode == "L"
    assert gray.size == rgb_image.size


def test_to_grayscale_pure_red_has_expected_luminance(rgb_image):
    # Pure red (255, 0, 0) becomes about 76 in ITU-R 601-2 luma (0.299 * 255)
    gray = to_grayscale(rgb_image)
    pixel = gray.getpixel((0, 0))
    assert isinstance(pixel, int)
    assert abs(pixel - 76) <= 1
