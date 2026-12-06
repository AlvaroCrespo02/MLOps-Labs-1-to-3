"""
Image processing library
"""

import random
from PIL import Image

CLASS_NAMES = ["cat", "dog", "bird"]


def predict_class(_image: Image.Image) -> str:
    """Return a random class name (placeholder model for Lab 1)."""
    return random.choice(CLASS_NAMES)


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize the image to width x height pixels."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return image.resize((width, height))


def to_grayscale(image: Image.Image) -> Image.Image:
    """Return the image converted to grayscale."""
    return image.convert("L")
