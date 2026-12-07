"""
Image processing library
"""

import json
from pathlib import Path

from PIL import Image

from mylib.classifier import PetClassifier

# Resolved from this file, so it works whatever the current directory is (also in Docker)
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "model.onnx"
LABELS_PATH = MODEL_DIR / "class_labels.json"
METADATA_PATH = MODEL_DIR / "metadata.json"


def load_classifier() -> PetClassifier:
    """Load the ONNX model once. Call it at API start-up, never per request."""
    return PetClassifier(str(MODEL_PATH), str(LABELS_PATH))


def load_metadata() -> dict:
    """Return the metadata of the production model (registered model, version, metrics)."""
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def predict_class(classifier: PetClassifier, image: Image.Image) -> str:
    """Return the breed predicted for the image."""
    return classifier.predict(image)["label"]


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize the image to width x height pixels."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return image.resize((width, height))


def to_grayscale(image: Image.Image) -> Image.Image:
    """Return the image converted to grayscale."""
    return image.convert("L")
