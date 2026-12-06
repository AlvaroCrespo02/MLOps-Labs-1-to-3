"""API tests for api/api.py using FastAPI's TestClient."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import MAX_DIMENSION, MAX_IMAGE_BYTES, app
from mylib.mylib import CLASS_NAMES


@pytest.fixture
def client():
    return TestClient(app)


def make_image_bytes(fmt="PNG", size=(20, 20)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color=(0, 128, 255)).save(buffer, format=fmt)
    return buffer.getvalue()


def post_prediction(
    client, file_bytes, content_type="image/png", width="32", height="32"
):
    """Send a multipart request to /prediction."""
    return client.post(
        "/prediction",
        data={"width": width, "height": height},
        files={"image": ("test.png", file_bytes, content_type)},
    )


# Correct inputs


@pytest.mark.parametrize(
    "fmt, content_type",
    [
        ("PNG", "image/png"),
        ("JPEG", "image/jpeg"),
        ("WEBP", "image/webp"),
    ],
)
def test_prediction_accepts_supported_formats(client, fmt, content_type):
    response = post_prediction(client, make_image_bytes(fmt), content_type)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] in CLASS_NAMES
    assert body["requested_size"] == {"width": 32, "height": 32}


def test_prediction_accepts_maximum_dimensions(client):
    response = post_prediction(
        client, make_image_bytes(), width=str(MAX_DIMENSION), height=str(MAX_DIMENSION)
    )
    assert response.status_code == 200


# Wrong inputs


def test_prediction_rejects_unsupported_content_type(client):
    response = post_prediction(
        client, make_image_bytes("PNG"), content_type="image/gif"
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported image type"


@pytest.mark.parametrize("width, height", [("0", "10"), ("10", str(MAX_DIMENSION + 1))])
def test_prediction_rejects_out_of_range_dimensions(client, width, height):
    response = post_prediction(client, make_image_bytes(), width=width, height=height)
    assert response.status_code == 400


def test_prediction_rejects_empty_file(client):
    response = post_prediction(client, b"")
    assert response.status_code == 400
    assert response.json()["detail"] == "Empty file"


def test_prediction_rejects_corrupted_image(client):
    response = post_prediction(client, b"this is not a png")
    assert response.status_code == 400
    assert response.json()["detail"] == "Corrupted or invalid image"


def test_prediction_rejects_file_over_size_limit(client):
    response = post_prediction(client, b"\x00" * (MAX_IMAGE_BYTES + 1))
    assert response.status_code == 413


def test_prediction_missing_image_returns_422(client):
    response = client.post("/prediction", data={"width": "32", "height": "32"})
    assert response.status_code == 422


def test_prediction_non_integer_dimension_returns_422(client):
    response = post_prediction(client, make_image_bytes(), width="abc")
    assert response.status_code == 422
