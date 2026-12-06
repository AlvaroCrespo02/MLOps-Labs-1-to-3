"""
REST API of the Image Processor built with FastAPI.

Endpoints:
    GET  /            home page
    GET  /health      health check
    POST /prediction  take an image and it's size
"""

import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from mylib.mylib import predict_class

app = FastAPI(
    title="API of the Image Processor using FastAPI",
    description="API to perform arithmetical operations using mylib.calculator",
    version="0.1.0",
)

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Accepted image formats and maximum upload size (10 MB)
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_DIMENSION = 4096


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Home page with a link to the interactive documentation (/docs)."""
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
def health():
    """Health check: it answers while the API is running."""
    return {"status": "ok"}


@app.post("/prediction")
async def prediction(
    image: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
):
    """
    Receives an image and the target dimensions, validates them and returns
    the predicted class.

    - image: JPEG, PNG or WebP file, up to 10 MB
    - width, height: target dimensions in pixels (1 to 4096)
    """
    if image.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported image type")

    if not (1 <= width <= MAX_DIMENSION and 1 <= height <= MAX_DIMENSION):
        raise HTTPException(
            status_code=400,
            detail=f"Width and height must be between 1 and {MAX_DIMENSION}",
        )

    data = await image.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB")

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()  # checks the file is a valid, uncorrupted image
        pil_image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(
            status_code=400, detail="Corrupted or invalid image"
        ) from exc

    try:
        predicted_class = predict_class(pil_image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    return {
        "filename": image.filename,
        "requested_size": {"width": width, "height": height},
        "predicted_class": predicted_class,
    }
