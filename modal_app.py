"""
Hosting of the backend on Modal.

Modal runs the Docker image of the API published in Docker Hub by the CI/CD pipeline
and serves the FastAPI app as a web endpoint (ASGI) with a public HTTPS URL. 
The URL does not change between deployments, so it is stored as the BACKEND_API_URL 
secret of the GitHub repository and used by the GUI.

Deploy (requires a Modal token: `uv run modal token new`, or MODAL_TOKEN_ID and
MODAL_TOKEN_SECRET as environment variables):
    make modal-deploy      # uv run modal deploy modal_app.py
Temporary deployment with logs while developing (stopped with Ctrl+C):
    make modal-serve       # uv run modal serve modal_app.py
"""

import os
import sys

import modal

DOCKER_IMAGE = os.environ.get(
    "DOCKER_IMAGE", "docker.io/alvarocrespo02/mlops-lab2:latest"
)

GPU = os.environ.get("MODAL_GPU") or None  # None = CPU

image = modal.Image.from_registry(DOCKER_IMAGE)

app = modal.App("image-processor-api")


@app.function(image=image, gpu=GPU, scaledown_window=120)
@modal.asgi_app()
def serve():
    """Returns the FastAPI app included in the image; Modal serves it at a public URL."""
    # The code of the API is in /app inside the image (see the Dockerfile)
    sys.path.insert(0, "/app")
    # Imported here because the API only exists inside the image, not locally in Modal's
    # client when deploying
    # pylint: disable=import-outside-toplevel
    from api.api import app as fastapi_app

    return fastapi_app