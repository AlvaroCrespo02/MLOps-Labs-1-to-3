"""
Gradio GUI of the image processor (frontend).

It is a microservice of its own: it does not import the project logic, it only
calls the /prediction endpoint of the REST API (backend) through HTTP. The URL of
the API is read from the API_URL environment variable.
"""

import io
import os

import gradio as gr
import requests

# URL of the API created with FastAPI (environment variable of the GUI service)
API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

# Modal stops the container of the API after some time without requests and the next
# request has to wait for a new one to start (cold start), so the timeout is generous
TIMEOUT = float(os.environ.get("API_TIMEOUT", "60"))


def predict(image, width, height):
    """Sends the image to the API and returns the predicted class or a readable error."""
    if image is None:
        return "Error: an image is required"

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    files = {"image": ("upload.png", buffer, "image/png")}
    data = {"width": int(width), "height": int(height)}
    try:
        response = requests.post(f"{API_URL}/prediction", files=files, data=data, timeout=TIMEOUT)
    except requests.exceptions.Timeout:
        return "Error: the API did not answer in time (it may be starting, try again)"
    except requests.exceptions.RequestException as exc:
        return f"Error: could not connect to the API ({exc})"

    if response.ok:
        return response.json()["predicted_class"]

    try:
        detail = response.json().get("detail", response.text)
    except ValueError:  # the error body is not JSON
        detail = response.text
    return f"Error {response.status_code}: {detail}"


# GUI created using Gradio
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Image"),
        gr.Number(value=256, precision=0, label="Width (px)"),
        gr.Number(value=256, precision=0, label="Height (px)"),
    ],
    outputs=gr.Textbox(label="Predicted class"),
    title="Image processor created with FastAPI and Gradio",
    description=(
        "Upload a JPEG, PNG or WebP image using the /prediction endpoint of the API. "
        "The first request may take a while if the API is starting."
    ),
)

# Launch the GUI: listening on all the interfaces and on the port given in PORT (7860 locally)
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))