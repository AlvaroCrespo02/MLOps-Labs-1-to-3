import json

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGE_SIZE = 224


class PetClassifier:
    """Loads the ONNX model and labels once, and predicts images."""

    def __init__(self, model_path: str, labels_path: str):
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2  # match the CPUs given to the container
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        with open(labels_path, encoding="utf-8") as f:
            self.class_names = json.load(f)["class_names"]

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Match training: RGB, resize to 224x224, scale to [0, 1], channels first, batch dim.
        Normalization is inside the ONNX model, so it is not applied here."""
        image = image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
        )
        array = np.asarray(image, dtype=np.float32) / 255.0
        return array.transpose(2, 0, 1)[np.newaxis, ...]

    def predict(self, image: Image.Image) -> dict:
        outputs = self.session.run(None, {self.input_name: self.preprocess(image)})
        logits = outputs[0][0]
        index = int(np.argmax(logits))
        return {"label": self.class_names[index], "index": index}
