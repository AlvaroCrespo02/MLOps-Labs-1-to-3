import json
import os

import mlflow
import numpy as np
import onnxruntime as ort
import torch
from mlflow import MlflowClient
from numpy.testing import assert_allclose
from torch import nn
from torch.utils.data import DataLoader

from mylib.data import load_datasets, set_seed
from train import DEFAULT_TRACKING_URI, REGISTERED_MODEL_NAME, evaluate

MODEL_NAME = REGISTERED_MODEL_NAME
OUTPUT_DIR = "model"          # committed to git; the CI/CD and Dockerfile copy it
ONNX_PATH = os.path.join(OUTPUT_DIR, "model.onnx")
LABELS_PATH = os.path.join(OUTPUT_DIR, "class_labels.json")
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.json")
ALIAS = "champion"
SEED = 42


def select_best(client):
    """Return (val_accuracy, version) of the registered version with the best validation accuracy."""
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    scored = []
    for version in versions:
        run = client.get_run(version.run_id)
        acc = run.data.metrics.get("final_val_accuracy")
        if acc is not None:
            scored.append((acc, version))
    for acc, version in sorted(scored, key=lambda x: x[0], reverse=True):
        print(f"version {version.version}: val accuracy {acc:.3f}")
    return max(scored, key=lambda x: x[0])


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    client = MlflowClient()
    device = "cpu"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Select the best version by validation accuracy
    best_val_acc, best = select_best(client)
    print(f"Selected version {best.version} (run {best.run_id}) with val accuracy {best_val_acc:.3f}")

    # 2. Load it in eval mode on CPU
    model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{best.version}")
    model = model.to(device).eval()

    # 3. Evaluate once on the official test partition
    _, _, test_set, class_names = load_datasets(SEED)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=0)
    _, test_acc = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    print(f"Test accuracy: {test_acc:.3f}")
    client.log_metric(best.run_id, "test_accuracy", test_acc)

    # 4. Export to ONNX (single file, no external data)
    dummy = torch.rand(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, ONNX_PATH,
        input_names=["image"], output_names=["logits"],
        opset_version=18, external_data=False,
    )

    # 5. Check the ONNX model against PyTorch on the same input
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    x = np.random.rand(1, 3, 224, 224).astype(np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x)).numpy()
    onnx_out = session.run(None, {input_name: x})[0]
    assert_allclose(torch_out, onnx_out, rtol=1e-3, atol=1e-4)
    print("ONNX output matches PyTorch.")

    # 6. Save class labels from the run's artifact
    labels_file = mlflow.artifacts.download_artifacts(run_id=best.run_id, artifact_path="class_labels.json")
    with open(labels_file, encoding="utf-8") as f:
        labels = json.load(f)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    # 7. Save metadata and set the champion alias
    run = client.get_run(best.run_id)
    metadata = {
        "registered_model": MODEL_NAME,
        "version": int(best.version),
        "run_id": best.run_id,
        "model": run.data.params.get("model"),
        "metrics": {
            "final_val_accuracy": best_val_acc,
            "test_accuracy": test_acc,
        },
        "onnx_file_size_mb": round(os.path.getsize(ONNX_PATH) / 1e6, 2),
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    client.set_registered_model_alias(MODEL_NAME, ALIAS, best.version)
    print(f"Exported to {OUTPUT_DIR}/ and set alias '{ALIAS}' on version {best.version}.")


if __name__ == "__main__":
    main()