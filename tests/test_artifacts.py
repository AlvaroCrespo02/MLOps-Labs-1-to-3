from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def test_onnx_artifacts_exist():
    assert (MODEL_DIR / "model.onnx").is_file()
    assert (MODEL_DIR / "class_labels.json").is_file()
    assert (MODEL_DIR / "metadata.json").is_file()
