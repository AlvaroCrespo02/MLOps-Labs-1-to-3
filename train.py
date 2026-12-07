import argparse
import os

import optuna
import mlflow
import mlflow.pytorch
import torch
from torch import nn

from mylib.data import load_datasets, make_loaders, set_seed
from mylib.model import build_model

EXPERIMENT_NAME = "oxford-pets-transfer-learning"
REGISTERED_MODEL_NAME = "oxford-pets-classifier"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def parse_args():
    parser = argparse.ArgumentParser(description="Transfer learning on Oxford-IIIT Pet")
    parser.add_argument("--model", default="mobilenet_v2",
                        choices=["mobilenet_v2", "mobilenet_v3_small", "resnet18", "efficientnet_b0"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def evaluate(model, loader, criterion, device):
    """Return (loss, accuracy) over a loader, without gradients."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train_model(model_name, lr, batch_size, epochs, seed, device, trial=None, register=True):
    """Train one configuration. Must be called inside an active MLflow run.

    Returns the final validation accuracy.
    """
    # Seed first, so the initial weights of the new head are reproducible
    set_seed(seed)

    train_set, val_set, _, class_names = load_datasets(seed)
    train_loader, val_loader = make_loaders(train_set, val_set, batch_size)

    model = build_model(model_name, num_classes=len(class_names)).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Log what is needed to reproduce this run
    mlflow.log_params({
        "model": model_name,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "seed": seed,
        "dataset": "oxford-iiit-pet",
        "image_size": 224,
        "optimizer": "adam",
        "loss": "cross_entropy",
        "val_fraction": 0.2,
    })
    mlflow.log_dict({"class_names": class_names}, "class_labels.json")

    val_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss, train_acc = running_loss / total, correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        mlflow.log_metrics({
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        }, step=epoch)
        print(f"epoch {epoch + 1}/{epochs} | train acc {train_acc:.3f} | val acc {val_acc:.3f}")

        if trial is not None:
            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    # Final metrics without a step, for easy comparison in the registry
    mlflow.log_metrics({"final_train_accuracy": train_acc, "final_val_accuracy": val_acc})

    # Serialize with pickle so the model can be reloaded in eval mode later
    if register:
        mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            serialization_format="pickle",
        )
    return val_acc


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)

    run_name = f"{args.model}_lr{args.lr}_bs{args.batch_size}_ep{args.epochs}_seed{args.seed}"
    with mlflow.start_run(run_name=run_name):
        val_acc = train_model(args.model, args.lr, args.batch_size, args.epochs, args.seed, device)
        print(f"Finished. Validation accuracy: {val_acc:.3f}")


if __name__ == "__main__":
    main()