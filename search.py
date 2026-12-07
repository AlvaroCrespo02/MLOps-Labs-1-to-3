import os

import mlflow
import optuna
import torch

from train import DEFAULT_TRACKING_URI, EXPERIMENT_NAME, train_model

N_TRIALS = 10
SEARCH_EPOCHS = 3   # short epochs for the search
FINAL_EPOCHS = 6    # longer training for the best configuration
SEED = 42
MODELS = ["mobilenet_v2", "mobilenet_v3_small", "resnet18", "efficientnet_b0"]
BATCH_SIZES = [16, 32, 64]


def objective(trial):
    model_name = trial.suggest_categorical("model", MODELS)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", BATCH_SIZES)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_name = f"trial{trial.number}_{model_name}_lr{lr:.5f}_bs{batch_size}"
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.set_tag("optuna_trial", trial.number)
        try:
            return train_model(model_name, lr, batch_size, SEARCH_EPOCHS, SEED, device,
                               trial=trial, register=False)
        except optuna.TrialPruned:
            mlflow.set_tag("pruned", True)
            raise  # Optuna records the trial as pruned


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    with mlflow.start_run(run_name="optuna_study"):
        mlflow.log_params({
            "search_models": ", ".join(MODELS),
            "search_batch_sizes": ", ".join(map(str, BATCH_SIZES)),
            "search_lr_range": "1e-4 to 1e-2 (log scale)",
            "n_trials": N_TRIALS,
            "search_epochs": SEARCH_EPOCHS,
            "final_epochs": FINAL_EPOCHS,
            "sampler": "TPESampler",
            "pruner": "MedianPruner(n_warmup_steps=1)",
            "seed": SEED,
        })

        study.optimize(objective, n_trials=N_TRIALS)

        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        mlflow.log_metrics({
            "best_search_val_accuracy": study.best_value,
            "pruned_trials": pruned,
            "complete_trials": len(study.trials) - pruned,
        })
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

        os.makedirs("results", exist_ok=True)
        table_path = "results/optuna_trials.csv"
        study.trials_dataframe().to_csv(table_path, index=False)
        mlflow.log_artifact(table_path)

        # Retrain the best configuration with more epochs and register it
        best = study.best_params
        with mlflow.start_run(run_name=f"best_{best['model']}_lr{best['lr']:.5f}_bs{best['batch_size']}_final", nested=True):
            final_acc = train_model(best["model"], best["lr"], best["batch_size"],
                                    FINAL_EPOCHS, SEED, device, register=True)
            print(f"Final model validation accuracy: {final_acc:.3f}")

        print(f"Best search params: {best} | pruned: {pruned}/{N_TRIALS}")


if __name__ == "__main__":
    main()