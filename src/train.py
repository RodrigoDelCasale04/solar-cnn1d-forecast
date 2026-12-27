import copy
import random
from pathlib import Path

import numpy as np
import optuna
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import SolarBiGRU, SolarCNN1D


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray,
                         np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load("data/processed/solar_windows.npz")
    return (data["X"], data["y"], data["inverter_ids"], data["window_times"],
            data["train_mask"], data["val_mask"], data["test_mask"])


def mae(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction - target)))


def train_model(model: nn.Module, X: np.ndarray, y: np.ndarray,
                train_mask: np.ndarray, val_mask: np.ndarray,
                epochs: int, batch_size: int, lr: float, weight_decay: float,
                seed: int) -> tuple[nn.Module, list[float], list[float], float]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[train_mask]), torch.from_numpy(y[train_mask]),
                      torch.from_numpy(load_data()[2][train_mask])),
        batch_size=batch_size, shuffle=True,
    )
    val_x = torch.from_numpy(X[val_mask]).to(device)
    val_y = torch.from_numpy(y[val_mask]).to(device)
    val_inv = torch.from_numpy(load_data()[2][val_mask]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    train_losses, val_losses = [], []
    best_mae = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        running = 0.0
        for batch_x, batch_y, batch_inv in train_loader:
            batch_x, batch_y, batch_inv = batch_x.to(device), batch_y.to(device), batch_inv.to(device)
            optimizer.zero_grad()
            prediction = model(batch_x, batch_inv)
            loss = loss_fn(prediction, batch_y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(batch_x)
        train_losses.append(running / len(X[train_mask]))
        model.eval()
        with torch.no_grad():
            prediction = model(val_x, val_inv)
            val_loss = loss_fn(prediction, val_y).item()
            val_mae = mae(prediction.cpu().numpy(), val_y.cpu().numpy())
        val_losses.append(val_loss)
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, train_losses, val_losses, best_mae


def tune_cnn(X: np.ndarray, y: np.ndarray, train_mask: np.ndarray,
             val_mask: np.ndarray, inv: np.ndarray, trials: int, epochs: int,
             batch_size: int) -> dict:
    _ = inv
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        base_filters = trial.suggest_categorical("base_filters", [24, 32, 48])
        lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.05, 0.30)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        model = SolarCNN1D(base_filters=base_filters, dropout=dropout)
        _, _, _, val_mae = train_model(
            model, X, y, train_mask, val_mask, epochs, batch_size,
            lr, weight_decay, 42,
        )
        trial.set_user_attr("base_filters", base_filters)
        trial.set_user_attr("lr", lr)
        trial.set_user_attr("dropout", dropout)
        trial.set_user_attr("weight_decay", weight_decay)
        return val_mae

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=trials)
    params = {
        "base_filters": int(study.best_params["base_filters"]),
        "lr": float(study.best_params["lr"]),
        "dropout": float(study.best_params["dropout"]),
        "weight_decay": float(study.best_params["weight_decay"]),
    }
    optuna_results = [
        {"trial": trial.number, "val_mae": trial.value, **trial.params}
        for trial in study.trials
    ]
    return {"params": params, "trials": optuna_results,
            "best_trial": study.best_trial.number, "best_val_mae": study.best_value}


def run_training() -> dict:
    root = Path.cwd()
    config = yaml.safe_load((root / "configs/default.yaml").read_text(encoding="utf-8"))
    X, y, inv, _, train_mask, val_mask, _test_mask = load_data()
    tuning = tune_cnn(
        X, y, train_mask, val_mask, inv,
        config["training"]["optuna_trials"], config["training"]["optuna_epochs"],
        config["training"]["batch_size"],
    )
    params = tuning["params"]
    curves = {}
    cnn_results = []
    best_result = None

    for seed in config["training"]["seeds"]:
        model = SolarCNN1D(
            base_filters=params["base_filters"], dropout=params["dropout"],
        )
        model, train_losses, val_losses, val_mae = train_model(
            model, X, y, train_mask, val_mask, config["training"]["epochs"],
            config["training"]["batch_size"], params["lr"], params["weight_decay"], seed,
        )
        state_path = root / f"artifacts/cnn_seed_{seed}.pt"
        torch.save({"state_dict": model.state_dict(), "params": params}, state_path)
        curves[str(seed)] = {"train_mse": train_losses, "val_mse": val_losses}
        cnn_results.append({"seed": seed, "val_mae": val_mae, "path": str(state_path)})
        if best_result is None or val_mae < best_result["val_mae"]:
            best_result = {"seed": seed, "val_mae": val_mae, "path": str(state_path), "model": model}

    gru_model = SolarBiGRU(dropout=params["dropout"])
    gru_model, gru_train, gru_val, gru_val_mae = train_model(
        gru_model, X, y, train_mask, val_mask, config["training"]["epochs"],
        config["training"]["batch_size"], params["lr"], params["weight_decay"], 42,
    )
    torch.save({"state_dict": gru_model.state_dict(), "params": params},
               root / "artifacts/gru_model.pt")
    curves["gru"] = {"train_mse": gru_train, "val_mse": gru_val}

    return {
        "tuning": tuning,
        "cnn_results": cnn_results,
        "best_result": best_result,
        "gru": {"val_mae": gru_val_mae},
        "curves": curves,
    }
