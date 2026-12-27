import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.model import SolarBiGRU, SolarCNN1D


def _metrics(prediction: np.ndarray, target: np.ndarray, name: str = "") -> dict:
    mae = float(np.mean(np.abs(prediction - target)))
    rmse = float(np.sqrt(np.mean((prediction - target) ** 2)))
    nmae = mae / 1411.0
    return {
        "name": name,
        "mae": mae,
        "rmse": rmse,
        "nmae": nmae,
    }


def evaluate_predictions(prediction: np.ndarray, target: np.ndarray,
                         X: np.ndarray, inv: np.ndarray,
                         inverter_names: list[str], test_mask: np.ndarray) -> dict:
    test_X = X[test_mask]
    test_inv = inv[test_mask]
    target_test = target[test_mask]
    daylight = test_X[:, 2, :].mean(axis=1) > 0.05

    global_metrics = _metrics(prediction, target_test, "global")
    daylight_metrics = _metrics(prediction[daylight], target_test[daylight], "daylight")

    by_inverter = []
    for index, name in enumerate(inverter_names):
        mask = test_inv == index
        if mask.any():
            by_inverter.append({
                "inverter": name,
                **{k: v for k, v in _metrics(prediction[mask], target_test[mask]).items() if k != "name"},
            })

    cloudiness = test_X[:, 2, :].mean(axis=1)
    median_irradiation = float(np.median(cloudiness))
    clear_mask = cloudiness > median_irradiation
    cloud_mask = ~clear_mask
    weather_segments = {
        "clear": _metrics(prediction[clear_mask], target_test[clear_mask], "clear"),
        "variable_or_cloudy": _metrics(
            prediction[cloud_mask], target_test[cloud_mask], "variable_or_cloudy"
        ),
        "median_irradiation": median_irradiation,
    }

    errors = np.mean(np.abs(prediction - target_test), axis=1)
    worst_indices = np.argsort(errors)[-3:][::-1]
    return {
        "global": global_metrics,
        "daylight": daylight_metrics,
        "by_inverter": by_inverter,
        "weather_segments": weather_segments,
        "worst_indices": worst_indices.tolist(),
        "worst_errors": errors[worst_indices].tolist(),
        "daylight_fraction": float(daylight.mean()),
    }


def infer_model(model: torch.nn.Module, X: np.ndarray, inv: np.ndarray,
                batch_size: int = 512) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            prediction = model(
                torch.from_numpy(X[start:start + batch_size]).to(device),
                torch.from_numpy(inv[start:start + batch_size]).to(device),
            )
            predictions.append(prediction.cpu().numpy())
    return np.concatenate(predictions)


def run_evaluation(training_result: dict) -> dict:
    root = Path.cwd()
    data = np.load(root / "data/processed/solar_windows.npz")
    X, y, inv = data["X"], data["y"], data["inverter_ids"]
    test_mask = data["test_mask"]
    train_mask = data["train_mask"]
    times = data["window_times"]
    audit = json.loads((root / "artifacts/audit.json").read_text(encoding="utf-8"))
    inverter_names = audit["inverters"]

    params = training_result["tuning"]["params"]
    cnn = SolarCNN1D(base_filters=params["base_filters"], dropout=params["dropout"])
    checkpoint = torch.load(training_result["best_result"]["path"], map_location="cpu", weights_only=True)
    cnn.load_state_dict(checkpoint["state_dict"])
    cnn_prediction = infer_model(cnn, X[test_mask], inv[test_mask])
    cnn_result = evaluate_predictions(
        cnn_prediction, y, X, inv, inverter_names, test_mask
    )

    gru = SolarBiGRU(dropout=params["dropout"])
    gru_checkpoint = torch.load(root / "artifacts/gru_model.pt", map_location="cpu", weights_only=True)
    gru.load_state_dict(gru_checkpoint["state_dict"])
    gru_prediction = infer_model(gru, X[test_mask], inv[test_mask])
    gru_result = evaluate_predictions(gru_prediction, y, X, inv, inverter_names, test_mask)

    persistence_prediction = np.repeat(X[test_mask][:, 0, -1:], 4, axis=1)
    persistence_result = evaluate_predictions(
        persistence_prediction, y, X, inv, inverter_names, test_mask
    )

    train_times = pd_datetime(times[train_mask])
    hourly_means = {}
    for hour in range(24):
        mask = train_times.hour == hour
        hourly_means[hour] = float(np.mean(y[train_mask][mask])) if mask.any() else float(np.mean(y[train_mask]))
    test_times = pd_datetime(times[test_mask])
    hourly_prediction = np.array([
        [hourly_means.get(int(timestamp.hour), float(np.mean(y[train_mask])))] * 4
        for timestamp in test_times
    ])
    hourly_result = evaluate_predictions(hourly_prediction, y, X, inv, inverter_names, test_mask)

    worst_indices = cnn_result["worst_indices"]
    fig, axes = plt.subplots(len(worst_indices), 1, figsize=(11, 9), sharex=False)
    if len(worst_indices) == 1:
        axes = [axes]
    test_X = X[test_mask]
    test_y = y[test_mask]
    for axis, local_index in zip(axes, worst_indices):
        history_ac = test_X[local_index, 0]
        axis.plot(np.arange(-24, 0) * 0.25, history_ac, label="Historia AC (escalada)", color="#577590")
        axis.plot(np.arange(0, 4) * 0.25, test_y[local_index], label="Real", color="#2a9d8f")
        axis.plot(np.arange(0, 4) * 0.25, cnn_prediction[local_index], label="SolarCNN1D", color="#e76f51")
        axis.set_title(f"Caso {local_index} - MAE {cnn_result['worst_errors'][worst_indices.index(local_index)]:.1f} kW "
                       f"- inversor {inverter_names[int(inv[test_mask][local_index])]}")
        axis.set_xlabel("Horas respecto al inicio del horizonte")
        axis.set_ylabel("AC_POWER (kW / gráfico escalado)")
        axis.legend()
    fig.tight_layout()
    fig.savefig(root / "artifacts/m3_error_cases.png", dpi=160)
    plt.close(fig)

    best_seed = training_result["best_result"]["seed"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for seed in training_result["curves"]:
        if seed != "gru":
            axes[0].plot(training_result["curves"][seed]["train_mse"], label=f"seed {seed}")
            axes[1].plot(training_result["curves"][seed]["val_mse"], label=f"seed {seed}")
    axes[0].set_title("MSE de entrenamiento por época")
    axes[1].set_title("MSE de validación por época")
    for axis in axes:
        axis.set_xlabel("Época")
        axis.legend()
    fig.tight_layout()
    fig.savefig(root / "artifacts/m2_learning_curves.png", dpi=160)
    plt.close(fig)

    summary = {
        "persistence": persistence_result["global"],
        "hourly_mean": hourly_result["global"],
        "SolarCNN1D": cnn_result,
        "SolarBiGRU": gru_result,
        "test_global_mae": cnn_result["global"]["mae"],
        "test_global_rmse": cnn_result["global"]["rmse"],
        "test_daylight_mae": cnn_result["daylight"]["mae"],
        "best_seed": best_seed,
    }
    (root / "artifacts/metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez(
        root / "artifacts/evaluation.npz",
        cnn_prediction=cnn_prediction,
        gru_prediction=gru_prediction,
        target=y[test_mask],
        X=X[test_mask],
        inv=inv[test_mask],
        test_times=times[test_mask],
    )
    return summary


def pd_datetime(values: np.ndarray):
    import pandas as pd
    return pd.to_datetime(values.astype("datetime64[ns]"))
