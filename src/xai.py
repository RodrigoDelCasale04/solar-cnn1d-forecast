import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.model import SolarCNN1D

FEATURE_NAMES = [
    "AC_POWER", "DC_POWER", "IRRADIATION", "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE", "TEMP_DIFF", "HOUR_SIN", "HOUR_COS",
]


def integrated_gradients(model: torch.nn.Module, X: torch.Tensor,
                         inv: torch.Tensor, steps: int = 64) -> torch.Tensor:
    model.eval()
    X = X.clone().detach()
    baseline = torch.zeros_like(X)
    total = torch.zeros_like(X)
    for i in range(steps + 1):
        scaled = (baseline + (float(i) / steps) * (X - baseline)).detach().requires_grad_(True)
        model.zero_grad()
        prediction = model(scaled, inv)
        prediction.sum().backward()
        total += scaled.grad.detach()
    return (X.detach() - baseline) * total / (steps + 1)


def permutation_feature_importance(model: torch.nn.Module, X: np.ndarray,
                                   inv: np.ndarray, y: np.ndarray) -> np.ndarray:
    from src.evaluate import infer_model
    baseline = infer_model(model, X, inv)
    baseline_mae = np.mean(np.abs(baseline - y))
    importances = []
    rng = np.random.default_rng(42)
    for channel in range(X.shape[1]):
        permuted = X.copy()
        permuted[:, channel, :] = rng.permutation(permuted[:, channel, :].ravel()).reshape(
            permuted[:, channel, :].shape
        )
        prediction = infer_model(model, permuted, inv)
        importances.append(np.mean(np.abs(prediction - y)) - baseline_mae)
    return np.asarray(importances)


def run_xai(training_result: dict) -> dict:
    root = Path.cwd()
    evaluation = np.load(root / "artifacts/evaluation.npz")
    X = evaluation["X"]
    y = evaluation["target"]
    inv = evaluation["inv"]
    params = training_result["tuning"]["params"]
    model = SolarCNN1D(base_filters=params["base_filters"], dropout=params["dropout"])
    checkpoint = torch.load(training_result["best_result"]["path"], map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])

    metrics = json.loads((root / "artifacts/metrics_summary.json").read_text(encoding="utf-8"))
    worst_indices = metrics["SolarCNN1D"]["worst_indices"]
    local_X = torch.from_numpy(X[worst_indices])
    local_inv = torch.from_numpy(inv[worst_indices])
    attributions = integrated_gradients(model, local_X, local_inv)
    attribution_np = attributions.numpy()
    channel_importance = np.mean(np.abs(attribution_np), axis=(0, 2))
    heatmap = np.mean(np.abs(attribution_np), axis=0)

    pfi = permutation_feature_importance(model, X, inv, y)
    saliency = np.mean(np.abs(attribution_np), axis=(0, 2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].barh(FEATURE_NAMES, channel_importance)
    axes[0].set_title("Integrated Gradients - importancia por variable")
    axes[0].set_xlabel("Importancia absoluta media")
    axes[1].imshow(heatmap, aspect="auto", cmap="magma",
                   extent=[-6, 0, 7.5, -0.5])
    axes[1].set_yticks(range(8), FEATURE_NAMES)
    axes[1].set_xticks(np.arange(-6, 0.25, 1))
    axes[1].set_xlabel("Horas previas")
    axes[1].set_title("Mapa temporal medio (IG)")
    fig.tight_layout()
    fig.savefig(root / "artifacts/m3_integrated_gradients.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4))
    x = np.arange(len(FEATURE_NAMES))
    axis.bar(x - 0.18, pfi, width=0.36, label="Permutación (ΔMAE kW)", color="#577590")
    axis.bar(x + 0.18, saliency, width=0.36, label="IG/saliency relativo", color="#e76f51")
    axis.set_xticks(x, FEATURE_NAMES, rotation=35, ha="right")
    axis.set_title("Contraste PFI / Integrated Gradients")
    fig.tight_layout()
    fig.savefig(root / "artifacts/m3_feature_importance.png", dpi=160)
    plt.close(fig)

    np.savez(
        root / "artifacts/xai.npz",
        attributions=attribution_np,
        channel_importance=channel_importance,
        heatmap=heatmap,
        pfi=pfi,
        saliency=saliency,
        worst_indices=np.asarray(worst_indices),
    )
    output = {
        "channel_importance": {name: float(value) for name, value in zip(FEATURE_NAMES, channel_importance)},
        "pfi": {name: float(value) for name, value in zip(FEATURE_NAMES, pfi)},
    }
    (root / "artifacts/xai_summary.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return output
