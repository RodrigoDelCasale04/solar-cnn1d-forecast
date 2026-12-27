import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import SolarBiGRU, SolarCNN1D


def test_cnn_smoke():
    model = SolarCNN1D(base_filters=16)
    X = torch.randn(4, 8, 24)
    inv = torch.randint(0, 22, (4,))
    output = model(X, inv)
    assert output.shape == (4, 4)


def test_gru_smoke():
    model = SolarBiGRU(hidden_size=16)
    X = torch.randn(3, 8, 24)
    inv = torch.randint(0, 22, (3,))
    assert model(X, inv).shape == (3, 4)


def test_synthetic_app_inference():
    model = SolarCNN1D(base_filters=16)
    X = np.zeros((1, 8, 24), dtype=np.float32)
    inv = np.array([0], dtype=np.int64)
    with torch.no_grad():
        prediction = model(
            torch.from_numpy(X),
            torch.from_numpy(inv),
        ).numpy()
    assert prediction.shape == (1, 4)
    assert np.isfinite(prediction).all()


def test_persistence_no_regression_threshold():
    metrics_path = Path("artifacts/metrics_summary.json")
    if not metrics_path.exists():
        import pytest
        pytest.skip("Pipeline must generate metrics before no-regression test")
    import json
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    persistence_mae = metrics["persistence"]["mae"]
    cnn_mae = metrics["SolarCNN1D"]["global"]["mae"]
    improvement = (persistence_mae - cnn_mae) / persistence_mae
    assert improvement >= 0.25
