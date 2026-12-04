from pathlib import Path

from gridsight.data import generate_demo_data
from gridsight.model import train_and_evaluate


def test_training_creates_chronological_artifacts(tmp_path: Path) -> None:
    raw = generate_demo_data(periods=2_000)
    metrics = train_and_evaluate(raw, "VIC1", output_dir=tmp_path)

    assert metrics.train_rows > metrics.test_rows > 0
    assert metrics.demand_mae_mw > 0
    assert 0 <= metrics.interval_coverage_pct <= 100
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "predictions.csv").exists()
    assert (tmp_path / "models.joblib").exists()
