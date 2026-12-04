import json

import numpy as np
import pandas as pd
import pytest

from gridsight.certified_model import ModelTask, lagged_features, load_certified_series


@pytest.mark.parametrize("task", list(ModelTask))
@pytest.mark.parametrize("delay", [0, 1])
def test_unavailable_observations_cannot_change_current_features(task, delay):
    step = 30 if task == ModelTask.DEMAND else 5
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=2200, freq=f"{step}min"),
            "demand_mw": np.arange(2200) + 1000,
            "price_aud_mwh": np.arange(2200) - 100,
        }
    )
    current = 2100
    before = lagged_features(frame, task, delay).loc[current]
    frame.loc[current - delay:, ["demand_mw", "price_aud_mwh"]] = 9999
    after = lagged_features(frame, task, delay).loc[current]
    pd.testing.assert_series_equal(before, after)
    assert after["demand_mw_lag_1"] == 3099 - delay


def test_certified_loader_rejects_changed_input_bytes(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({
        "quality_status": "pass",
        "datasets": {"demand_30m": {"sha256": "0" * 64}},
    }))
    (tmp_path / "demand_30m.csv").write_text("changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_certified_series(tmp_path, ModelTask.DEMAND)
