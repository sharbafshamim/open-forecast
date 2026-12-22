"""v6 end-to-end check of the LSTM and the real Chronos-2 code (no downloads).

A tiny randomly initialised Chronos2Pipeline stands in for the released
weights, so the package's own input validation runs on what open_forecast
sends. Skipped where torch or chronos-forecasting is not installed.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
c2 = pytest.importorskip("chronos.chronos2")

from open_forecast import foundation  # noqa: E402
from open_forecast.rolling import run_rolling  # noqa: E402


@pytest.fixture
def tiny_chronos2(monkeypatch):
    torch.manual_seed(0)
    quantiles = [round(q, 2) for q in np.arange(0.05, 1.0, 0.05)]
    config = c2.Chronos2CoreConfig(d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=4,
                                   chronos_config={"context_length": 8192, "input_patch_size": 16,
                                                   "output_patch_size": 16, "input_patch_stride": 16,
                                                   "quantiles": quantiles, "max_output_patches": 4,
                                                   "use_reg_token": True, "use_arcsinh": True})
    pipeline = c2.Chronos2Pipeline(model=c2.Chronos2Model(config).eval())
    contexts = []

    class Recording:
        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            contexts.extend(len(i["target"]) for i in inputs)
            return pipeline.predict_quantiles(inputs, prediction_length=prediction_length,
                                              quantile_levels=quantile_levels)

    monkeypatch.setattr(foundation, "pipeline_factory", lambda name, device: Recording())
    monkeypatch.setattr(foundation, "_PIPELINES", {})
    return contexts


def test_lstm_and_chronos2_with_every_v6_option(tmp_path, tiny_chronos2):
    rng = np.random.default_rng(7)
    index = pd.date_range("2024-01-01", periods=24 * 100, freq="h")
    temp = 10 + 8 * np.sin(2 * np.pi * index.dayofyear / 365) + rng.normal(0, 2, len(index))
    pd.DataFrame({"DateTime": index.strftime("%m/%d/%Y %H:%M"), "W": temp,
                  "Z1": 100 + 3 * temp + rng.normal(0, 2, len(index)),
                  "Z2": 80 + 2 * temp + rng.normal(0, 2, len(index))}).to_csv(tmp_path / "data.csv", index=False)
    fc = pd.DataFrame({"ts": index, "W": temp + rng.normal(0, 3, len(index))})
    fc.to_csv(tmp_path / "fc.csv", index=False)
    fc[fc["ts"] >= "2024-03-01"].to_csv(tmp_path / "fc_train.csv", index=False)
    config = {
        "dataset": {"path": str(tmp_path / "data.csv"), "datetime_column": "DateTime",
                    "target_columns": ["Z1", "Z2"], "weather_columns": ["W"],
                    "test_weather_variants": {"fc": str(tmp_path / "fc.csv")},
                    "train_weather_csv": str(tmp_path / "fc_train.csv")},
        "forecast": {"horizon_hours": 24, "lookback_hours": 24},
        "features": {"tree_lags": [0, 1, 2, 3, 6, 12, 23], "rolling_windows": [3, 24],
                     "weekly_lags": [144, 168], "weather_path_stats": True, "holidays": {"calendar": "US"}},
        "training": {"seed": 42, "epochs": 5, "early_stopping_patience": 3, "batch_size": 64,
                     "learning_rate": 0.001, "weight_decay": 0.0001, "short_history_epochs": 3},
        "models": {"lstm": {"hidden_size": 16, "num_layers": 1, "dropout": 0.0}},
        "foundation": {"context_hours": 512, "calendar_covariates": True},
        "rolling": {"test_starts": ["2024-04-01"], "window_days": 3, "validation_days": 7, "history_days": 20},
    }
    run_rolling(config, ["lstm", "chronos2"], ["weather_time_history", "weather_time_history_weekly"],
                tmp_path / "out")
    preds = pd.read_csv(tmp_path / "out" / "rolling_test_predictions.csv.gz")
    assert {"lstm", "lstm@fc", "chronos2", "chronos2@fc"} <= set(preds["model"])
    assert preds["predicted"].notna().all()
    fold = next((tmp_path / "out").glob("fold_*"))
    training = pd.read_csv(fold / "deep_training.csv")
    assert (training["epochs_run"] == 3).all()                     # short-history rule: fixed epochs
    # 20 days of history: no Chronos-2 context reaches before test_start - 20 days
    assert min(tiny_chronos2) == 20 * 24 + 1 and max(tiny_chronos2) <= 512
    lstm = preds[preds["feature_mode"] == "weather_time_history"]
    assert not np.allclose(lstm[lstm["model"] == "lstm"]["predicted"], lstm[lstm["model"] == "lstm@fc"]["predicted"])


def test_chronos2_price_inputs_pass_the_package_validation(tiny_chronos2):
    rng = np.random.default_rng(1)
    index = pd.date_range("2024-01-01", periods=24 * 100, freq="h")
    hourly = pd.DataFrame({"Price": 50 + rng.normal(0, 3, len(index)), "Dry_Bulb": rng.normal(10, 5, len(index)),
                           "RT_Demand": 1000 + rng.normal(0, 50, len(index))}, index=index)
    values = foundation.predict_price_days(
        "chronos2", hourly, pd.date_range("2024-03-01", periods=3), {"Dry_Bulb": (0,), "RT_Demand": (2, 7)}, True,
        {"context_hours": 2048, "future_override": hourly[["Dry_Bulb"]] + 5.0, "override_past_hours": 15,
         "calendar_covariates": True, "holidays": {"calendar": "US"}}, {"RT_Demand": 15})
    assert np.asarray(values).shape == (3, 24) and np.isfinite(values).all()
