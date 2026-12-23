"""Tests for the v6 additions (PROTOCOL.md): holidays, the weather-free set,
the history cap, the training-weather arm, calendar covariates for Chronos-2,
forecast weather and the LEAR ensemble for prices, and the analysis scripts.

None of these tests needs torch, downloaded weights or raw data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from open_forecast import foundation
from open_forecast.contracts import Split
from open_forecast.experiment import apply_weather_forecasts
from open_forecast.features import build_sequence_partitions, build_tabular_frame, holiday_features
from open_forecast.price import PriceData, build_design, lear_ensemble_forecast
from open_forecast.rolling import fold_settings, make_fold_builder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import breakeven  # noqa: E402
import price_decomposition  # noqa: E402

H = 24
ZONES = ["Z1", "Z2"]
WEATHER = ["Z1_Dry_Bulb", "Z2_Dry_Bulb"]
LAGS, ROLLS = [0, 1, 2, 3, 6, 12, 23], [3, 24]


def _hourly(days=30, seed=3, start="2024-01-01"):
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=24 * days, freq="h")
    data = {z: 100 + rng.normal(size=len(index)) for z in ZONES}
    data.update({w: rng.normal(size=len(index)) for w in WEATHER})
    return pd.DataFrame(data, index=index)


# --- holidays ---------------------------------------------------------------
def test_us_holidays_and_periods():
    index = pd.date_range("2025-07-03", periods=72, freq="h")
    flags = holiday_features(index, {"calendar": "US", "periods": [["2025-07-05", "2025-07-05"]]})
    by_day = flags.groupby(index.normalize()).max()
    assert by_day["is_holiday"].tolist() == [0.0, 1.0, 0.0]          # July 4th
    assert by_day["in_holiday_period"].tolist() == [0.0, 0.0, 1.0]
    assert holiday_features(index, None).shape[1] == 0                # v5 runs unchanged


def test_holiday_flags_depend_only_on_the_calendar():
    hourly = _hourly(start="2024-11-20")
    t = hourly.index[24 * 20]
    spec = {"calendar": "US"}
    x, _ = build_tabular_frame(hourly, ZONES, WEATHER, "weather_time_history", H, LAGS, ROLLS,
                               weather_path_stats=True, holidays=spec)
    assert "is_holiday" in x.columns
    changed = hourly.copy()
    changed.loc[changed.index > t, ZONES] += 50.0
    x2, _ = build_tabular_frame(changed, ZONES, WEATHER, "weather_time_history", H, LAGS, ROLLS,
                                weather_path_stats=True, holidays=spec)
    assert np.allclose(x.loc[t], x2.loc[t])


# --- weather-free information set -------------------------------------------
def test_calendar_history_uses_no_weather_and_only_recent_load():
    hourly = _hourly()
    t = hourly.index[24 * 20]
    changed = hourly.copy()
    changed[WEATHER] += 50.0                                           # all weather
    changed.loc[changed.index < t - pd.Timedelta(hours=23), ZONES] += 50.0   # old load
    changed.loc[changed.index > t, ZONES] += 50.0                      # future load
    row = lambda frame: build_tabular_frame(frame, ZONES, WEATHER, "calendar_history", H, LAGS, ROLLS,
                                            weather_path_stats=True)[0].loc[t].to_numpy(float)
    assert np.allclose(row(hourly), row(changed))
    split = Split(hourly.index[200:300], hourly.index[330:380], pd.DatetimeIndex([t]), H, H, H)
    seq = lambda frame: build_sequence_partitions(frame, ZONES, WEATHER, "calendar_history", H, 24,
                                                  split)["test"].x[0]
    assert np.allclose(seq(hourly), seq(changed))


# --- history cap and short-history rule -------------------------------------
def _config(history_days=None, epochs=None):
    training = {"seed": 0, "epochs": 60, "early_stopping_patience": 10}
    if epochs is not None:
        training["short_history_epochs"] = epochs
    rolling = {"window_days": 28, "validation_days": 28}
    if history_days is not None:
        rolling["history_days"] = history_days
    return {"features": {"tree_lags": LAGS, "rolling_windows": ROLLS, "weekly_lags": [144, 168]},
            "forecast": {"horizon_hours": H, "lookback_hours": 24}, "training": training, "rolling": rolling}


def test_history_cap_keeps_every_input_inside_the_history():
    start = pd.Timestamp("2024-06-01")
    config, validation_days, data_start, lookback = fold_settings(_config(180), start, ["weather_time_history"])
    assert validation_days == 28 and data_start == start - pd.Timedelta(days=180) and lookback == 23
    index = pd.date_range("2023-11-01", "2024-07-15", freq="h")
    split = make_fold_builder(start, 28, validation_days, data_start, lookback)(index, H)
    assert split.train.min() == data_start + pd.Timedelta(hours=23)
    assert split.train.max() + pd.Timedelta(hours=H) < split.validation.min()
    assert split.validation.max() + pd.Timedelta(hours=H) < split.test.min()


def test_short_history_rule():
    start = pd.Timestamp("2024-06-01")
    with pytest.raises(ValueError, match="short_history_epochs"):
        fold_settings(_config(14), start, ["weather_time_history"])
    config, validation_days, _, _ = fold_settings(_config(14, epochs=12), start, ["weather_time_history"])
    assert validation_days == 3.5
    assert config["training"]["epochs"] == 12 and config["training"]["restore_best"] is False
    assert config["training"]["early_stopping_patience"] > 12


# --- training-weather arm -----------------------------------------------------
def test_missing_forecasts_are_dropped_not_filled(tmp_path):
    hourly = _hourly(days=4)
    fc = hourly[WEATHER].iloc[24:].copy() + 1.0                          # archive starts on day 2
    fc.index.name = "ts"
    fc.reset_index().to_csv(tmp_path / "fc.csv", index=False)
    filled, absent = apply_weather_forecasts(hourly, tmp_path / "fc.csv", WEATHER)
    strict, _ = apply_weather_forecasts(hourly, tmp_path / "fc.csv", WEATHER, fill_missing=False)
    assert int(absent.sum()) == 24
    assert np.allclose(filled[WEATHER].iloc[:24], hourly[WEATHER].iloc[:24])
    assert strict[WEATHER].iloc[:24].isna().all().all()
    assert np.allclose(strict[WEATHER].iloc[24:], hourly[WEATHER].iloc[24:] + 1.0)


# --- Chronos-2 context floor and calendar covariates -------------------------
class _Recorder:
    def __init__(self):
        self.inputs = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        self.inputs.extend(inputs)
        return [np.zeros((1, prediction_length, 1)) for _ in inputs], None


def test_chronos2_context_floor_and_calendar(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(foundation, "pipeline_factory", lambda name, device: recorder)
    monkeypatch.setattr(foundation, "_PIPELINES", {})
    hourly = _hourly()
    t = hourly.index[24 * 20]
    floor = t - pd.Timedelta(hours=99)
    foundation.predict_load("chronos2", hourly, pd.DatetimeIndex([t]), ZONES, WEATHER, H,
                            {"context_hours": 512, "context_start": floor,
                             "calendar_covariates": True, "holidays": {"calendar": "US"}})
    item = recorder.inputs[0]
    assert len(item["target"]) == 100                                  # cut at the floor
    assert {"cal_hour_sin", "cal_is_holiday"} <= set(item["future_covariates"])
    assert all(len(v) == H for v in item["future_covariates"].values())
    assert all(len(v) == 100 for v in item["past_covariates"].values())
    with pytest.raises(ValueError):
        foundation.predict_load("chronos2", hourly, pd.DatetimeIndex([floor - pd.Timedelta(hours=1)]),
                                ZONES, WEATHER, H, {"context_start": floor})


# --- prices: forecast weather and the LEAR ensemble --------------------------
def _price_hourly(days=120, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=24 * days, freq="h")
    base = 50 + 10 * np.sin(2 * np.pi * index.hour / 24) + rng.normal(0, 3, len(index))
    return pd.DataFrame({"Price": base, "Temp": rng.normal(10, 5, len(index))}, index=index)


def test_forecast_weather_replaces_only_day_d():
    hourly = _price_hourly()
    override = hourly[["Temp"]] + 100.0
    data = PriceData(hourly, {"Temp": (0, 1)}, {}, future_override=override)
    x, _ = build_design(data, "price_exogenous")
    day = x.index[50]
    assert np.allclose(x.loc[day, [f"Temp_d0_h{h}" for h in range(24)]],
                       hourly.loc[day:day + pd.Timedelta(hours=23), "Temp"] + 100.0)
    previous = day - pd.Timedelta(days=1)
    assert np.allclose(x.loc[day, [f"Temp_d1_h{h}" for h in range(24)]],
                       hourly.loc[previous:previous + pd.Timedelta(hours=23), "Temp"])


def test_chronos2_price_future_override(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(foundation, "pipeline_factory", lambda name, device: recorder)
    monkeypatch.setattr(foundation, "_PIPELINES", {})
    hourly = _price_hourly()
    override = hourly[["Temp"]] + 100.0
    day = pd.Timestamp("2024-03-01")
    foundation.predict_price_days("chronos2", hourly, pd.DatetimeIndex([day]), {"Temp": (0,)}, True,
                                  {"context_hours": 300, "future_override": override})
    item = recorder.inputs[0]
    end = hourly.index.get_loc(day)
    assert np.allclose(item["future_covariates"]["Temp"], hourly["Temp"].iloc[end:end + 24] + 100.0)
    assert np.allclose(item["past_covariates"]["Temp"], hourly["Temp"].iloc[end - 300:end])
    # with a bidding gate, D-1 hours after the gate take the forecast, earlier hours stay observed
    recorder.inputs.clear()
    foundation.predict_price_days("chronos2", hourly, pd.DatetimeIndex([day]), {"Temp": (0,)}, True,
                                  {"context_hours": 300, "future_override": override, "override_past_hours": 15})
    past = recorder.inputs[0]["past_covariates"]["Temp"]
    assert np.allclose(past[-15:], hourly["Temp"].iloc[end - 15:end] + 100.0)
    assert np.allclose(past[:-15], hourly["Temp"].iloc[end - 300:end - 15])


def test_lear_ensemble_members_never_see_the_forecast_block(monkeypatch, tmp_path):
    import open_forecast.price as price

    x, y = build_design(PriceData(_price_hourly(), {}, {}), "price_only")
    seen = []

    def spy(model, x_train, y_train, x_test, params, seed):
        seen.append(len(x_train))
        return np.full((len(x_test), 24), float(len(x_train)))

    monkeypatch.setattr(price, "_fit_predict", spy)
    test_days = y.index[-3:]
    config = {"lear_ensemble": {"windows": [14, 28], "recalibration_days": 1}}
    out = lear_ensemble_forecast(x, y, test_days, config, 0, tmp_path, "k")
    assert seen == [14, 14, 14, 28, 28, 28]                            # window w = w past days
    assert np.allclose(out.to_numpy(), 21.0)                           # equal-weight mean


# --- analysis -----------------------------------------------------------------
def test_level_shape_decomposition_is_exact():
    rng = np.random.default_rng(4)
    days = np.repeat(pd.date_range("2025-01-01", periods=20), 24)
    frame = pd.DataFrame({"day": days, "actual": rng.normal(50, 10, len(days))})
    frame["predicted"] = frame["actual"] + rng.normal(2, 5, len(days))
    parts = price_decomposition.daily_parts(frame)
    assert np.allclose(parts["mse"], parts["level"] + parts["shape"])


def test_break_even_formula():
    p = {"a": 4.0, "b": 20.0, "alpha": 0.5, "s_T": 0.6, "c": 6.0, "s_FM": 0.4}
    assert breakeven.break_even(p, 0.0) == pytest.approx(100.0)
    assert breakeven.break_even(p, 3.0) == pytest.approx((20 / 1.4) ** 2)
    assert breakeven.break_even({**p, "c": 3.0}, 0.0) == float("inf")    # zero-shot wins everywhere
    assert breakeven.predicted_gap(p, 100.0, 0.0) == pytest.approx(0.0)


# --- end to end: history cap, training-weather arm and test-weather variants --
def test_rolling_harness_with_v6_options(tmp_path):
    import json

    from open_forecast.rolling import run_rolling

    rng = np.random.default_rng(7)
    index = pd.date_range("2024-01-01", periods=24 * 120, freq="h")
    temp = 10 + 8 * np.sin(2 * np.pi * index.dayofyear / 365) + rng.normal(0, 2, len(index))
    frame = pd.DataFrame({"DateTime": index.strftime("%m/%d/%Y %H:%M"), "W": temp,
                          "Z1": 100 + 3 * temp + rng.normal(0, 2, len(index)),
                          "Z2": 80 + 2 * temp + rng.normal(0, 2, len(index))})
    frame.to_csv(tmp_path / "data.csv", index=False)
    forecast = pd.DataFrame({"ts": index, "W": temp + rng.normal(0, 3, len(index))})
    forecast.to_csv(tmp_path / "fc_test.csv", index=False)
    forecast[forecast["ts"] >= "2024-02-15"].to_csv(tmp_path / "fc_train.csv", index=False)
    config = {
        "dataset": {"path": str(tmp_path / "data.csv"), "datetime_column": "DateTime",
                    "target_columns": ["Z1", "Z2"], "weather_columns": ["W"],
                    "test_weather_variants": {"fc": str(tmp_path / "fc_test.csv")},
                    "train_weather_csv": str(tmp_path / "fc_train.csv")},
        "forecast": {"horizon_hours": 24, "lookback_hours": 24},
        "features": {"tree_lags": LAGS, "rolling_windows": ROLLS, "weather_path_stats": True,
                     "holidays": {"calendar": "US"}},
        "training": {"seed": 0, "short_history_epochs": 5},
        "models": {"hist_gradient_boosting": {"max_iter": 20}},
        "rolling": {"test_starts": ["2024-04-01"], "window_days": 7, "validation_days": 7,
                    "history_days": 45},
    }
    run_rolling(config, ["hist_gradient_boosting", "persistence"],
                ["weather_time_history", "calendar_history"], tmp_path / "out")
    preds = pd.read_csv(tmp_path / "out" / "rolling_test_predictions.csv.gz")
    assert set(preds["model"]) == {"hist_gradient_boosting", "hist_gradient_boosting@fc", "persistence"}
    base = preds[preds["model"] == "hist_gradient_boosting"].set_index(["feature_mode", "forecast_origin", "zone"])
    alt = preds[preds["model"] == "hist_gradient_boosting@fc"].set_index(["feature_mode", "forecast_origin", "zone"])
    assert not np.allclose(base.loc["weather_time_history", "predicted"], alt.loc["weather_time_history", "predicted"])
    assert np.allclose(base.loc["calendar_history", "predicted"], alt.loc["calendar_history", "predicted"])
    fold = next((tmp_path / "out").glob("fold_*"))
    manifest = json.loads((fold / "run_manifest.json").read_text())
    # 45 days of history, of which 45/4 = 11.25 days validation (short-history rule)
    assert manifest["split"]["validation_forecast_origin_start"] == "2024-03-20 18:00:00"
    report = json.loads((fold / "weather_inputs.json").read_text())
    assert report["training_hours_without_forecast"] > 0          # archive starts 2024-02-15


def test_forecasts_move_to_the_local_market_clock(tmp_path):
    from open_forecast.price import _forecast_on_market_clock

    fixed = pd.date_range("2024-03-09 20:00", "2024-03-10 06:00", freq="h")     # UTC-05:00 clock
    pd.DataFrame({"ts": fixed, "Dry_Bulb": np.arange(len(fixed), dtype=float),
                  "Dew_Point": 0.0}).to_csv(tmp_path / "fc.csv", index=False)
    local = pd.date_range("2024-03-09 20:00", "2024-03-10 07:00", freq="h")     # naive local wall clock
    out = _forecast_on_market_clock(tmp_path / "fc.csv", local, ["Dry_Bulb", "Dew_Point"])
    # 01:00 EST is the 6th fixed hour (value 5); 03:00 EDT is the next real hour (value 6)
    assert out.loc["2024-03-10 01:00", "Dry_Bulb"] == 5.0
    assert out.loc["2024-03-10 03:00", "Dry_Bulb"] == 6.0
    assert out.loc["2024-03-10 02:00", "Dry_Bulb"] == 5.5          # the missing local hour, interpolated


# --- Phase 0 review fixes -----------------------------------------------------
def test_us_holidays_actual_observed_bridge_and_local_clock():
    days = pd.date_range("2026-07-02", "2026-07-06", freq="D")
    flags = holiday_features(days, {"calendar": "US"})
    assert flags["is_holiday"].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]   # observed Fri 3rd AND actual Sat 4th
    bridge = holiday_features(pd.DatetimeIndex(["2025-11-28", "2025-12-24", "2025-12-31", "2025-12-30"]),
                              {"calendar": "US"})["is_bridge"]
    assert bridge.tolist() == [1.0, 1.0, 1.0, 0.0]
    # ISO-NE fixed UTC-05:00 clock: in July local midnight is 23:00 on the fixed clock
    clock = {"fixed_utc_offset_hours": -5, "local_tz": "America/New_York"}
    hours = pd.DatetimeIndex(["2025-07-03 22:00", "2025-07-03 23:00", "2025-07-04 22:00", "2025-07-04 23:00"])
    assert holiday_features(hours, {"calendar": "US", "clock": clock})["is_holiday"].tolist() == [0.0, 1.0, 1.0, 0.0]


def test_weather_error_scores_only_the_hours_that_enter_the_test():
    import weather_error

    hours = weather_error.test_hours(["2025-01-01"], 2, 24)["2025-01-01"]
    assert hours[0] == pd.Timestamp("2025-01-01 01:00") and hours[-1] == pd.Timestamp("2025-01-03 23:00")
    index = pd.date_range("2024-12-31", periods=24 * 6, freq="h")
    observed = pd.DataFrame({"ME_Dry_Bulb": 10.0, "ME_Dew_Point": 0.0}, index=index)
    forecast = observed + 2.0
    forecast.loc[hours[:10], "ME_Dry_Bulb"] = np.nan                    # 10 hours missing from the archive
    table = weather_error.error_table(observed, forecast, hours, ["ME_Dry_Bulb", "ME_Dew_Point"])
    dry = table.set_index("column").loc["ME_Dry_Bulb"]
    assert dry["mae"] == pytest.approx(2.0) and dry["bias"] == pytest.approx(2.0)
    assert dry["coverage"] == pytest.approx(1 - 10 / len(hours))
    assert weather_error.summary(table)["weather_mae"] == pytest.approx(2.0)


def test_lear_fits_windows_shorter_than_its_feature_count():
    from open_forecast.price import _fit_predict

    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 120))
    y = rng.normal(size=(40, 24))
    columns = [f"f{i}" for i in range(116)] + [f"dow_{d}" for d in range(4)]
    out = _fit_predict("lear", x, y, x[:2], {"_columns": columns}, 0)   # 40 days, 120 features
    assert out.shape == (2, 24) and np.isfinite(out).all()


def test_test_origin_hours_subsample():
    start = pd.Timestamp("2024-06-01")
    index = pd.date_range("2024-01-01", "2024-07-15", freq="h")
    split = make_fold_builder(start, 7, 28, test_origin_hours=[9, 21])(index, H)
    assert set(split.test.hour) == {9, 21} and len(split.test) == 14


def test_timesfm_batch_passes_context_plus_horizon_covariates():
    """TimesFM-2.5 wrapper: each covariate spans exactly context + horizon,
    contexts are cut to the compiled maximum, and only the horizon is returned."""
    import numpy as np
    from open_forecast import foundation as fm

    seen = {}

    class Fake:
        def forecast_with_covariates(self, inputs, dynamic_numerical_covariates, **kw):
            seen["inputs"] = [len(x) for x in inputs]
            seen["cov"] = {k: [len(v) for v in vs] for k, vs in dynamic_numerical_covariates.items()}
            seen["kw"] = kw
            return [np.arange(24, dtype=float) + i for i in range(len(inputs))], None

        def forecast(self, horizon, inputs):
            return np.ones((len(inputs), 30)), None  # backcast-style longer output

    long, short = np.arange(3000.0), np.arange(300.0)
    past = [{"t": np.arange(3000.0)}, {"t": np.arange(300.0)}]
    future = [{"t": np.arange(24.0)}, {"t": np.arange(24.0)}]
    out = fm._timesfm_batch(Fake(), [long, short], 24, past, future, batch_size=8)
    assert out.shape == (2, 24) and out[1, 0] == 1
    assert seen["inputs"] == [fm.TIMESFM_MAX_CONTEXT, 300]
    assert seen["cov"]["t"] == [fm.TIMESFM_MAX_CONTEXT + 24, 324]
    assert seen["kw"]["xreg_mode"] == "xreg + timesfm"
    uni = fm._timesfm_batch(Fake(), [short], 24, None, None, batch_size=8)
    assert uni.shape == (1, 24)
    assert "timesfm25" in fm.COVARIATE_MODELS


def test_train_blocks_have_equal_size_and_expected_placement():
    import pandas as pd
    from open_forecast.rolling import TRAIN_DESIGNS, train_blocks

    T = pd.Timestamp("2025-07-01")
    for design in TRAIN_DESIGNS:
        blocks = train_blocks(design, T, 28)
        total = sum((hi - lo for lo, hi in blocks), pd.Timedelta(0))
        assert total == pd.Timedelta(days=90), design
        assert max(hi for _, hi in blocks) <= T - pd.Timedelta(days=28) or design.startswith(("same", "opposite"))
        assert max(hi for _, hi in blocks) < T - pd.Timedelta(days=28) + pd.Timedelta(days=1)
    same = train_blocks("same_season_last_year", T, 28)[0]
    assert same[0].month in (5, 6) and same[1].month in (8, 9) and same[0].year == 2024
    spread = train_blocks("spread", T, 28)
    assert len(spread) == 12 and {lo.month for lo, _ in spread} == set(range(1, 13))
