"""Zero-shot time-series foundation models under the framework's information sets.

Supported models (weights download from the Hugging Face Hub on first use):

``chronos_bolt_small`` / ``chronos_bolt_base``
    amazon/chronos-bolt-{small,base}. Univariate: sees only the target history.
``chronos2``
    amazon/chronos-2. Accepts covariates: past-only covariates and covariates
    known over the forecast horizon. Used here with exactly the exogenous
    inputs the feature-based models receive, so the comparison isolates the
    learner rather than the information set.

No model is fine-tuned: every forecast is zero-shot from a context window that
ends at the forecast origin (load) or at the end of day D-1 (price).

``pipeline_factory`` can be overridden (tests inject a deterministic fake that
reproduces the seasonal-naive forecast, proving index alignment end to end).
"""

from __future__ import annotations

import os
from typing import Callable

import numpy as np
import pandas as pd

FOUNDATION_MODELS = {
    "chronos_bolt_small": "amazon/chronos-bolt-small",
    "chronos_bolt_base": "amazon/chronos-bolt-base",
    "chronos2": "amazon/chronos-2",
    # Second family (v6): TimesFM-2.5. Covariates enter through the package's
    # in-context linear regression ("xreg + timesfm"): a ridge fit of the
    # context on the covariates, then TimesFM on the residual. Weights are
    # pinned by revision in PROTOCOL.md.
    "timesfm25": "google/timesfm-2.5-200m-pytorch",
}
COVARIATE_MODELS = {"chronos2", "timesfm25"}
TIMESFM_MODELS = {"timesfm25"}
# Compiled context, a multiple of the 32-step patch; inputs are padded to it, so it
# is set to the 512-h load context (4x cheaper than 2,048). Longer contexts are cut to it.
TIMESFM_MAX_CONTEXT = int(os.environ.get("OPEN_FORECAST_TIMESFM_CONTEXT", 512))
_PIPELINES: dict[str, object] = {}


def calendar_covariates(index: pd.DatetimeIndex, holidays: dict | None) -> dict[str, np.ndarray]:
    """Calendar and holiday features of each timestamp, for Chronos-2 (v6).

    They are known for any future hour, so they are valid past AND future
    covariates. Same columns the trained models get (``features._calendar_features``).
    """
    from .features import _calendar_features

    frame = _calendar_features(index, holidays)
    return {f"cal_{c}": frame[c].to_numpy(dtype=float) for c in frame.columns}


def _timesfm_factory(model: str, device: str):
    import timesfm

    pipeline = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        FOUNDATION_MODELS[model], revision=os.environ.get("OPEN_FORECAST_TIMESFM_REVISION"))
    pipeline.compile(timesfm.ForecastConfig(
        max_context=TIMESFM_MAX_CONTEXT, max_horizon=128, normalize_inputs=True,
        use_continuous_quantile_head=True, fix_quantile_crossing=True,
        return_backcast=True,  # required by forecast_with_covariates
        per_core_batch_size=64))
    return pipeline


def _default_factory(model: str, device: str):
    if model in TIMESFM_MODELS:
        return _timesfm_factory(model, device)
    import torch
    from chronos import BaseChronosPipeline

    dtype = torch.float32 if device in ("cpu", "mps") else torch.bfloat16
    return BaseChronosPipeline.from_pretrained(FOUNDATION_MODELS[model], device_map=device, torch_dtype=dtype)


pipeline_factory: Callable[[str, str], object] = _default_factory


def get_pipeline(model: str, device: str = "cpu"):
    if model not in FOUNDATION_MODELS:
        raise ValueError(f"Unknown foundation model: {model}")
    key = f"{model}@{device}"
    if key not in _PIPELINES:
        _PIPELINES[key] = pipeline_factory(model, device)
    return _PIPELINES[key]


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=float)


def forecast_batch(
    model: str,
    contexts: list[np.ndarray],
    horizon: int,
    past_covariates: list[dict[str, np.ndarray]] | None = None,
    future_covariates: list[dict[str, np.ndarray]] | None = None,
    device: str = "cpu",
    batch_size: int = 256,
) -> np.ndarray:
    """Median forecasts, shape [len(contexts), horizon]."""
    pipeline = get_pipeline(model, device)
    if model in TIMESFM_MODELS:
        return _timesfm_batch(pipeline, contexts, horizon, past_covariates, future_covariates, batch_size)
    outputs = []
    for start in range(0, len(contexts), batch_size):
        stop = start + batch_size
        if model in COVARIATE_MODELS:
            inputs = []
            for i in range(start, min(stop, len(contexts))):
                item = {"target": contexts[i].astype(np.float32)}
                if past_covariates is not None:
                    item["past_covariates"] = {k: v.astype(np.float32) for k, v in past_covariates[i].items()}
                    item["future_covariates"] = {k: v.astype(np.float32) for k, v in future_covariates[i].items()}
                inputs.append(item)
            quantiles, _ = pipeline.predict_quantiles(inputs, prediction_length=horizon, quantile_levels=[0.5])
            # list of [n_variates=1, horizon, 1]
            outputs.extend(_to_numpy(q)[0, :, 0] for q in quantiles)
        else:
            try:
                import torch

                batch = [torch.tensor(c, dtype=torch.float32) for c in contexts[start:stop]]
            except ImportError:  # only reachable with an injected test pipeline
                batch = [c.astype(np.float32) for c in contexts[start:stop]]
            quantiles, _ = pipeline.predict_quantiles(batch, prediction_length=horizon, quantile_levels=[0.5])
            outputs.extend(_to_numpy(quantiles)[:, :, 0])
    return np.vstack(outputs)


# --------------------------------------------------------------------------
# Load harness: direct t+H point forecast at every hourly forecast origin
# --------------------------------------------------------------------------
def predict_load(
    model: str,
    hourly: pd.DataFrame,
    origins: pd.DatetimeIndex,
    targets: list[str],
    weather: list[str],
    horizon: int,
    settings: dict,
    future_frame: pd.DataFrame | None = None,
) -> np.ndarray:
    """Return y_hat(t + H) for every origin t and zone, shape [origins, zones].

    ``future_frame`` (same index as ``hourly``) supplies the future weather
    covariates over t+1..t+H, e.g. archived forecasts; default ``hourly``.

    Context = the last ``context_hours`` observations ending at t (inclusive),
    never reaching before ``settings["context_start"]`` (v6 history cap: a
    system with a short history has no older data).
    chronos2 additionally receives the zone's weather columns as covariates:
    past values over the context and the declared target-time weather proxy
    over t+1..t+H (the same proxy the feature-based models use); with
    ``settings["calendar_covariates"]`` also the calendar and holiday features.
    """
    context = settings.get("context_hours", 512)
    context_start = settings.get("context_start")
    floor = 0 if context_start is None else int(hourly.index.searchsorted(pd.Timestamp(context_start)))
    calendar = (calendar_covariates(hourly.index, settings.get("holidays"))
                if settings.get("calendar_covariates") and model in COVARIATE_MODELS else {})
    device = settings.get("device", os.environ.get("OPEN_FORECAST_DEVICE", "cpu"))
    batch_size = settings.get("batch_size", 256)
    positions = hourly.index.get_indexer(origins)
    if (positions < 0).any():
        raise ValueError("Forecast origin missing from the hourly index.")
    future_frame = hourly if future_frame is None else future_frame
    result = np.zeros((len(origins), len(targets)))
    for z, zone in enumerate(targets):
        series = hourly[zone].to_numpy(dtype=float)
        zone_weather = [c for c in weather if c.startswith(f"{zone}_")] or list(weather)
        contexts, past, future = [], [], []
        for p in positions:
            if p < floor:
                raise ValueError("Forecast origin lies before the declared data start.")
            lo = max(floor, p - context + 1)
            contexts.append(series[lo : p + 1])
            if model in COVARIATE_MODELS:
                past.append({**{c: hourly[c].to_numpy()[lo : p + 1] for c in zone_weather},
                             **{c: v[lo : p + 1] for c, v in calendar.items()}})
                future.append({**{c: future_frame[c].to_numpy()[p + 1 : p + 1 + horizon] for c in zone_weather},
                               **{c: v[p + 1 : p + 1 + horizon] for c, v in calendar.items()}})
        use_cov = model in COVARIATE_MODELS
        path = forecast_batch(model, contexts, horizon, past if use_cov else None,
                              future if use_cov else None, device, batch_size)
        result[:, z] = path[:, horizon - 1]
    return result


def _timesfm_batch(pipeline, contexts, horizon, past_covariates, future_covariates, batch_size) -> np.ndarray:
    """TimesFM-2.5 point forecasts, shape [len(contexts), horizon].

    Without covariates: ``forecast``. With covariates: ``forecast_with_covariates``
    in "xreg + timesfm" mode, each covariate given over context + horizon.
    """
    outputs = []
    for start in range(0, len(contexts), batch_size):
        idx = range(start, min(start + batch_size, len(contexts)))
        inputs = [contexts[i][-TIMESFM_MAX_CONTEXT:].astype(np.float32) for i in idx]
        if past_covariates is None:
            point, _ = pipeline.forecast(horizon=horizon, inputs=inputs)
            outputs.extend(np.asarray(point, dtype=float)[:, -horizon:])
            continue
        names = list(past_covariates[start].keys())
        dynamic = {
            name: [np.concatenate([past_covariates[i][name][-len(inputs[j]):],
                                   future_covariates[i][name][:horizon]]).astype(np.float32)
                   for j, i in enumerate(idx)]
            for name in names
        }
        point, _ = pipeline.forecast_with_covariates(
            inputs=inputs, dynamic_numerical_covariates=dynamic, xreg_mode="xreg + timesfm",
            normalize_xreg_target_per_input=True, ridge=0.0)
        outputs.extend(np.asarray(p, dtype=float)[:horizon] for p in point)
    return np.vstack(outputs)


# --------------------------------------------------------------------------
# Price harness: 24 hourly prices of day D from information up to end of D-1
# --------------------------------------------------------------------------
def predict_price_days(
    model: str,
    hourly: pd.DataFrame,
    days: pd.DatetimeIndex,
    exogenous_lags: dict[str, tuple[int, ...]],
    use_exogenous: bool,
    settings: dict,
    past_delay_hours: dict[str, int] | None = None,
) -> np.ndarray:
    """Return [len(days), 24] forecasts.

    With ``use_exogenous`` (chronos2 only), every exogenous column is a past
    covariate; columns whose declared lags include 0 (known for day D) are also
    supplied as future covariates. Past-only columns (e.g. ISO-NE RT_Demand)
    are never given for day D, and an observed series is delayed by
    ``past_delay_hours[column]`` so that its newest value is the last one
    observed before the bidding gate on D-1.
    """
    past_delay_hours = past_delay_hours or {}
    context = settings.get("context_hours", 2048)
    future_override = settings.get("future_override")   # v6: forecast weather for day D
    # v6: trailing context hours that lie after the bidding gate (ISO-NE: 15, i.e.
    # D-1 from hour-ending 10); overridden series take their forecast values there
    gate_hours = int(settings.get("override_past_hours", 0))
    calendar = (calendar_covariates(hourly.index, settings.get("holidays"))
                if settings.get("calendar_covariates") and use_exogenous else {})
    device = settings.get("device", os.environ.get("OPEN_FORECAST_DEVICE", "cpu"))
    price = hourly["Price"].to_numpy(dtype=float)
    contexts, past, future = [], [], []
    for day in days:
        end = hourly.index.get_indexer([day])[0]          # first hour of day D
        if end < 0:
            raise ValueError(f"Day {day} not in hourly index")
        lo = max(0, end - context)
        contexts.append(price[lo:end])
        if use_exogenous:
            item = {}
            for c in exogenous_lags:
                values = hourly[c].shift(past_delay_hours.get(c, 0)).bfill().to_numpy()[lo:end]
                if gate_hours and future_override is not None and c in future_override:
                    # hours of D-1 after the bidding gate are not observed yet when the
                    # forecast is made: the forecaster has the same archived forecast there
                    values = values.copy()
                    values[-gate_hours:] = future_override[c].to_numpy()[end - gate_hours:end]
                item[c] = values
            past.append({**item, **{c: v[lo:end] for c, v in calendar.items()}})
            # past covariates stay observed; day-D values of a column come from
            # ``future_override`` (archived forecasts) when one is declared
            source = {c: (future_override[c] if future_override is not None and c in future_override
                          else hourly[c]).to_numpy() for c, lags in exogenous_lags.items() if 0 in lags}
            future.append({**{c: v[end : end + 24] for c, v in source.items()},
                           **{c: v[end : end + 24] for c, v in calendar.items()}})
    if use_exogenous and model not in COVARIATE_MODELS:
        raise ValueError(f"{model} cannot use exogenous covariates")
    return forecast_batch(model, contexts, 24, past if use_exogenous else None,
                          future if use_exogenous else None, device, settings.get("batch_size", 64))
