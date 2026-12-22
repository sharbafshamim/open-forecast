# build the feature sets and splits
"""Feature-availability scenarios and common chronological data partitions."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .contracts import SequencePartition, Split, TabularPartition


FeatureMode = Literal["weather_time", "weather_time_history", "weather_time_history_weekly",
                      "calendar_history"]

HISTORY_MODES = {"weather_time_history", "weather_time_history_weekly", "calendar_history"}
# Set B without weather (v6): calendar of t+H + load observed in [t-23, t]. Its
# error cannot depend on weather quality, so it is the flat reference curve of
# the weather-quality experiments.
WEATHER_FREE_MODES = {"calendar_history"}
# Mode B+ adds the target-aligned weekly lags. At a 24-h horizon the lag of
# 144 h equals y(t + H - 168 h): the value the seasonal-naive benchmark uses.
DEFAULT_WEEKLY_LAGS = (144, 168)

# Information sets are declared as the DATA available at origin t, not as a
# feature list. Every model family may use any subset of the declared data;
# ``tests/test_information_sets.py`` checks this by perturbing everything
# outside the window and asserting that no input changes.
#   A  (weather_time):                 calendar of the target hour; weather
#                                      series up to the target hour t+H
#                                      (observed past + declared proxy for t+1..t+H)
#   B  (weather_time_history):         A + load observed in [t-23, t]
#   B+ (weather_time_history_weekly):  A + all load observed up to t
#   B-W (calendar_history):            calendar of t+H + load observed in [t-23, t]
LOAD_WINDOW_HOURS = {"weather_time": 0, "weather_time_history": 24,
                     "weather_time_history_weekly": None,   # None = unlimited
                     "calendar_history": 24}


def chronological_split(
    index: pd.DatetimeIndex,
    horizon_hours: int,
    train_fraction: float,
    validation_fraction: float,
) -> Split:
    """Split forecast origins without randomization."""
    if not index.is_monotonic_increasing:
        raise ValueError("Forecast origin index must be ordered.")

    if len(index) < 3 * horizon_hours + 10:
        raise ValueError(
            "Too few forecast origins to build horizon-purged partitions."
        )

    train_end = int(len(index) * train_fraction)
    validation_end = train_end + int(len(index) * validation_fraction)
    validation_start = train_end + horizon_hours
    test_start = validation_end + horizon_hours

    if validation_start >= validation_end or test_start >= len(index):
        raise ValueError(
            "Split fractions leave no observations after the horizon embargo."
        )

    return Split(
        train=index[:train_end],
        validation=index[validation_start:validation_end],
        test=index[test_start:],
        horizon_hours=horizon_hours,
        validation_embargoed_origins=horizon_hours,
        test_embargoed_origins=horizon_hours,
    )


US_FIXED_DATE_HOLIDAYS = ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25))


def _us_holidays(first: pd.Timestamp, last: pd.Timestamp) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """US federal holidays (actual AND observed dates) and bridge days.

    pandas' federal calendar gives observed dates only (July 4th on a Saturday
    becomes Friday July 3rd); load follows the actual day too, so both are
    flagged. Bridge days with known load effects: the day after Thanksgiving,
    December 24th and December 31st.
    """
    from pandas.tseries.holiday import USFederalHolidayCalendar

    observed = USFederalHolidayCalendar().holidays(start=first, end=last)
    years = range(first.year, last.year + 1)
    actual = pd.DatetimeIndex([pd.Timestamp(y, m, d) for y in years for m, d in US_FIXED_DATE_HOLIDAYS])
    holidays = observed.union(actual)
    thanksgiving = [d for d in observed if d.month == 11 and d.day >= 22 and d.dayofweek == 3]
    bridges = pd.DatetimeIndex([d + pd.Timedelta(days=1) for d in thanksgiving]
                               + [pd.Timestamp(y, 12, 24) for y in years]
                               + [pd.Timestamp(y, 12, 31) for y in years])
    return holidays, bridges


def _local_days(index: pd.DatetimeIndex, clock: dict | None) -> pd.DatetimeIndex:
    """Calendar day of each timestamp on the local wall clock.

    ``clock = {"fixed_utc_offset_hours": -5, "local_tz": "America/New_York"}``
    declares that ``index`` runs on a fixed offset (the ISO-NE loader's clock);
    without it the index's own clock is used (Tetouan, price data).
    """
    if not clock:
        return index.normalize()
    utc = (index - pd.Timedelta(hours=clock["fixed_utc_offset_hours"])).tz_localize("UTC")
    return utc.tz_convert(clock["local_tz"]).tz_localize(None).normalize()


def holiday_features(index: pd.DatetimeIndex, spec: dict | None) -> pd.DataFrame:
    """Holiday indicators of each timestamp's local calendar day (known in advance).

    ``spec`` comes from ``features.holidays`` in the configuration:
      ``{"calendar": "US"}``          US federal holidays, actual and observed
                                      dates (``is_holiday``) + bridge days: day
                                      after Thanksgiving, Dec 24, Dec 31 (``is_bridge``)
      ``{"dates": [...]}``            explicit holiday dates (e.g. Morocco 2017)
      ``{"periods": [[start, end]]}`` inclusive multi-day periods (e.g. Ramadan)
      ``{"clock": {...}}``            the index's clock (see ``_local_days``)
    The keys can be combined. ``None`` or ``{}`` returns no columns, which keeps
    v5 runs unchanged.
    """
    if not spec:
        return pd.DataFrame(index=index)
    days = _local_days(index, spec.get("clock"))
    holidays = pd.DatetimeIndex(pd.to_datetime(spec.get("dates", [])))
    bridges = None
    calendar = spec.get("calendar")
    if calendar:
        if calendar != "US":
            raise ValueError(f"Unknown holiday calendar: {calendar}")
        us, bridges = _us_holidays(days.min() - pd.Timedelta(days=1), days.max() + pd.Timedelta(days=1))
        holidays = holidays.union(us)
    out = pd.DataFrame({"is_holiday": days.isin(holidays.normalize()).astype(float)}, index=index)
    if bridges is not None:
        out["is_bridge"] = days.isin(bridges).astype(float)
    periods = spec.get("periods", [])
    if periods:
        inside = np.zeros(len(index), dtype=bool)
        for start, end in periods:
            inside |= (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))
        out["in_holiday_period"] = inside.astype(float)
    return out


def _calendar_features(index: pd.DatetimeIndex, holidays: dict | None = None) -> pd.DataFrame:
    calendar = pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * index.hour / 24),
            "hour_cos": np.cos(2 * np.pi * index.hour / 24),
            "dow_sin": np.sin(2 * np.pi * index.dayofweek / 7),
            "dow_cos": np.cos(2 * np.pi * index.dayofweek / 7),
            "is_weekend": (index.dayofweek >= 5).astype(float),
        },
        index=index,
    )
    return pd.concat([calendar, holiday_features(index, holidays)], axis=1)


def build_tabular_frame(
    hourly: pd.DataFrame,
    targets: list[str],
    weather: list[str],
    mode: FeatureMode,
    horizon_hours: int,
    lags: list[int],
    rolling_windows: list[int],
    weekly_lags: list[int] | tuple[int, ...] = DEFAULT_WEEKLY_LAGS,
    weather_path_stats: bool = False,
    holidays: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a direct t+H tabular task.

    Mode A uses target-time calendar features and observed target-time weather
    as the original study's documented weather-forecast proxy; with
    ``weather_path_stats`` it also summarises the weather path over
    [t+1, t+H] (mean, min, max), the same window the sequence models see.
    Mode B adds load lags 0..23 h and rolling means ending at t; mode B+ adds
    the weekly lags; ``calendar_history`` is B without any weather. The proxy
    is a declared experimental assumption, never a silent production claim.
    """
    if mode not in LOAD_WINDOW_HOURS:
        raise ValueError(f"Unknown feature mode: {mode}")
    use_weather = mode not in WEATHER_FREE_MODES
    target_time = hourly.index + pd.Timedelta(hours=horizon_hours)
    ahead = hourly[weather].shift(-horizon_hours)
    future_weather = ahead.add_prefix("target_weather_")
    calendar = _calendar_features(target_time, holidays)
    calendar.index = hourly.index

    blocks = [future_weather, calendar] if use_weather else [calendar]
    if weather_path_stats and use_weather:
        # value at t summarises weather over [t+1, t+H]
        window = ahead.rolling(horizon_hours, min_periods=horizon_hours)
        blocks += [window.mean().add_prefix("path_mean_"), window.min().add_prefix("path_min_"),
                   window.max().add_prefix("path_max_")]
    x = pd.concat(blocks, axis=1)

    if mode in HISTORY_MODES:
        for zone in targets:
            for lag in lags:
                x[f"{zone}_lag_{lag}h"] = hourly[zone].shift(lag)
            for window in rolling_windows:
                x[f"{zone}_rolling_mean_{window}h"] = (
                    hourly[zone].rolling(window).mean()
                )
            if mode == "weather_time_history_weekly":
                for lag in weekly_lags:
                    x[f"{zone}_weekly_lag_{lag}h"] = hourly[zone].shift(lag)
    elif mode != "weather_time":
        raise ValueError(f"Unknown feature mode: {mode}")

    y = hourly[targets].shift(-horizon_hours)
    usable = x.notna().all(axis=1) & y.notna().all(axis=1)
    return x.loc[usable], y.loc[usable]


def tabular_partitions(
    x: pd.DataFrame,
    y: pd.DataFrame,
    split: Split,
) -> dict[str, TabularPartition]:
    """Return fit partitions keyed by train/validation/test."""
    return {
        "train": TabularPartition(x.loc[split.train], y.loc[split.train]),
        "validation": TabularPartition(
            x.loc[split.validation], y.loc[split.validation]
        ),
        "test": TabularPartition(x.loc[split.test], y.loc[split.test]),
    }


def build_sequence_partitions(
    hourly: pd.DataFrame,
    targets: list[str],
    weather: list[str],
    mode: FeatureMode,
    horizon_hours: int,
    lookback_hours: int,
    split: Split,
    weekly_lags: list[int] | tuple[int, ...] = DEFAULT_WEEKLY_LAGS,
    holidays: dict | None = None,
) -> dict[str, SequencePartition]:
    """
    Create [sample, zone, lookback, feature] tensors for recurrent/Transformer models.

    Exogenous inputs are shared across zones. In Mode B each zone additionally
    receives its own consumption history, preserving the controlled
    feature-availability question without leaking the future target.
    """
    if mode not in LOAD_WINDOW_HOURS:
        raise ValueError(f"Unknown feature mode: {mode}")
    target_time = hourly.index + pd.Timedelta(hours=horizon_hours)
    calendar = _calendar_features(target_time, holidays).set_index(hourly.index)
    blocks = [calendar]
    if mode not in WEATHER_FREE_MODES:
        # Same declared target-time weather proxy used by tabular models.
        # At a final sequence step t it provides the proxy for target t+H.
        blocks.insert(0, hourly[weather].shift(-horizon_hours))
    exogenous = pd.concat(blocks, axis=1)

    exo_values = exogenous.to_numpy(dtype=np.float32)
    target_values = hourly[targets].to_numpy(dtype=np.float32)
    # Weekly-lag channels for Mode B+: at sequence step s the channel holds
    # y(s - lag). The lookback window of the earliest origins reaches before the
    # first available lag, so those samples contain NaN and are dropped below.
    weekly_values = [
        hourly[targets].shift(lag).to_numpy(dtype=np.float32) for lag in weekly_lags
    ]

    origins: list[pd.Timestamp] = []
    tensors: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for end in range(lookback_hours - 1, len(hourly) - horizon_hours):
        sequence_start = end - lookback_hours + 1
        per_zone = []

        for zone_index in range(len(targets)):
            zone_exogenous = exo_values[sequence_start : end + 1]
            if mode in HISTORY_MODES:
                history = target_values[
                    sequence_start : end + 1, zone_index : zone_index + 1
                ]
                zone_exogenous = np.concatenate(
                    [zone_exogenous, history], axis=1
                )
                if mode == "weather_time_history_weekly":
                    weekly = [
                        values[sequence_start : end + 1, zone_index : zone_index + 1]
                        for values in weekly_values
                    ]
                    zone_exogenous = np.concatenate([zone_exogenous, *weekly], axis=1)
            elif mode != "weather_time":
                raise ValueError(f"Unknown feature mode: {mode}")

            per_zone.append(zone_exogenous)

        origins.append(hourly.index[end])
        tensors.append(np.stack(per_zone))
        labels.append(target_values[end + horizon_hours])

    x = np.stack(tensors).astype(np.float32)
    y = np.stack(labels).astype(np.float32)
    index = pd.DatetimeIndex(origins)

    # A sample is usable only if every input step and every target is observed.
    # Training and validation drop incomplete samples; the test set must be
    # complete so that every model family is scored on identical origins.
    complete = ~(np.isnan(x).any(axis=(1, 2, 3)) | np.isnan(y).any(axis=1))

    partitions: dict[str, SequencePartition] = {}
    for name, partition_index in {
        "train": split.train,
        "validation": split.validation,
        "test": split.test,
    }.items():
        mask = index.isin(partition_index)
        if name == "test":
            if not complete[mask].all():
                raise ValueError(
                    f"{int((~complete[mask]).sum())} test sequences contain missing values; "
                    "increase the history before the test period or shorten the lookback"
                )
        else:
            mask &= complete
        partitions[name] = SequencePartition(
            x=x[mask], y=y[mask], index=index[mask]
        )

    return partitions


class SequenceScaler:
    """Training-only standardization for sequence tensors and multi-zone targets."""

    def __init__(self) -> None:
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

    def fit_transform(
        self, partition: SequencePartition
    ) -> SequencePartition:
        self.x_scaler.fit(
            partition.x.reshape(-1, partition.x.shape[-1])
        )
        self.y_scaler.fit(partition.y)
        return self.transform(partition)

    def transform(self, partition: SequencePartition) -> SequencePartition:
        scaled_x = self.x_scaler.transform(
            partition.x.reshape(-1, partition.x.shape[-1])
        ).reshape(partition.x.shape)

        return SequencePartition(
            x=scaled_x.astype(np.float32),
            y=self.y_scaler.transform(partition.y).astype(np.float32),
            index=partition.index,
        )

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        return self.y_scaler.inverse_transform(values)
