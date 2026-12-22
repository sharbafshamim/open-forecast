#!/bin/bash
# v6 study (PROTOCOL.md). Run the steps in order; each is safe to re-run
# (finished folds and cached price forecasts are skipped).
#
#   pip install -e ".[all]"
#   bash scripts/reproduce_v6.sh phase0      # archive coverage, forecasts, reference run
#   bash scripts/reproduce_v6.sh price       # Experiment B
#   bash scripts/reproduce_v6.sh pilot       # time one window before the full factorial
#   bash scripts/reproduce_v6.sh factorial   # Experiment A (set short_history_epochs first)
#   bash scripts/reproduce_v6.sh analysis    # decomposition, break-even, RQ5 fit
set -e
cd "$(dirname "$0")/.."
export OPEN_FORECAST_DEVICE=${OPEN_FORECAST_DEVICE:-cpu}
CLI="python -u -m open_forecast.cli"
WX=data/raw/isone
SMD="$WX/2023_smd_hourly.xlsx $WX/2024_smd_hourly.xlsx"
VARIANTS="lead0=$WX/weather_forecasts_previous_day0.csv lead1=$WX/weather_forecasts_previous_day1.csv \
lead2=$WX/weather_forecasts_previous_day2.csv lead3=$WX/weather_forecasts_previous_day3.csv"
HISTORIES="730 365 182 91 30 14"     # long histories first: the 730-day LSTM runs fix short_history_epochs

case "$1" in
phase0)
  # 1. archive coverage: decides D1 (can models be trained on forecast weather?)
  python scripts/fetch_weather_forecasts.py --coverage
  # 2. forecasts for every lead; hours outside the archive stay empty
  for lead in 0 1 2 3; do
    python scripts/fetch_weather_forecasts.py --lead $lead --start 2023-01-01 --end 2025-12-31 \
      --system-weights-from $SMD
  done
  # 3. how wrong is each test weather over the scored hours (station mismatch = lead 0)
  python analysis/weather_error.py --smd $SMD $WX/2025_smd_hourly.xlsx \
    --forecasts $VARIANTS \
    --system-forecasts lead2=$WX/weather_forecasts_system_previous_day2.csv \
    --config configs/isone_factorial.yaml --out results/v6/weather_error
  python analysis/weather_error.py --smd $SMD $WX/2025_smd_hourly.xlsx --forecasts $VARIANTS \
    --config configs/isone_rolling_v6.yaml --out results/v6/weather_error_reference
  # 4. reference run: every v5 model and set, with holidays, scored under observed
  #    weather and lead-2 forecasts from the same fit (replaces Table 3 and its last column)
  $CLI rolling --config configs/isone_rolling_v6.yaml \
    --models persistence seasonal_naive random_forest extra_trees hist_gradient_boosting \
    --modes weather_time weather_time_history weather_time_history_weekly \
    --test-weather-variants lead2=$WX/weather_forecasts_previous_day2.csv \
    --output results/v6/isone_reference/trees
  for m in lstm cross_attention_transformer patchtst; do
    $CLI rolling --config configs/isone_rolling_v6.yaml --models $m \
      --modes weather_time weather_time_history weather_time_history_weekly \
      --test-weather-variants lead2=$WX/weather_forecasts_previous_day2.csv \
      --output results/v6/isone_reference/$m
  done
  $CLI rolling --config configs/isone_rolling_v6.yaml --models chronos_bolt_small chronos2 \
    --modes weather_time_history_weekly \
    --test-weather-variants lead2=$WX/weather_forecasts_previous_day2.csv \
    --output results/v6/isone_reference/foundation
  ;;
price)
  for arm in observed forecastweather; do
    cfg=configs/isone_price_v6.yaml
    [ "$arm" = observed ] && cfg=configs/isone_price_v6_observed.yaml
    $CLI price --config $cfg --output results/v6/price_isone_$arm \
      --models naive lear lear_ensemble hist_gradient_boosting extra_trees chronos_bolt_small chronos2
    python analysis/price_ensemble.py results/v6/price_isone_$arm
  done
  $CLI price --config configs/isone_price_v6_longctx.yaml --output results/v6/price_isone_longctx \
    --models chronos2 --information-sets price_exogenous
  ;;
pilot)
  time $CLI rolling --config configs/isone_factorial.yaml --history-days 730 \
    --models hist_gradient_boosting lstm chronos2 --modes weather_time_history weather_time_history_weekly \
    --test-weather-variants $VARIANTS --output results/v6/pilot
  ;;
factorial)
  for h in $HISTORIES; do
    for arm in observed forecast; do
      extra=""
      [ "$arm" = forecast ] && extra="--train-weather $WX/weather_forecasts_previous_day2.csv"
      out=results/v6/factorial/h${h}_train-${arm}
      $CLI rolling --config configs/isone_factorial.yaml --history-days $h $extra \
        --models hist_gradient_boosting --modes weather_time_history calendar_history \
        --test-weather-variants $VARIANTS --output $out/trees
      $CLI rolling --config configs/isone_factorial.yaml --history-days $h $extra --seeds 42 43 44 \
        --models lstm --modes weather_time_history \
        --test-weather-variants $VARIANTS --output $out/lstm
      if [ "$arm" = observed ]; then     # zero-shot models do not train: one arm is enough
        $CLI rolling --config configs/isone_factorial.yaml --history-days $h \
          --models chronos2 chronos_bolt_small persistence --modes weather_time_history_weekly weather_time_history \
          --test-weather-variants $VARIANTS --output $out/foundation
      fi
    done
  done
  ;;
analysis)
  for arm in observed forecastweather; do
    python analysis/price_decomposition.py results/v6/price_isone_$arm --isone-smd $SMD
  done
  echo "write results/v6/factorial/manifest.csv (columns in analysis/breakeven.py), then:"
  echo "python analysis/breakeven.py results/v6/factorial/manifest.csv --out results/v6/factorial/analysis"
  ;;
*)
  echo "usage: $0 phase0|price|pilot|factorial|analysis"; exit 1 ;;
esac
