#!/bin/bash
# v6 confirmatory holdout on 2026 (PROTOCOL.md, Freeze record). Run only from the
# tag v6.0-protocol or a later commit that changes nothing but the post-tag fields
# named there. Steps in order; each is safe to re-run (finished folds are skipped).
#
#   bash scripts/run_holdout_2026.sh data      # download 2026 SMD, check months, fetch lead-2 forecasts
#   bash scripts/run_holdout_2026.sh load      # gradient boosting, LSTM, Chronos-2, TimesFM-2.5
#   bash scripts/run_holdout_2026.sh price     # LEAR, LEAR ensemble, Chronos-2 (observed and lead-2)
#   bash scripts/run_holdout_2026.sh evaluate  # H6', break-even cells, price gaps
set -e
cd "$(dirname "$0")/.."
export OPEN_FORECAST_DEVICE=${OPEN_FORECAST_DEVICE:-cpu}
CLI="python -u -m open_forecast.cli"
WX=data/raw/isone
HX=$WX/holdout2026
OUT=results/v6/holdout2026
SMD="$WX/2023_smd_hourly.xlsx $WX/2024_smd_hourly.xlsx $WX/2025_smd_hourly.xlsx $WX/2026_smd_hourly.xlsx"
VARIANTS="lead2=$HX/weather_forecasts_previous_day2.csv"
HISTORIES="730 365 182 91 30 14"

case "$1" in
lstm-observed)   # before the forecasts exist: train and save the LSTMs (PROTOCOL, deviation 1)
  for h in $HISTORIES; do
    $CLI rolling --config configs/isone_holdout2026_lstm.yaml --history-days $h --seeds 42 \
      --models lstm --modes weather_time_history --output $OUT/h${h}_train-observed/lstm
  done
  ;;
lstm-rescore)    # after the forecasts exist: re-open each fold and score lead 2 with the saved models
  for d in $OUT/h*_train-observed/lstm/seed_*/fold_*; do
    [ -f $d/model_lstm_weather_time_history.pt ] && ! zgrep -q "lstm@lead2" $d/test_predictions.csv.gz && rm -f $d/metrics.csv
  done
  ;;
data)
  [ -f $WX/2026_smd_hourly.xlsx ] || curl -fsSL -o $WX/2026_smd_hourly.xlsx \
    https://www.iso-ne.com/static-assets/documents/100032/2026_smd_hourly.xlsx
  sha256sum $WX/2026_smd_hourly.xlsx
  python analysis/holdout_months.py $WX/2026_smd_hourly.xlsx --out $OUT/months.json
  # 2026 only (the 2023-2025 lead-2 archive is already in $WX), then spliced after it;
  # the overlapping December 2025 matched the archive exactly (749 hours, max difference 0.0)
  python scripts/fetch_weather_forecasts.py --lead 2 --start 2025-12-01 --end 2026-12-01 \
    --system-weights-from $WX/2023_smd_hourly.xlsx $WX/2024_smd_hourly.xlsx --out /tmp/wx26
  python - <<'PY'
import pandas as pd
for name in ["weather_forecasts_previous_day2.csv", "weather_forecasts_system_previous_day2.csv"]:
    old = pd.read_csv(f"data/raw/isone/{name}", parse_dates=["ts"])
    new = pd.read_csv(f"/tmp/wx26/{name}", parse_dates=["ts"])
    pd.concat([old[old.ts < new.ts.min()], new]).sort_values("ts").to_csv(f"data/raw/isone/holdout2026/{name}", index=False)
PY
  ;;
load)
  for h in $HISTORIES; do
    for arm in observed forecast; do
      extra=""
      [ "$arm" = forecast ] && extra="--train-weather $HX/weather_forecasts_previous_day2.csv"
      $CLI rolling --config configs/isone_holdout2026.yaml --history-days $h $extra \
        --models hist_gradient_boosting --modes weather_time_history calendar_history \
        --test-weather-variants $VARIANTS --output $OUT/h${h}_train-${arm}/trees
    done
    $CLI rolling --config configs/isone_holdout2026_lstm.yaml --history-days $h --seeds 42 \
      --models lstm --modes weather_time_history \
      --test-weather-variants $VARIANTS --output $OUT/h${h}_train-observed/lstm
  done
  for h in 730 14; do     # zero-shot context is min(512 h, history): 730 covers 30-730 days
    $CLI rolling --config configs/isone_holdout2026_fm.yaml --history-days $h \
      --models chronos2 chronos_bolt_small timesfm25 --modes weather_time_history_weekly \
      --test-weather-variants $VARIANTS --output $OUT/fm_h$h
  done
  ;;
price)
  $CLI price --config configs/isone_price_holdout2026_observed.yaml --output $OUT/price_observed \
    --models naive lear lear_ensemble chronos2
  $CLI price --config configs/isone_price_holdout2026.yaml --output $OUT/price_forecastweather \
    --models naive lear lear_ensemble chronos2
  ;;
evaluate)
  python analysis/weather_error.py --smd $SMD --forecasts $VARIANTS \
    --config configs/isone_holdout2026.yaml --out $OUT/weather_error
  python analysis/rule_manifest.py --root $OUT --out $OUT/rule
  python analysis/build_factorial_manifest.py --factorial $OUT --weather-mae $OUT/weather_error/weather_mae.csv \
    --trained hist_gradient_boosting --references hist_gradient_boosting:calendar_history --out $OUT/manifest_hgb.csv
  python analysis/build_factorial_manifest.py --factorial $OUT --weather-mae $OUT/weather_error/weather_mae.csv \
    --trained lstm --out $OUT/manifest_lstm.csv
  for fam in hgb lstm; do
    cfg=configs/isone_holdout2026.yaml; [ $fam = lstm ] && cfg=configs/isone_holdout2026_lstm.yaml
    python analysis/switch_rule.py $OUT/rule/manifest_$fam.csv --config $cfg \
      --forecast-weather $HX/weather_forecasts_previous_day2.csv --smd $SMD \
      --out $OUT/rule/rule_$fam.csv
  done
  python analysis/breakeven.py $OUT/manifest_hgb.csv --origin-hours 9 21 --out $OUT/analysis_hgb
  python analysis/breakeven.py $OUT/manifest_lstm.csv --origin-hours 9 21 --out $OUT/analysis_lstm
  for arm in observed forecastweather; do
    python analysis/price_decomposition.py $OUT/price_$arm --isone-smd $SMD
  done
  ;;
*)
  echo "usage: $0 data|load|price|evaluate"; exit 1 ;;
esac
