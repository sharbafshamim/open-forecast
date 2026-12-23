# Archived GFS weather forecasts for ISO-NE (2023-2025)

Hourly dry-bulb temperature and dew point forecasts for the eight ISO-NE load zones (and the
load-weighted system series), as issued 0-3 days before each valid hour ("previous_dayN" = lead N).
Fetched with `scripts/fetch_weather_forecasts.py` from the Open-Meteo previous-runs API
(GFS seamless), weather data by [Open-Meteo.com](https://open-meteo.com/) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

They are committed because the API's daily request limit makes them slow to rebuild. To use them,
copy them to `data/raw/isone/` (the path the configs expect). `SHA256SUMS` lists their checksums.
The 2026 forecasts used by the holdout are added after they are fetched.
