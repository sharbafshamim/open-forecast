# Related-work notes (v6)

Closest prior work to the seasonal-coverage claim (addendum A1):

* **Zhong, Calautit & Wu (2023), Energy 282:128180, doi:10.1016/j.energy.2023.128180.** HVAC fault
  detection (classification). Fixed-size training sets: one season vs two half-seasons vs four
  quarter-seasons; finds that seasonal coverage matters more than per-season data volume. Same idea in
  a different task; no forecasting, no recency control, no foundation models. Must be cited as the
  precedent for "coverage over volume".
* **Gao et al. (2023), Comput. Electron. Agric. 210:107927.** Training-sample selection for crop
  classification across years: size, class proportions, between-year transfer. Adjacent (sample
  composition), not seasonal coverage in forecasting.
* Cropland mapping with yearly / seasonal / monthly training sets (Landsat, Egypt, Ethiopia, South
  Africa): month-matched training gives only ~2% more accuracy. Contrasting result in classification.
* **Tan Jerome & Simon (2026), arXiv 2607.04919.** Break-even of zero-shot foundation models vs trained
  models by training-set size (most recent fraction); rule n<700 and seasonality -> zero-shot. No
  seasonal coverage, weather, or combination.

Not relevant to the claims: Kramar & Alchakov (2023, Algorithms; 15-17 day histories, wastewater),
Kafy et al. (2022, Build. Environ.; land-use / urban heat), Yang et al. (2024, foundation models and
visualization), Yang et al. (2023, foundation models for decision making), Yuan (2023, ICML, category
theory of foundation models).
