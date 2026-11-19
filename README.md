# Crop Yield Prediction

## Project overview

Estimate national wheat yield after March climate observations become available in Algeria, Egypt, Morocco and Tunisia. The study tests whether a climate-aware model improves annual planning over historical yield and trend references.

![National wheat yield trajectories and the withheld campaigns](reports/figures/national-yield.png)

## Data source and license

The panel joins 168 FAOSTAT national wheat observations from 1982–2023, obtained through [Our World in Data’s published wheat yield series](https://ourworldindata.org/grapher/wheat-yields), with monthly precipitation and temperature from [NASA POWER](https://power.larc.nasa.gov/docs/services/api/temporal/monthly/point/). Yields are production per harvested hectare, reported in tonnes per hectare. The exporter records FAOSTAT 2025 for the contemporary campaigns and identifies its historical sources separately. Cite FAO and Our World in Data. Apply the [FAOSTAT database terms](https://www.fao.org/contact-us/terms/db-terms-of-use/en/) and [NASA POWER citation guidance](https://power.larc.nasa.gov/docs/references/acknowledgement/). The [data manifest](data/source-manifest.json) records each URL, query and SHA-256.

POWER precipitation is a monthly mean rate multiplied by the number of days. A grid point represents each national crop region. This approximates regional climate and leaves regional differences in irrigation and planted area unresolved.

## Methodology and exploratory analysis

The pipeline verifies the source files, constructs a country-year panel and derives October–March climate features and historical yield references. Yield predictors use years through harvest year minus two. The fixed phase split uses 1982–2013 for fitting, 2014–2018 for model selection and interval calibration, and 2019–2023 as a final holdout. All test models score the same 20 rows. The history-only Ridge model tests whether climate features add value within a fixed model family.

| Model | Holdout MAE (t/ha) |
|---|---:|
| Five-year historical median | 0.336 |
| Ridge with yield history | 0.376 |
| Ridge with history and climate | 0.354 |
| Histogram boosting with history and climate | 0.258 |

Boosting won the calibration comparison and covered 18 of 20 held-out outcomes within its residual band. The Morocco MAE fell from 0.621 to 0.459 t/ha. In Egypt the historical median narrowly beat boosted climate, 0.218 versus 0.235 t/ha. The small and temporally dependent sample limits interpretation of interval coverage.

## Visualizations

- [Seasonal precipitation](reports/figures/seasonal-precipitation.png) shows the large variation between site proxies.
- [Country-level errors](reports/figures/holdout-errors.png) show where climate features help.
- [Calibration bands](reports/figures/forecast-bands.png) compare withheld forecasts against FAOSTAT observations.
- [Signed residuals](reports/figures/forecast-residuals.png) expose under- and over-prediction.
- [Rainfall and yield diagnostics](reports/figures/rainfall-yield-diagnostics.png) show training-period departures from historical references without asserting causation.

## Installation and reproducibility

~~~powershell
python -m pip install -r requirements.txt
python acquire.py
python study.py
python -m pytest -q
python project_dashboard.py
~~~

Open [dashboard.html](dashboard.html) for country and metric filters and a CSV export. The [executed notebook](notebooks/analysis.ipynb) uses the same model code. [Metrics](reports/metrics.json) report interval widths and country-level coverage inputs.

Upcoming extensions include harvest-area-weighted climate grids and as-of archives for changes in historical yield records.

<!-- VERIFIED-FIGURE-GALLERY -->

## Figure gallery

![Forecast bands](reports/figures/forecast-bands.png)

![Forecast residuals](reports/figures/forecast-residuals.png)

![Holdout errors](reports/figures/holdout-errors.png)

![National yield](reports/figures/national-yield.png)

![Rainfall yield diagnostics](reports/figures/rainfall-yield-diagnostics.png)

![Seasonal precipitation](reports/figures/seasonal-precipitation.png)

![Dashboard in Microsoft Edge](reports/figures/dashboard.png)
