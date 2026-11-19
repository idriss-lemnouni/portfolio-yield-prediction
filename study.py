"""Forecast national wheat yield at a fixed March cutoff with temporal holdouts."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from acquire import RAW, ROOT, SITES


REPORT = ROOT / "reports"
YIELD = "yield_t_ha"
RAINFALL = ["autumn_rain_mm", "winter_rain_mm", "march_rain_mm"]
CLIMATE = [*RAINFALL, "winter_temp_c", "march_temp_c"]
HISTORY = ["year", "lag2_t_ha", "history5_t_ha"]


def rainfall(parameters, months):
    days = pd.PeriodIndex(months, freq="M").days_in_month
    return float(sum(parameters[m] * n for m, n in zip(months, days, strict=True)))


def data_panel():
    source = pd.read_csv(RAW / "wheat.csv")
    features = [column for column in source if column not in ("Entity", "Code", "Year")]
    if len(features) != 1:
        raise ValueError("Unexpected wheat yield schema.")
    source = source.rename(columns={"Entity": "country", "Year": "year", features[0]: YIELD})
    records = []
    for site in SITES:
        climate_file = json.loads((RAW / f"{site.lower()}.json").read_text(encoding="utf-8"))
        weather = climate_file["properties"]["parameter"]
        unit = climate_file["parameters"]["PRECTOTCORR"]["units"]
        if unit != "mm/day":
            raise ValueError(f"Unexpected precipitation units: {unit}")
        wheat = source[source.country.eq(site)].set_index("year")[YIELD]
        if not wheat.index.is_unique:
            raise ValueError(f"Duplicate wheat yield year for {site}")
        for year in range(1982, 2024):
            autumn = [f"{year-1}{month:02d}" for month in (10, 11, 12)]
            winter = [f"{year}{month:02d}" for month in (1, 2)]
            march = f"{year}03"
            months = [*autumn, *winter, march]
            if any(weather[p].get(month, -999) <= -900 for p in weather for month in months):
                raise ValueError(f"Incomplete climate observations for {site}, {year}")
            rain = weather["PRECTOTCORR"]
            temperature = weather["T2M"]
            years = range(year - 6, year - 1)
            history = wheat.reindex(years)
            row = {
                "country": site, "year": year, YIELD: wheat.get(year),
                "lag2_t_ha": wheat.get(year - 2), "history5_t_ha": history.median(),
                "autumn_rain_mm": rainfall(rain, autumn), "winter_rain_mm": rainfall(rain, winter),
                "march_rain_mm": rainfall(rain, [march]),
                "winter_temp_c": float(np.mean([temperature[m] for m in winter])),
                "march_temp_c": temperature[march],
            }
            if history.isna().any() or any(pd.isna(value) for value in row.values()):
                raise ValueError(f"Incomplete yield history for {site}, {year}")
            records.append(row)
    return pd.DataFrame(records).sort_values(["year", "country"], ignore_index=True)


def initialize(features, model):
    transform = ColumnTransformer([
        ("region", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["country"]),
        ("values", StandardScaler(), features),
    ])
    return make_pipeline(transform, model)


def forecast(panel):
    train, calibration, test = [
        panel[selector].copy() for selector in [
            panel.year.le(2013), panel.year.between(2014, 2018), panel.year.ge(2019),
        ]
    ]
    candidates = {
        "History median": None,
        "Ridge history": initialize(HISTORY, Ridge(alpha=8)),
        "Ridge climate": initialize(HISTORY + CLIMATE, Ridge(alpha=8)),
        "Boosted climate": initialize(HISTORY + CLIMATE, HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=8, min_samples_leaf=12, l2_regularization=3, random_state=4,
        )),
    }
    for name, fitted in candidates.items():
        if fitted is None:
            calibration[name] = calibration.history5_t_ha
            test[name] = test.history5_t_ha
            continue
        fitted.fit(train, train[YIELD])
        for subset in (calibration, test):
            subset[name] = fitted.predict(subset).clip(min=0)
    chosen = min(candidates, key=lambda name: (calibration[name] - calibration[YIELD]).abs().mean())
    residual = (calibration[chosen] - calibration[YIELD]).abs()
    # Small calibration sets require a finite-sample rank and still face time shift.
    radius = float(np.sort(residual)[min(len(residual), int(np.ceil(.90 * (len(residual) + 1)))) - 1])
    test["prediction"] = test[chosen]
    test["low"] = (test.prediction - radius).clip(lower=0)
    test["high"] = test.prediction + radius
    test["residual"] = test[YIELD] - test.prediction
    scores = [{"country": country, "model": name,
               "mae_t_ha": float((part[YIELD] - part[name]).abs().mean()), "n": len(part)}
              for name in candidates for country, part in [("Pooled", test), *test.groupby("country")]]
    return test, {
        "selected": chosen, "sizes": [len(train), len(calibration), len(test)], "scores": scores,
        "calibration_mae": {name: float((calibration[name] - calibration[YIELD]).abs().mean()) for name in candidates},
        "calibration_radius_t_ha": radius, "empirical_coverage": float(test[YIELD].between(test.low, test.high).mean()),
    }


def plot(panel, test, report):
    folder = REPORT / "figures"
    folder.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.text(.02, .02, "Sources: FAOSTAT via Our World in Data; NASA POWER monthly point climate", fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, .98))
        fig.savefig(folder / f"{name}.png", dpi=155, facecolor="#f8faf8")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, part in panel.groupby("country"):
        ax.plot(part.year, part[YIELD], label=name)
    ax.axvspan(2018.5, 2023, color="#cfeadd", alpha=.6)
    ax.set(title="Wheat yield trajectories and the withheld period", xlabel="Harvest year", ylabel="Wheat yield (t/ha)")
    ax.legend()
    save(fig, "national-yield")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for ax, (name, part) in zip(axes.flat, panel.groupby("country"), strict=True):
        ax.plot(part.year, part[RAINFALL].sum(axis=1), color="#237976")
        ax.set(title=name, ylabel="Oct–Mar rain (mm)", xlabel="Harvest year")
    fig.suptitle("Seasonal precipitation from one representative POWER grid point")
    save(fig, "seasonal-precipitation")

    fig, ax = plt.subplots(figsize=(8.5, 5))
    scores = pd.DataFrame(report["scores"])
    scores[scores.country.ne("Pooled")].pivot(index="country", columns="model", values="mae_t_ha").plot.bar(ax=ax)
    ax.set(title="Wheat yield error by country on the 2019–2023 holdout", ylabel="MAE (t/ha)", xlabel="")
    ax.tick_params(axis="x", rotation=0)
    save(fig, "holdout-errors")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for ax, (name, part) in zip(axes.flat, test.groupby("country"), strict=True):
        ax.fill_between(part.year, part.low, part.high, color="#c0dccb", alpha=.7)
        ax.plot(part.year, part.prediction, color="#176c60", label="Forecast")
        ax.plot(part.year, part[YIELD], "o-", color="#374455", label="Observed")
        ax.set(title=name, ylabel="Yield (t/ha)", xlabel="Harvest year")
    axes[0, 0].legend(loc="best")
    fig.suptitle(f"Out-of-time forecasts with calibrated residual bands · {report['selected']}")
    save(fig, "forecast-bands")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axhline(0, color="#546768")
    for name, part in test.groupby("country"):
        ax.scatter(part.year, part.residual, label=name)
    ax.set(title="Signed forecast errors over the withheld campaigns", xlabel="Harvest year", ylabel="Observed − forecast (t/ha)")
    ax.legend()
    save(fig, "forecast-residuals")

    fig, ax = plt.subplots(figsize=(8, 4.7))
    early = panel[panel.year.le(2013)].copy()
    early["delta_yield"] = early[YIELD] - early.history5_t_ha
    for name, part in early.groupby("country"):
        rainfall_anomaly = part[RAINFALL].sum(axis=1)
        ax.scatter(rainfall_anomaly - rainfall_anomaly.mean(), part.delta_yield, label=name, alpha=.65, s=22)
    ax.set(title="Training-period departures from rain and yield reference levels",
           xlabel="Oct–Mar rain minus country mean (mm)", ylabel="Yield minus prior historical median (t/ha)")
    ax.legend()
    save(fig, "rainfall-yield-diagnostics")


def run():
    start = perf_counter()
    panel = data_panel()
    print(f"Validated and loaded panel in {perf_counter() - start:.3f} seconds.", flush=True)
    test, scores = forecast(panel)
    REPORT.mkdir(exist_ok=True)
    plot(panel, test, scores)
    panel.to_csv(REPORT / "panel.csv", index=False, float_format="%.5f")
    test.to_csv(REPORT / "forecasts.csv", index=False, float_format="%.5f")
    (REPORT / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
