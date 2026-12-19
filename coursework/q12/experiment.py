"""Questions 1 and 2. Keep the upstream pipeline, time grid and scoring intact."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

BASE = Path(__file__).resolve().parents[1]
UP = BASE.parent / "packages" / "energy-expert"
RESULTS = BASE / "results" / "pvod"
RAW = RESULTS / "official"
CSV = UP / "dataset/PVOD/station00.csv"
sys.path[:0] = [str(UP), str(UP / "examples")]
from pvod_split_pipeline import load_station
from eneygyexpert.data import ForecastData, KEY_COLUMNS
from eneygyexpert.window_models import ModelCapabilities
from eneygyexpert.pipeline import train_validation_test

FEATURES = ("nwp_globalirrad", "nwp_directirrad", "nwp_temperature", "nwp_humidity")
METHODS = ["SeasonalNaive", "AutoRidge", "WeightedEnsemble", "NWP-ET"]
KEYS = ["origin", "ds", "lead"]


class WeatherModel:
    """Fixed settings. The framework refits once at the start of each phase."""
    alias = "NWP-ET"
    capabilities = ModelCapabilities(
        uses_future_covariates=True, requires_future_covariates_in_history=True,
        required_future_covariate_cols=FEATURES, update_mode="frozen",
    )

    def fit_frozen(self, window, freq):
        fitted = WeatherModel()
        fitted.model = ExtraTreesRegressor(n_estimators=160, min_samples_leaf=12,
                                           random_state=42, n_jobs=1)
        fitted.model.fit(window.history[list(FEATURES)], window.history.y)
        return fitted

    def forecast(self, window, freq):
        f = window.future_covariates
        assert window.actuals.empty
        result = f[list(KEY_COLUMNS)].copy().reset_index(drop=True)
        result[self.alias] = self.model.predict(f[list(FEATURES)])
        return result


def official():
    cmd = [sys.executable, "examples/pvod_models_pipeline.py", "dataset/PVOD/station00.csv",
           "--models", "SeasonalNaive", "AutoRidge", "--h", "96", "--step", "96",
           "--season-length", "96", "--num-samples", "3", "--top-k", "2",
           "--plot", "--output", str(RAW)]
    env = dict(os.environ, PYTHONPATH=str(UP), PYTHONUTF8="1")
    subprocess.run(cmd, cwd=UP, env=env, check=True)


def weather(frame):
    frame = frame.assign(unique_id="PVOD")
    data = ForecastData(frame, "15min", historical_covariate_cols=FEATURES,
                        future_covariate_cols=FEATURES,
                        future_covariates=frame[[*KEY_COLUMNS, *FEATURES]])
    # The fixed third model is scored separately so it cannot change the original top-2.
    result = train_validation_test(data, [WeatherModel()], h=96, step_size=96,
                                   seasonality=96)
    result.leaderboard.to_csv(RESULTS / "weather_validation.csv", index=False)
    return result.test.forecasts


def aligned(raw, et, frame):
    base = raw[raw.model == METHODS[0]][KEYS + ["y"]].copy()
    for model in METHODS:
        source = et if model == WeatherModel.alias else raw[raw.model == model]
        part = source[KEYS + ["y", "y_pred"]].rename(columns={"y_pred": model})
        base = base.merge(part, on=KEYS + ["y"], how="inner", validate="one_to_one")
    assert len(base) == 32 * 96 and base.groupby("origin").size().eq(96).all()
    assert np.isfinite(base[METHODS]).all().all()
    return attach_weather(base, frame)


def attach_weather(points, frame):
    meteo = frame[["ds", "nwp_globalirrad", "lmd_totalirrad"]].copy()
    meteo["previous_lmd"] = meteo.lmd_totalirrad.shift(96)
    out = points.merge(meteo, on="ds", validate="one_to_one")
    # Only NWP and the previous day's observation determine the scenario.
    assert (out.ds - pd.Timedelta(days=1) <= out.origin).all()
    out["change"] = (out.nwp_globalirrad - out.previous_lmd).abs()
    return out


def scores(group):
    rows = []
    for model in METHODS:
        error = group[model] - group.y
        rows.append(dict(model=model, windows=group.origin.nunique(), points=len(group),
                         mae=error.abs().mean(), rmse=np.sqrt((error**2).mean()),
                         bias=error.mean()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-official", action="store_true",
                        help="Use existing original reports under results/pvod/official")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.reuse_official:
        official()
    frame = load_station(CSV)
    assert len(frame) == 15802 and frame.ds.is_unique
    dates = ["origin", "ds"]
    valid = pd.read_csv(RAW / "validation_SeasonalNaive.csv", parse_dates=dates)
    cutoff = attach_weather(valid, frame).groupby("origin").change.mean().median()
    raw = pd.read_csv(RAW / "test_comparison_forecasts.csv", parse_dates=dates)
    data = aligned(raw, weather(frame), frame)
    data["scenario"] = np.where(data.groupby("origin").change.transform("mean")
                                <= cutoff, "small", "large")
    data.to_csv(RESULTS / "points.csv", index=False)
    rows = [scores(data).assign(scenario="all")]
    for label, g in data.groupby("scenario"):
        rows.append(scores(g).assign(scenario=label))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(RESULTS / "scenarios.csv", index=False)
    windows = []
    for origin, g in data.groupby("origin"):
        windows.append(dict(origin=origin, scenario=g.scenario.iat[0], change=g.change.mean(),
                            threshold=cutoff, nwp_mae=(g.nwp_globalirrad-g.lmd_totalirrad).abs().mean(),
                            **scores(g).set_index("model").mae.to_dict()))
    daily = pd.DataFrame(windows)
    daily["mean_mae"] = daily[METHODS].mean(axis=1)
    daily.to_csv(RESULTS / "windows.csv", index=False)
    print("Threshold:", cutoff)
    print(table.to_string(index=False))
    print("Largest mean MAE:", daily.loc[daily.mean_mae.idxmax()].to_dict())


if __name__ == "__main__":
    main()
