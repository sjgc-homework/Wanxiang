"""Development, later rolling checks and the identical 12 official local examples."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import baseline
import solution

OUT = Path(__file__).resolve().parents[1] / "results" / "sim"
N = 96
INPUTS = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
BANDS = [(.065, .50, .14, .055), solution.BANDWIDTH, (.08, .75, .15, .05),
         (.05, .50, .07, .035), (.06, .50, 3., 3.), (.10, .45, .25, .10),
         (.04, .75, .08, .04), (.035, .85, .14, .055), (.02, .80, .11, .045),
         (.02, .90, .14, .10)]
# First compare the history weights with the initial bandwidth. Then fix 0.8.
DEV = {f"history_{w}": dict(history_weight=w, bandwidth=BANDS[0])
       for w in (0., .5, .8, 1.)}
DEV.update({f"band_{i}": dict(bandwidth=b) for i, b in enumerate(BANDS)})
ABLATIONS = {"no_transition": dict(history_weight=0.),
             "no_shape": dict(use_shape=False), "no_calibration": dict(use_calibration=False)}
METHODS = ["SeasonalNaive", "Ridge", *ABLATIONS, "proposed"]


def cases(data, start, stop, stride):
    for site, df in data.groupby("site"):
        for i in range(start + stride - 1, stop, stride):
            hist = df.iloc[(i-7)*N:i*N].copy()
            day = df.iloc[i*N:(i+1)*N].copy()
            assert len(hist) == 672 and len(day) == 96
            yield site, hist, day[INPUTS].copy(), day


def daily_indices(models, site, history, forecast, truth, public):
    """Post-forecast diagnostics. Observations on the target date only label groups."""
    stations, pool = models
    local = stations[site]
    ref = local["ref"]
    length, _ = solution._sun(solution._days(history.iloc[-N:], "nwp_ghi"))
    previous = history.lmd_ghi.iloc[-N:].sum() / (ref * solution._scale(length[0]))
    energy, _, features = solution._features(solution._days(forecast, "nwp_ghi"),
                                            solution._days(forecast, "nwp_temp"), ref)
    observed = truth.lmd_ghi.sum() / energy[0]
    start, end = np.digitize([previous, observed], solution.CUTS)
    label = "unchanged" if end == start else ("rise" if end > start else "fall")
    values = dict(previous_k=previous, observed_k=observed, change=label)
    if public:
        values["forecast_k"] = features[0, 0]
        for name, weight in [("no_transition_k", 0.), ("proposed_k", .8)]:
            values[name] = solution._estimate_k(local, pool, features[0], start, weight,
                                                solution.BANDWIDTH)
    return values


def stage(data, start, stop, stride, phase):
    cutoff = data.time.min() + pd.Timedelta(days=start)
    train = data.loc[data.time < cutoff]
    models = solution.fit(train)
    ref = baseline.fit(train)
    if phase == "public":
        pars = {s: {k: np.asarray(m[k]).tolist()
                    for k in ("transition", "prior", "ref", "blend", "beta")}
                for s, m in models[0].items()}
        (OUT / "parameters.json").write_text(json.dumps(pars, indent=2), encoding="utf-8")
    rows, samples = [], []
    for site, h, f, truth in cases(data, start, stop, stride):
        if phase == "development":
            forecasts = {k: solution.variant(models, h, f, **kw) for k, kw in DEV.items()}
        else:
            forecasts = {"SeasonalNaive": h.power_mw.to_numpy()[-N:],
                         "Ridge": baseline.predict(ref, h, f)}
            forecasts.update({k: solution.variant(models, h, f, **kw)
                              for k, kw in ABLATIONS.items()})
            forecasts["proposed"] = solution.predict(models, h, f)
        # True power is used for scoring only.
        capacity = f.capacity_mw.to_numpy()
        obs = truth.power_mw.to_numpy()
        row = dict(phase=phase, fit_end=train.time.max().date(), site=site,
                   day=f.time.iat[0].date())
        for name, pred in forecasts.items():
            assert pred.shape == (96,) and np.isfinite(pred).all()
            if name == "proposed":
                assert (pred >= 0).all() and (pred <= capacity).all()
            row[name] = 100 * np.mean(abs(pred - obs) / capacity)
        if phase != "development":
            row.update(daily_indices(models, site, h, f, truth, phase == "public"))
        rows.append(row)
        if phase == "public":
            samples.append(truth.assign(**forecasts))
    return pd.DataFrame(rows), samples


def summarize(df):
    rows = df.groupby("site")[METHODS].mean()
    rows.loc["mean"] = rows.mean()
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(Path(__file__).with_name("train.csv"), parse_dates=["time"])
    assert not data.isna().any().any() and len(data) == 3*365*N
    for _, df in data.groupby("site"):
        assert df.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
        assert df.capacity_mw.nunique() == 1
    development = pd.concat([stage(data, n, n+32, 1, "development")[0]
                             for n in (93, 125, 157)], ignore_index=True)
    stats = development.groupby("site")[list(DEV)].mean().mean()
    pd.DataFrame([dict(candidate=k, **DEV[k], nmae=v) for k, v in stats.items()]).to_csv(
        OUT / "development.csv", index=False)

    rolling = pd.concat([stage(data, n, n+48, 1, "rolling")[0]
                         for n in (189, 237, 285)], ignore_index=True)
    public, samples = stage(data, 333, 365, 8, "public")
    pd.concat(samples).to_csv(OUT / "public_points.csv", index=False)
    assert len(rolling) == 432 and len(public) == 12
    detail = public[["day", "previous_k", "forecast_k", "observed_k",
                     "no_transition_k", "proposed_k"]].copy()
    detail.insert(0, "case_id", public.site + (public.groupby("site").cumcount() + 1)
                  .astype(str).str.zfill(2))
    detail.to_csv(OUT / "daily_indices.csv", index=False)
    columns = ["phase", "fit_end", "site", "day", *METHODS, "previous_k", "observed_k", "change"]
    pd.concat([rolling[columns], public[columns]]).to_csv(OUT / "cases.csv", index=False)
    state = rolling.groupby("change").agg(cases=("site", "size"),
                                          no_transition=("no_transition", "mean"),
                                          proposed=("proposed", "mean"))
    state["difference_pp"] = state.proposed - state.no_transition
    state.to_csv(OUT / "by_transition.csv")
    # The last day per eight-day block mimics the disjoint input windows.
    sparse = rolling.groupby(["fit_end", "site"]).cumcount() % 8 == 7
    summaries = []
    for name, frame in [("rolling", rolling), ("disjoint", rolling[sparse]),
                        ("public", public)]:
        summary = summarize(frame)
        summaries.append(summary.assign(phase=name, cases=len(frame)))
        print(name, len(frame), "\n", summary.round(5).to_string())
        print("Days ahead of Ridge:", (frame.proposed < frame.Ridge).sum())
    pd.concat(summaries).to_csv(OUT / "summary.csv")
    rolling.groupby("fit_end")[METHODS].mean().to_csv(OUT / "periods.csv")

    # Paired, contiguous eight-day blocks, keeping all three sites together.
    daily = rolling.groupby("day")[METHODS].mean()
    blocks = daily.to_numpy().reshape(-1, 8, len(METHODS)).mean(axis=1)
    rng = np.random.default_rng(42)
    index = rng.integers(0, len(blocks), size=(5000, len(blocks)))
    delta = blocks[:, :-1] - blocks[:, -1:]
    sample = delta[index].mean(axis=1)
    lo, hi = np.quantile(sample, [.025, .975], axis=0)
    pd.DataFrame(dict(reference=METHODS[:-1], gain_pp=delta.mean(axis=0),
                      lower=lo, upper=hi)).to_csv(OUT / "paired_blocks.csv", index=False)


if __name__ == "__main__":
    main()
