"""Offline day-ahead PV prediction. Model fitting and prediction use only their inputs."""
import numpy as np

N = 96
# Daily irradiance relative to a high-irradiance reference, not HMM labels.
CUTS = (0.43, 0.82)
BANDWIDTH = (.04, .35, .10, .045)


def _days(frame, name):
    return frame[name].to_numpy(dtype=float).reshape(-1, N)


def _sun(x):
    """Approximate daylight envelope using only the forecast's positive support."""
    lit = x > 0
    length = np.maximum(1, lit.sum(axis=1))
    phase = (np.arange(N)[None, :] - lit.argmax(axis=1)[:, None] + 0.5) / length[:, None]
    profile = np.sin(np.pi * np.clip(phase, 0, 1)) ** 1.25 * lit
    profile /= np.maximum(profile.sum(axis=1, keepdims=True), 1e-8)
    return length, profile


def _scale(length):
    # Smooth proxy for the seasonal variation of integrated irradiance.
    return (length / 48.0) ** 2.25


def _features(x, t, ref):
    length, profile = _sun(x)
    energy = ref * _scale(length)
    k = x.sum(axis=1) / energy
    # Normalize the curvature of the forecast by the reference, not by a noisy peak.
    rough = np.linalg.norm(np.diff(x, n=2, axis=1), axis=1) * length / energy
    noise = np.std(np.diff(t, n=2, axis=1), axis=1)
    return energy, profile, np.column_stack([k, rough, noise])


def _basis(g, t):
    x = g / 1000.0
    return np.stack([x, x * (t - 20.) / 10., x * x], axis=-1)


def _fraction(g, t, beta):
    return _basis(g, t) @ beta


def _fit_site(df):
    x, y = _days(df, "nwp_ghi"), _days(df, "lmd_ghi")
    length, _ = _sun(x)
    ref = max(1., np.quantile(y.sum(axis=1) / _scale(length), .95))
    energy, curve, z = _features(x, _days(df, "nwp_temp"), ref)
    k = y.sum(axis=1) / energy
    state = np.digitize(k, CUTS)
    counts = np.ones((3, 3))
    np.add.at(counts, (state[:-1], state[1:]), 1)
    transition = counts / counts.sum(axis=1, keepdims=True)
    prior = (np.bincount(state, minlength=3) + 1) / (len(state) + 3)

    # Fit a zero-intercept mapping from actual irradiance and temperature to output.
    design = _basis(y, _days(df, "lmd_temp")).reshape(-1, 3)
    target = (df.power_mw / df.capacity_mw).to_numpy(dtype=float)
    beta = np.linalg.lstsq(design, target, rcond=None)[0]

    # Project deviations from the daylight curve onto the NWP shape deviation.
    dx = x / np.maximum(1., x.sum(axis=1, keepdims=True)) - curve
    dy = y / np.maximum(1., y.sum(axis=1, keepdims=True)) - curve
    blend = np.clip(np.sum(dx * dy) / (np.sum(dx * dx) + 1e-8), 0., 1.)
    return dict(ref=ref, transition=transition, prior=prior, beta=beta, blend=blend,
                k=k, state=state, z=z)


def fit(train):
    sites = {s: _fit_site(d.sort_values("time")) for s, d in train.groupby("site")}
    # Pool dimensionless analogues across stations. Keep conversion and transitions local.
    pool = {key: np.concatenate([m[key] for m in sites.values()]) for key in ("k", "z", "state")}
    pool["order"] = np.argsort(pool["k"])
    pool["prior"] = (np.bincount(pool["state"], minlength=3) + 1) / (len(pool["k"]) + 3)
    return sites, pool


def _estimate_k(local, pool, features, last, history_weight, bandwidth):
    # Conditional empirical distribution from similar forecast days. More smoothing
    # in the energy dimension if the temperature prediction fluctuates rapidly.
    intercept, slope, solar_width, temp_width = bandwidth
    width = np.array([intercept + slope * features[2], solar_width, temp_width])
    d2 = np.sum(((pool["z"] - features) / width) ** 2, axis=1)
    base = np.exp(-.5 * (d2 - d2.min()))
    prior = (1-history_weight)*local["prior"] + history_weight*local["transition"][last]
    weights = base * (prior / pool["prior"])[pool["state"]]
    order = pool["order"]
    idx = np.searchsorted(np.cumsum(weights[order]), weights.sum()/2)
    return pool["k"][order[idx]]


def variant(models, history, forecast, *, history_weight=.8, use_shape=True,
            use_calibration=True, bandwidth=BANDWIDTH):
    """Switches are for paired ablations. predict() fixes them for every site and day."""
    sites, pool = models
    local = sites[forecast.site.iloc[0]]
    x, t = _days(forecast, "nwp_ghi"), _days(forecast, "nwp_temp")
    energy, curve, z = _features(x, t, local["ref"])
    if x.sum() <= 0:
        return np.zeros(N)
    hist_len, _ = _sun(_days(history, "nwp_ghi"))
    observed = _days(history, "lmd_ghi")
    previous_k = observed[-1].sum() / (local["ref"] * _scale(hist_len[-1]))
    last = np.digitize(previous_k, CUTS)
    k = _estimate_k(local, pool, z[0], last, history_weight, bandwidth)
    a = local["blend"] if use_shape else 0.
    g = energy[0] * k * ((1-a)*curve[0] + a*x[0]/x.sum())
    fraction = _fraction(g, t[0], local["beta"])
    if use_calibration:
        fitted = _fraction(observed, _days(history, "lmd_temp"), local["beta"])
        actual = _days(history, "power_mw") / _days(history, "capacity_mw")
        ratio = actual.sum(axis=1) / np.maximum(fitted.sum(axis=1), 1e-6)
        fraction *= np.clip(np.median(ratio), .95, 1.05)
    return np.clip(fraction, 0., 1.) * forecast.capacity_mw.to_numpy(dtype=float)


def predict(models, history, forecast):
    return variant(models, history, forecast)
