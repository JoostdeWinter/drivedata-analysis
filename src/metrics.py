"""Ride measures reported in Table 2."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg

MEASURES = [
    ("Duration (min)", "duration_min"),
    ("Mean speed including stops (km/h)", "mean_speed_incl"),
    ("Mean speed above 5 km/h (km/h)", "mean_speed_above5"),
    ("Stop time (min)", "stop_time_min"),
    ("Distance (km)", "total_dist_km"),
    ("Urban share of time (%)", "urban_share_time"),
    ("Urban share of distance (%)", "urban_share_dist"),
]


def ride_metrics(g: pd.DataFrame) -> dict:
    """Measures of one ride, from its ordered positions.

    dt is the interval from each position to the next. Intervals of MAX_GAP_S
    or more, and the last position, carry no time, distance, or speed weight.
      duration          elapsed time between the first and last position
      mean speed        sum(speed * dt) / sum(dt)
      mean speed > 5    the same, over positions with speed > MOVING_KMH
      stop time         sum(dt) over positions with speed <= STOPPED_KMH
      distance          sum(speed * dt)
      urban shares      share of time and of distance at a known speed limit
                        <= URBAN_SPEED_LIMIT; positions with an unknown limit
                        are excluded from numerator and denominator
    """
    if len(g) < cfg.MIN_MOVING_SAMPLES:
        return {}
    spd = g["speed_kmh"].to_numpy(float)
    t = g["elapsed_s"].to_numpy(float)
    sl = g["speed_limit"].to_numpy(float)

    dt = np.diff(t, append=t[-1])
    dt = np.where((dt > 0) & (dt < cfg.MAX_GAP_S), dt, 0.0)
    total_t = dt.sum()
    moving = spd > cfg.MOVING_KMH
    stopped = spd <= cfg.STOPPED_KMH
    dist_m = (spd / 3.6) * dt
    known = np.isfinite(sl)
    urban = known & (sl <= cfg.URBAN_SPEED_LIMIT)

    def share(num, den, weight):
        d = weight[den].sum()
        return 100.0 * weight[num].sum() / d if d > 0 else np.nan

    return dict(
        duration_min=(t[-1] - t[0]) / 60.0,
        mean_speed_incl=float((spd * dt).sum() / total_t) if total_t > 0 else np.nan,
        mean_speed_above5=float((spd * dt)[moving].sum() / dt[moving].sum())
        if dt[moving].sum() > 0 else np.nan,
        stop_time_min=float(dt[stopped].sum() / 60.0),
        total_dist_km=float(dist_m.sum() / 1000.0),
        urban_share_time=share(urban, known, dt),
        urban_share_dist=share(urban, known, dist_m),
        n_positions=int(len(g)),
        observed_time_pct=float(100.0 * total_t / (t[-1] - t[0])) if t[-1] > t[0] else np.nan,
    )


def summarise(vals) -> dict:
    """Mean, SD (ddof = 1), median, minimum, maximum, and number of values."""
    a = np.asarray([v for v in vals if pd.notna(v)], dtype=float)
    if a.size == 0:
        return dict(mean=np.nan, sd=np.nan, median=np.nan, min=np.nan, max=np.nan, n=0)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if a.size > 1 else np.nan,
                median=float(np.median(a)), min=float(a.min()), max=float(a.max()),
                n=int(a.size))
