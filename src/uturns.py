"""Heading-based U-turn detector.

A U-turn candidate is reported when, within one ride,
  - the absolute net heading change within a window of at most UTURN_WIN_S is
    at least UTURN_DEG, with speed at most UTURN_MAX_KMH throughout;
  - the flanks of UTURN_FLANK_S before and after the window each have at least
    UTURN_MIN_FLANK_SAMPLES usable headings with a circular spread of at most
    UTURN_FLANK_SPREAD_DEG;
  - the circular-median flank headings differ by at least UTURN_REVERSAL_DEG,
    lie on opposite directions of the road axis, and share the same modal
    OpenStreetMap way id;
  - neither the window nor its connection to the flanks spans a recording gap
    of MAX_GAP_S or more.
After a detection, no new detection is made for UTURN_DEDUP_S. The marker is
the lowest-speed position in the window, projected onto the matched road.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

import config as cfg
import geo


def axis_at(geoms, key, x, y):
    """Bearing of the physical road axis near (x, y), in a canonical orientation.

    Whichever of the two stored directions is present, the axis is taken from
    the representation whose key is (min, max, k), so both flanks of an event
    are compared against the same reference.
    """
    u, v, k = key
    g = geoms.get((u, v, k))
    if g is None:
        g = geoms.get((v, u, k))
        if g is None:
            return float("nan")
        g = g.reverse()
    return geo.tangent_bearing(g, x, y)


def flank_summary(idx, spd, brg, roads, axis_ref):
    """Modal road identity, circular median heading and side for a flank.

    A sample contributes if its heading is defined, i.e. the vehicle moved at
    least MIN_STEP_M since the previous position, and its speed is at most
    UTURN_FLANK_SPEED_HI. Road identity is the OpenStreetMap way id of the
    matched edge. A flank whose headings are too dispersed has no direction.
    """
    keys, angles = [], []
    for i in idx:
        if not np.isfinite(brg[i]):
            continue
        if spd[i] > cfg.UTURN_FLANK_SPEED_HI:
            continue
        keys.append(roads[i])
        angles.append(brg[i])
    if len(angles) < cfg.UTURN_MIN_FLANK_SAMPLES:
        return None, float("nan"), None, float("nan")
    med = geo.circular_median_deg(angles)
    spread = geo.circular_spread_deg(angles)
    key = Counter(keys).most_common(1)[0][0] if keys else None
    if spread > cfg.UTURN_FLANK_SPREAD_DEG:
        return key, med, None, spread          # direction undetermined
    return key, med, geo.side_of_axis(med, axis_ref), spread


def detect_uturns(gps: pd.DataFrame, phys_by_row, road_by_row, geoms):
    """U-turn candidates per ride; see the module docstring for the criteria."""
    events = []
    for eid, grp in gps.groupby("ride_id", sort=False):
        idxs = grp.index.to_numpy()
        t = grp["elapsed_s"].to_numpy(float)
        spd = grp["speed_kmh"].to_numpy(float)
        brg = grp["bearing"].to_numpy(float)
        x = grp["rd_x"].to_numpy(float)
        y = grp["rd_y"].to_numpy(float)
        phys = [phys_by_row[i] for i in idxs]
        roads = [road_by_row[i] for i in idxs]
        n = len(idxs)
        if n < cfg.MIN_MOVING_SAMPLES:
            continue

        gap = np.concatenate([[0.0], np.diff(t)])
        lo = 0
        next_allowed = -np.inf
        for j in range(n):
            while lo < j and t[j] - t[lo] > cfg.UTURN_WIN_S:
                lo += 1
            if t[j] < next_allowed or j == lo:
                continue
            # A window may not straddle a recording interruption.
            if np.any(gap[lo + 1:j + 1] >= cfg.MAX_GAP_S):
                continue
            if geo.net_turn_deg(brg[lo:j + 1]) < cfg.UTURN_DEG:
                continue
            if not np.all(spd[lo:j + 1] <= cfg.UTURN_MAX_KMH):
                continue

            pre = np.where((t >= t[lo] - cfg.UTURN_FLANK_S) & (t < t[lo]))[0]
            post = np.where((t > t[j]) & (t <= t[j] + cfg.UTURN_FLANK_S))[0]
            if len(pre) < cfg.UTURN_MIN_FLANK_SAMPLES or \
                    len(post) < cfg.UTURN_MIN_FLANK_SAMPLES:
                continue
            # The flanks must be contiguous with the window, not across a gap.
            if gap[pre[-1] + 1:lo + 1].max(initial=0.0) >= cfg.MAX_GAP_S:
                continue
            if gap[j + 1:post[-1] + 1].max(initial=0.0) >= cfg.MAX_GAP_S:
                continue

            apex = lo + int(np.nanargmin(spd[lo:j + 1]))
            key_apex = phys[apex]
            axis_ref = axis_at(geoms, key_apex, x[apex], y[apex])
            if not np.isfinite(axis_ref):
                continue

            k_pre, med_pre, side_pre, spread_pre = flank_summary(
                pre, spd, brg, roads, axis_ref)
            k_post, med_post, side_post, spread_post = flank_summary(
                post, spd, brg, roads, axis_ref)
            if side_pre is None or side_post is None:
                continue
            reversal = geo.bearing_diff_deg(med_pre, med_post)
            if reversal < cfg.UTURN_REVERSAL_DEG:
                continue
            if side_pre == side_post:
                continue
            if k_pre is None or k_pre != k_post:
                continue

            gx, gy = float(x[apex]), float(y[apex])
            g = geoms.get((key_apex[0], key_apex[1], key_apex[2])) or \
                geoms.get((key_apex[1], key_apex[0], key_apex[2]))
            if g is not None:
                from shapely.geometry import Point
                p = g.interpolate(g.project(Point(gx, gy)))
                sx, sy = float(p.x), float(p.y)
                offset = float(np.hypot(sx - gx, sy - gy))
            else:
                sx, sy, offset = gx, gy, 0.0
            lon_s, lat_s = geo.to_wgs(sx, sy)

            events.append(dict(
                ride_id=str(eid), t_s=float(t[apex]), osmid=k_pre,
                road_u=key_apex[0], road_v=key_apex[1], road_k=key_apex[2],
                net_turn_deg=round(geo.net_turn_deg(brg[lo:j + 1]), 1),
                total_abs_turn_deg=round(geo.total_abs_turn_deg(brg[lo:j + 1]), 1),
                reversal_deg=round(reversal, 1),
                pre_bearing_deg=round(med_pre, 1), post_bearing_deg=round(med_post, 1),
                pre_spread_deg=round(spread_pre, 1), post_spread_deg=round(spread_post, 1),
                side_pre=side_pre, side_post=side_post,
                min_speed_kmh=round(float(spd[apex]), 1),
                rd_x=round(sx, 1), rd_y=round(sy, 1),
                snap_offset_m=round(offset, 1),
                lon=round(lon_s, 6), lat=round(lat_s, 6)))
            next_allowed = t[j] + cfg.UTURN_DEDUP_S
    return pd.DataFrame(events)
