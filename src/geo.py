"""Projection, distance and circular-statistics helpers.

All distances and thresholds use Amersfoort / RD New (EPSG:28992), the Dutch
national projected coordinate system, in metres.
"""
from __future__ import annotations

import numpy as np
from pyproj import Geod, Transformer

import config as cfg

_TO_RD = Transformer.from_crs(cfg.CRS_WGS84, cfg.CRS_RD, always_xy=True)
_TO_WGS = Transformer.from_crs(cfg.CRS_RD, cfg.CRS_WGS84, always_xy=True)
_GEOD = Geod(ellps="WGS84")


def to_rd(lon, lat):
    """WGS84 lon/lat -> RD New x/y in metres. Note the lon, lat argument order."""
    return _TO_RD.transform(lon, lat)


def to_wgs(x, y):
    """RD New x/y -> WGS84 lon/lat."""
    return _TO_WGS.transform(x, y)


def planar_distance_m(x1, y1, x2, y2):
    """Euclidean distance in a projected CRS, in metres."""
    return np.hypot(np.asarray(x2) - np.asarray(x1), np.asarray(y2) - np.asarray(y1))


def geodesic_distance_m(lon1, lat1, lon2, lat2):
    """True distance over the WGS84 ellipsoid, in metres."""
    _, _, d = _GEOD.inv(lon1, lat1, lon2, lat2)
    return np.abs(d)


# ---------------------------------------------------------------------------
# Headings
# ---------------------------------------------------------------------------
def wrap_delta_deg(bearings) -> np.ndarray:
    """Signed differences between consecutive bearings, wrapped to (-180, 180].

    Correct across the 0/360 boundary: 359 -> 1 is +2 degrees, not -358.
    """
    b = np.asarray(bearings, dtype=float)
    return (np.diff(b) + 180.0) % 360.0 - 180.0


def _valid_bearings(bearings) -> np.ndarray:
    """Drop undefined headings, keeping order.

    Compaction has to happen before differencing. Differencing first and then
    discarding non-finite deltas would silently zero the turn: with headings
    [10, nan, 200] both deltas are NaN, so the 190 degree turn disappears. Over
    half of the samples below 25 km/h have no defined heading, which is exactly
    the speed range in which U-turns occur.
    """
    b = np.asarray(bearings, dtype=float)
    return b[np.isfinite(b)]


def net_turn_deg(bearings) -> float:
    """Absolute net heading change across the defined headings of a sequence.

    This is abs(sum(signed deltas)), the measure the detector gates on. It is
    not the same as sum(abs(deltas)): a left-then-right wiggle has a large sum
    of absolute deltas but a near-zero net change.
    """
    b = _valid_bearings(bearings)
    if b.size < 2:
        return 0.0
    return float(abs(wrap_delta_deg(b).sum()))


def total_abs_turn_deg(bearings) -> float:
    """Sum of absolute heading changes. Reported alongside net_turn_deg so the
    consequence of the alternative definition is visible, never used to gate."""
    b = _valid_bearings(bearings)
    if b.size < 2:
        return 0.0
    return float(np.abs(wrap_delta_deg(b)).sum())


def bearing_diff_deg(a, b) -> float:
    """Smallest absolute angular difference between two bearings, 0-180."""
    d = abs(float(a) - float(b)) % 360.0
    return min(d, 360.0 - d)


def circular_median_deg(angles) -> float:
    """Circular median of a set of bearings, in degrees.

    Chooses the angle minimising the sum of shortest angular distances to the
    others. Candidates are the observed angles themselves, which is exact for
    the small flank windows used here and avoids the failure of the arithmetic
    median across the 0/360 boundary (359, 0, 1 -> 0, not 120).
    """
    a = np.asarray([x for x in np.asarray(angles, dtype=float) if np.isfinite(x)])
    if a.size == 0:
        return float("nan")
    if a.size == 1:
        return float(a[0] % 360.0)
    diff = np.abs(a[:, None] - a[None, :]) % 360.0
    diff = np.minimum(diff, 360.0 - diff)
    return float(a[int(np.argmin(diff.sum(axis=1)))] % 360.0)


def circular_spread_deg(angles) -> float:
    """Dispersion of a set of bearings: the mean shortest angular distance to
    the circular median. Large values mean the flank direction is unreliable."""
    a = np.asarray([x for x in np.asarray(angles, dtype=float) if np.isfinite(x)])
    if a.size == 0:
        return float("nan")
    med = circular_median_deg(a)
    d = np.abs(a - med) % 360.0
    d = np.minimum(d, 360.0 - d)
    return float(d.mean())


def bearings_from_track(x, y, min_step_m: float = 0.5) -> np.ndarray:
    """Bearing from each projected point to the next, in degrees clockwise from
    the +y (north) axis.

    Steps shorter than min_step_m give no usable heading and yield NaN, so that
    stationary GPS points cannot manufacture a direction. The last sample
    inherits the previous bearing.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    dx = np.diff(x)
    dy = np.diff(y)
    step = np.hypot(dx, dy)
    ok = step >= min_step_m
    b = (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0
    out[:-1] = np.where(ok, b, np.nan)
    out[-1] = out[-2] if n >= 2 else np.nan
    return out


def tangent_bearing(geom, x: float, y: float) -> float:
    """Bearing of a projected LineString at the point nearest to (x, y).

    The orientation follows the stored geometry. Callers that need a result
    independent of storage direction must use the same reference for every
    comparison they make; see side_of_axis.
    """
    from shapely.geometry import Point

    if geom is None or geom.is_empty:
        return float("nan")
    coords = np.asarray(geom.coords, dtype=float)
    if len(coords) < 2:
        return float("nan")
    s = geom.project(Point(x, y))
    # Locate the segment containing the projected distance s.
    seg_len = np.hypot(np.diff(coords[:, 0]), np.diff(coords[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    i = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(seg_len) - 1))
    dx = coords[i + 1, 0] - coords[i, 0]
    dy = coords[i + 1, 1] - coords[i, 1]
    if dx == 0.0 and dy == 0.0:
        return float("nan")
    return float((np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0)


def side_of_axis(travel_bearing: float, axis_bearing: float):
    """Classify a travel direction against a road axis as +1 or -1.

    +1 means travelling with the axis, -1 against it. Which of the two an
    absolute direction gets depends on how the axis happens to be oriented, but
    a *change* of sign between two flanks does not: reversing the axis flips
    both labels. Comparisons of pre- against post-flank are therefore invariant
    to the direction in which OpenStreetMap happens to store the way.
    """
    if not (np.isfinite(travel_bearing) and np.isfinite(axis_bearing)):
        return None
    return 1 if bearing_diff_deg(travel_bearing, axis_bearing) <= 90.0 else -1
