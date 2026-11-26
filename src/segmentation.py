"""Ride selection: segmentation of recordings into excursions from a location centre.

A recording may contain more than one drive. This module splits each recording
into excursions: intervals between leaving a circular area around a location
centre and returning to it. An excursion is a spatial lap, not an examination;
nothing here establishes that a lap corresponds to a test.

Rule, applied per recording after sorting on elapsed_s with source_row as the
tie-breaker at equal times:

  A point is inside the area when its Euclidean distance to the centre is at
  most the radius. An excursion starts at the last point inside before a
  transition to outside, and ends at the first point inside on the next return.
  The two points bracketing each boundary are recorded, so the interval
  containing the actual crossing is visible.

Every closed excursion is kept, with no minimum duration. A fragment at the
start of a recording with no observed departure, or at the end with no observed
return, is kept separately as incomplete. A recording with no valid position
inside the area observes neither boundary and is kept as a single fragment with
no boundary fields.

The rule contains no stop-duration, speed, minimum-distance or smoothing
criterion.

The location centre is computed from the data: the coordinate-wise median of the
first and last valid position of every recording, each recording contributing
two points. It is an empirical centre, not a surveyed site boundary. Radii are
sensitivity settings, not validated boundaries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg

COMPLETE = "complete"
NO_DEPARTURE = "incomplete_no_departure"
NO_RETURN = "incomplete_no_return"
NO_BOUNDARY = "incomplete_no_departure_no_return"


def location_centre(positions: pd.DataFrame) -> tuple[float, float]:
    """Coordinate-wise median of the first and last valid position per recording.

    positions must carry recording_id, rd_x, rd_y and be sorted within recordings.
    Returns (x, y) in the projected CRS.
    """
    points = []
    for _, ride in positions.groupby("recording_id", sort=False):
        valid = ride[np.isfinite(ride["rd_x"]) & np.isfinite(ride["rd_y"])]
        if valid.empty:
            continue
        points.append((valid["rd_x"].iloc[0], valid["rd_y"].iloc[0]))
        points.append((valid["rd_x"].iloc[-1], valid["rd_y"].iloc[-1]))
    array = np.asarray(points, dtype=float)
    return float(np.median(array[:, 0])), float(np.median(array[:, 1]))


def order_positions(positions: pd.DataFrame) -> pd.DataFrame:
    """Sort on recording, elapsed time, and source row at equal times."""
    return positions.sort_values(["recording_id", "elapsed_s", "source_row"]) \
                    .reset_index(drop=True)


def _spans(inside: np.ndarray) -> list[tuple[str, int, int]]:
    """Index spans per excursion: (status, start index, end index)."""
    n = len(inside)
    spans: list[tuple[str, int, int]] = []
    if n == 0:
        return spans

    if not inside.any():
        # No position lies inside the area, so neither boundary is observed.
        return [(NO_BOUNDARY, 0, n - 1)]

    cursor = 0
    if not inside[0]:
        first_inside = int(np.argmax(inside))
        spans.append((NO_DEPARTURE, 0, first_inside))
        cursor = first_inside

    while cursor < n - 1:
        leaving = inside[cursor:n - 1] & ~inside[cursor + 1:n]
        if not leaving.any():
            break
        start = cursor + int(np.argmax(leaving))
        after = inside[start + 1:]
        if not after.any():
            spans.append((NO_RETURN, start, n - 1))
            break
        end = start + 1 + int(np.argmax(after))
        spans.append((COMPLETE, start, end))
        cursor = end
    return spans


def _usable_intervals(t: np.ndarray) -> np.ndarray:
    """Interval to the next position, in seconds, zero across a recording gap.

    Only intervals with 0 < dt < MAX_GAP_S carry weight, so neither distance
    measure integrates across an interruption. The last position has no
    following interval and contributes nothing.
    """
    if len(t) < 2:
        return np.zeros(len(t))
    dt = np.diff(t, append=t[-1])
    return np.where((dt > 0) & (dt < cfg.MAX_GAP_S), dt, 0.0)


def distance_from_speed_km(t: np.ndarray, speed_kmh: np.ndarray) -> float:
    """Recorded speed integrated over time: sum of speed[i] * dt[i] / 3600, km."""
    if len(t) < 2:
        return 0.0
    return float((speed_kmh * _usable_intervals(t)).sum() / 3600.0)


def distance_from_positions_km(t: np.ndarray, x: np.ndarray,
                               y: np.ndarray) -> float:
    """Sum of straight-line steps between consecutive positions, km.

    Uses the projected coordinates, so the result is in metres before
    conversion. Steps spanning a recording gap are excluded, matching the speed
    measure.
    """
    if len(t) < 2:
        return 0.0
    step = np.hypot(np.diff(x, append=x[-1]), np.diff(y, append=y[-1]))
    return float(np.where(_usable_intervals(t) > 0, step, 0.0).sum() / 1000.0)


def segment_id(recording_id: str, radius_m: float, start_row: int,
               end_row: int) -> str:
    """Identifier determined by recording, radius and boundary source rows."""
    return f"{recording_id}|r{int(radius_m)}|{int(start_row)}-{int(end_row)}"


def segment_recording(ride: pd.DataFrame, centre: tuple[float, float],
                      radius_m: float) -> pd.DataFrame:
    """Excursions of one ordered recording at one radius.

    ride must carry recording_id, source_row, elapsed_s, rd_x, rd_y, speed_kmh.
    """
    ride = ride.reset_index(drop=True)
    cx, cy = centre
    xs = ride["rd_x"].to_numpy(float)
    ys = ride["rd_y"].to_numpy(float)
    distance = np.hypot(xs - cx, ys - cy)
    inside = distance <= radius_m
    t = ride["elapsed_s"].to_numpy(float)
    speed = ride["speed_kmh"].to_numpy(float)
    rows_id = ride["source_row"].to_numpy(np.int64)
    recording_id = str(ride["recording_id"].iloc[0])
    n = len(ride)

    records = []
    for lap, (status, a, b) in enumerate(_spans(inside), start=1):
        window = slice(a, b + 1)
        gaps = np.diff(t[window]) if b > a else np.array([0.0])
        # Points bracketing each boundary: inside then outside on departure,
        # outside then inside on return. A boundary the fragment did not
        # observe leaves its fields empty.
        dep_in = dep_out = ret_out = ret_in = None
        if status in (COMPLETE, NO_RETURN) and a + 1 < n:
            dep_in, dep_out = a, a + 1
        if status in (COMPLETE, NO_DEPARTURE) and b - 1 >= 0:
            ret_out, ret_in = b - 1, b

        def at(index, column):
            if index is None:
                return None
            return (int(rows_id[index]) if column == "row"
                    else float({"t": t, "v": speed}[column][index]))

        records.append(dict(
            recording_id=recording_id, radius_m=float(radius_m), lap_index=lap,
            status=status,
            segment_id=segment_id(recording_id, radius_m, rows_id[a], rows_id[b]),
            start_source_row=int(rows_id[a]), end_source_row=int(rows_id[b]),
            start_s=float(t[a]), end_s=float(t[b]),
            duration_min=float((t[b] - t[a]) / 60.0),
            start_speed_kmh=float(speed[a]), end_speed_kmh=float(speed[b]),
            departure_inside_row=at(dep_in, "row"),
            departure_inside_s=at(dep_in, "t"),
            departure_outside_row=at(dep_out, "row"),
            departure_outside_s=at(dep_out, "t"),
            return_outside_row=at(ret_out, "row"),
            return_outside_s=at(ret_out, "t"),
            return_inside_row=at(ret_in, "row"),
            return_inside_s=at(ret_in, "t"),
            distance_speed_km=distance_from_speed_km(t[window], speed[window]),
            distance_positions_km=distance_from_positions_km(
                t[window], xs[window], ys[window]),
            max_distance_centre_m=float(distance[window].max()),
            max_gap_s=float(gaps.max()) if gaps.size else 0.0,
            has_gap_ge_max=bool((gaps >= cfg.MAX_GAP_S).any()),
            n_positions=int(b - a + 1),
        ))

    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    return frame


def segment_all(positions: pd.DataFrame, centre: tuple[float, float],
                radii) -> pd.DataFrame:
    """Excursions for every recording at every radius."""
    ordered = order_positions(positions)
    frames = []
    for radius in radii:
        for _, ride in ordered.groupby("recording_id", sort=False):
            frame = segment_recording(ride, centre, radius)
            if not frame.empty:
                frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
