"""Ride selection, ride measures (Table 2), road coverage and U-turn candidates (Figure 3).

Usage:
    python run.py [positions.csv]

The input is a semicolon-separated file with one row per position and the
columns recording_id, t_s, lon, lat, speed_kmh, and speed_limit (km/h, empty
if unknown). Without an argument, data/synthetic_positions.csv is used.
Results are written to outputs/.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import figure3
import geo
import segmentation as seg
from matching import RoadGeometry, assign_edges, physical_segment_id
from metrics import MEASURES, ride_metrics, summarise
from uturns import detect_uturns


def load_positions(path) -> tuple[pd.DataFrame, dict]:
    """Read positions, remove implausible samples, and add projected coordinates."""
    pos = pd.read_csv(path, sep=";", dtype={"recording_id": str})
    n_raw = len(pos)
    pos["source_row"] = np.arange(n_raw, dtype=np.int64)
    for col in ["t_s", "lon", "lat", "speed_kmh", "speed_limit"]:
        pos[col] = pd.to_numeric(pos[col], errors="coerce")
    pos = pos[pos["speed_kmh"].between(cfg.SPEED_VALID_LO, cfg.SPEED_VALID_HI)]
    n_speed = n_raw - len(pos)
    ok = pos["lon"].between(*cfg.LON_VALID) & pos["lat"].between(*cfg.LAT_VALID)
    pos = pos[ok].copy()
    pos["elapsed_s"] = pos.groupby("recording_id")["t_s"].transform(lambda s: s - s.min())
    pos["rd_x"], pos["rd_y"] = geo.to_rd(pos["lon"].to_numpy(), pos["lat"].to_numpy())
    counts = dict(positions=n_raw, removed_speed=int(n_speed),
                  removed_coordinates=int((~ok).sum()))
    return seg.order_positions(pos), counts


def select_rides(positions: pd.DataFrame, centre) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All excursions, and the complete ones within the duration window (the rides)."""
    segments = seg.segment_all(positions, centre, [cfg.SEGMENT_DEFAULT_RADIUS_M])
    lo, hi = cfg.SEGMENT_WINDOW_PRIMARY
    rides = segments[(segments.status == seg.COMPLETE)
                     & segments.duration_min.between(lo, hi)].copy()
    rides = rides.rename(columns={"segment_id": "ride_id"})
    return segments, rides.sort_values(["recording_id", "start_s"]).reset_index(drop=True)


def ride_positions(positions: pd.DataFrame, rides: pd.DataFrame) -> pd.DataFrame:
    """Positions of each ride, both boundary positions included."""
    groups = dict(tuple(positions.groupby("recording_id", sort=False)))
    parts = []
    for r in rides.itertuples(index=False):
        g = groups[r.recording_id]
        rows = g["source_row"].to_numpy()
        a = int(np.flatnonzero(rows == r.start_source_row)[0])
        b = int(np.flatnonzero(rows == r.end_source_row)[0])
        part = g.iloc[a:b + 1].copy()
        part["ride_id"] = r.ride_id
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else cfg.POSITIONS_CSV
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)

    positions, counts = load_positions(path)
    centre = seg.location_centre(positions)
    segments, rides = select_rides(positions, centre)
    print(f"{counts['positions']} positions, {counts['removed_speed']} removed for speed, "
          f"{counts['removed_coordinates']} for coordinates")
    print(f"{positions.recording_id.nunique()} recordings, {len(rides)} rides "
          f"in {rides.recording_id.nunique()} recordings")

    # Table 2
    points = ride_positions(positions, rides)
    per_ride = pd.DataFrame([dict(ride_id=rid, recording_id=g.recording_id.iloc[0], **ride_metrics(g))
                             for rid, g in points.groupby("ride_id", sort=False)])
    table2 = pd.DataFrame([dict(measure=label, **summarise(per_ride[col]))
                           for label, col in MEASURES])
    print(table2.round(2).to_string(index=False))

    # Road coverage: a ride counts once per segment it traversed above MOVING_KMH
    roads = RoadGeometry()
    assigned = assign_edges(roads, points.rd_x.to_numpy(float), points.rd_y.to_numpy(float))
    physical = {i: physical_segment_id(int(u), int(v), int(k)) for i, (u, v, k) in enumerate(assigned)}
    osmid = {i: roads.osmid.get((int(u), int(v), int(k))) for i, (u, v, k) in enumerate(assigned)}
    rides_per_segment = defaultdict(set)
    for row in points.itertuples():
        if row.speed_kmh > cfg.MOVING_KMH:
            rides_per_segment[physical[row.Index]].add(row.ride_id)
    seg_counts = {k: len(v) for k, v in rides_per_segment.items()}

    # U-turn candidates; headings are computed within each ride
    points["bearing"] = np.nan
    for _, g in points.groupby("ride_id", sort=False):
        points.loc[g.index, "bearing"] = geo.bearings_from_track(
            g.rd_x.to_numpy(float), g.rd_y.to_numpy(float), cfg.MIN_STEP_M)
    events = detect_uturns(points, physical, osmid, roads.by_key)
    if len(events):
        events["distance_to_centre_m"] = np.hypot(events.rd_x - centre[0],
                                                  events.rd_y - centre[1]).round(1)
        shown = events[events.distance_to_centre_m > cfg.UTURN_YARD_RADIUS_M]
    else:
        shown = events
    print(f"{len(events)} U-turn candidates, {len(shown)} shown "
          f"(more than {cfg.UTURN_YARD_RADIUS_M:.0f} m from the location centre)")

    figure3.render(cfg.OUT_DIR / "figure3.png", roads.by_key, physical_segment_id,
                   seg_counts, shown[["rd_x", "rd_y"]].to_numpy(float) if len(shown) else
                   np.empty((0, 2)), centre, len(shown))

    segments.to_csv(cfg.OUT_DIR / "excursions.csv", index=False)
    rides.to_csv(cfg.OUT_DIR / "rides.csv", index=False)
    per_ride.to_csv(cfg.OUT_DIR / "per_ride.csv", index=False)
    table2.to_csv(cfg.OUT_DIR / "table2.csv", index=False)
    events.to_csv(cfg.OUT_DIR / "uturn_candidates.csv", index=False)
    pd.DataFrame([dict(u=k[0], v=k[1], key=k[2], n_rides=n) for k, n in sorted(seg_counts.items())]) \
        .to_csv(cfg.OUT_DIR / "segment_counts.csv", index=False)
    print(f"Results written to {cfg.OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
