"""Generate synthetic positions for trying out run.py.

The recordings are simulated on the OpenStreetMap road network in data/ and do
not come from any real ride. Each recording starts with a stop at a common
starting point. Routes run through random points 2-5.5 km away and back,
preferring faster roads. Speeds follow the posted limits with limited
acceleration and deceleration, slow down in turns, and include stops at random
intersections. Positions are sampled at 1 Hz with a slowly varying GPS error
of about 1.5 m, which stays constant while the vehicle stands still.

Most recordings contain one ride of 26-40 min. Some contain two rides, some a
drive shorter than 20 min, and some end before the vehicle returns. About one
in four rides contains one or two U-turns, and about one in ten recordings a
recording gap of 6-10 s. The locations of the U-turns are written to
data/synthetic_uturns.csv.

Usage:
    python make_synthetic.py      writes data/synthetic_positions.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import geo

START_LONLAT = (5.4790, 51.4420)    # arbitrary starting point in the network
RNG = np.random.default_rng(2024)
N_RECORDINGS = 70
PLANTED_XY = []
CURRENT = [None]     # recording being generated
USED_EDGES = set()   # each U-turn on a different road segment
A_UP, A_DOWN = 1.2, 1.8             # m/s2
TURN_KMH, UTURN_KMH, APPROACH_KMH = 20.0, 7.0, 15.0


def load_graph():
    """Road network with a travel time per edge, used for routing."""
    import osmnx as ox
    g = ox.load_graphml(cfg.ROAD_GRAPHML)
    g = ox.truncate.largest_component(g, strongly=True)
    for _, _, d in g.edges(data=True):
        lim = limit_of(d)
        d["travel_time"] = d["length"] / ((lim if np.isfinite(lim) else 50.0) / 3.6) ** 0.5 \
            * (10.0 if lim >= 100 else 1.0)
    return g


def edge_data(g, u, v):
    """Shortest of the parallel edges from u to v."""
    k, d = min(g[u][v].items(), key=lambda kv: kv[1].get("length", np.inf))
    return k, d


def limit_of(d):
    value = d.get("maxspeed")
    if isinstance(value, list):
        value = value[0]
    try:
        return float(str(value).split()[0])
    except (TypeError, ValueError):
        return np.nan


def edge_xy(g, u, v, d, node_xy):
    if "geometry" in d:
        lon, lat = np.asarray(d["geometry"].coords).T
        x, y = geo.to_rd(lon, lat)
        xy = np.column_stack([x, y])
        if np.hypot(*(xy[0] - node_xy[u])) > np.hypot(*(xy[-1] - node_xy[u])):
            xy = xy[::-1]
        return xy
    return np.vstack([node_xy[u], node_xy[v]])


class Route:
    """Polyline in RD coordinates with a speed cap (m/s) per vertex."""

    def __init__(self):
        self.xy, self.cap, self.limit = [], [], []

    def add(self, xy, cap, limit):
        if self.xy and np.allclose(self.xy[-1], xy[0]):
            xy, cap, limit = xy[1:], cap[1:], limit[1:]
        self.xy += list(xy)
        self.cap += list(cap)
        self.limit += list(limit)


def drive_path(g, nodes, route, node_xy):
    """Append the edges along a node path to the route."""
    for u, v in zip(nodes[:-1], nodes[1:]):
        _, d = edge_data(g, u, v)
        xy = edge_xy(g, u, v, d, node_xy)
        lim = limit_of(d)
        v_ms = (lim if np.isfinite(lim) else 50.0) * 0.85 / 3.6
        cap = np.full(len(xy), v_ms)
        route.add(xy, cap, np.full(len(xy), lim))


def densify(xy, step):
    """Polyline resampled at about step metres, keeping its end points."""
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    grid = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.column_stack([np.interp(grid, s, xy[:, 0]), np.interp(grid, s, xy[:, 1])])


def add_uturn(g, route, u, v, node_xy):
    """Drive halfway along u-v, turn around in a small arc, and drive back to u."""
    _, d = edge_data(g, u, v)
    xy = edge_xy(g, u, v, d, node_xy)
    lim = limit_of(d)
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    half = s[-1] / 2
    keep = xy[s < half]
    i = len(keep) - 1
    f = (half - s[i]) / seg[i]
    mid = xy[i] + f * (xy[i + 1] - xy[i])
    head = (xy[i + 1] - xy[i]) / seg[i]
    left = np.array([-head[1], head[0]])
    out_path = np.vstack([keep, mid])
    # Semicircle to the left, ending on the opposite side of the road
    ang = np.linspace(-np.pi / 2, np.pi / 2, 12)
    r = 3.0
    centre = mid + left * r
    arc = np.array([centre + r * (np.cos(a) * head + np.sin(a) * left) for a in ang])
    back = (out_path + left * 2 * r)[::-1]
    back[-1] = xy[0]
    out_path = densify(out_path, 5.0)
    back = densify(back, 5.0)
    v_road = (lim if np.isfinite(lim) else 50.0) * 0.85 / 3.6
    d_out = np.hypot(*(out_path - mid).T)
    d_back = np.hypot(*(back - back[0]).T)
    cap_out = np.where(d_out < 40, APPROACH_KMH / 3.6, v_road)
    cap_out[-1] = UTURN_KMH / 3.6
    cap_arc = np.full(len(arc), UTURN_KMH / 3.6)
    cap_back = np.where(d_back < 40, APPROACH_KMH / 3.6, v_road)
    n_out = len(out_path)
    PLANTED_XY.append((CURRENT[0], mid[0], mid[1]))
    route.add(out_path, cap_out, np.full(n_out, lim))
    route.add(arc, cap_arc, np.full(len(arc), lim))
    route.add(back, cap_back, np.full(len(back), lim))


def simulate(route, stop_prob=0.45):
    """1 Hz positions and speeds along the route."""
    xy = np.asarray(route.xy, float)
    cap = np.asarray(route.cap, float)
    lim = np.asarray(route.limit, float)
    seg = np.hypot(*np.diff(xy, axis=0).T)
    keep = np.r_[True, seg > 0.05]
    xy, cap, lim = xy[keep], cap[keep], lim[keep]
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    # Slow down in turns
    head = np.degrees(np.arctan2(*np.diff(xy, axis=0).T[::-1]))
    turn = np.abs((np.diff(head) + 180) % 360 - 180)
    cap[1:-1] = np.where(turn > 50, np.minimum(cap[1:-1], TURN_KMH / 3.6), cap[1:-1])
    cap[0] = cap[-1] = 0.0
    # Stops at random sharp turns
    stops = {i: RNG.uniform(10, 90) for i in np.flatnonzero(turn > 50) + 1
             if RNG.random() < stop_prob}
    for i in stops:
        cap[i] = 0.0
    # Speed profile on a fine grid with acceleration limits
    grid = np.arange(0, s[-1], 1.0)
    vmax = np.interp(grid, s, cap)
    for i in range(len(s)):
        if cap[i] < 1:
            j = int(round(s[i]))
            if j < len(grid):
                vmax[j] = min(vmax[j], cap[i])
    v = vmax.copy()
    v[0] = 0
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * A_UP))
    v[-1] = 0
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * A_DOWN))
    stop_at = {int(round(s[i])): dur for i, dur in stops.items()}
    # Time integration at 1 Hz
    out, pos, t = [], 0.0, 0.0
    waited = set()
    while pos < grid[-1]:
        j = int(pos)
        spd = max(v[j], 0.3)
        if j in stop_at and j not in waited and v[j] < 0.5:
            for _ in range(int(stop_at[j])):
                out.append((t, pos, 0.0))
                t += 1
            waited.add(j)
        out.append((t, pos, v[j]))
        pos += spd
        t += 1
    out.append((t, s[-1], 0.0))
    tt, ss, vv = np.asarray(out).T
    x = np.interp(ss, s, xy[:, 0])
    y = np.interp(ss, s, xy[:, 1])
    limit = lim[np.clip(np.searchsorted(s, ss, side="right") - 1, 0, len(lim) - 1)]
    return tt, x, y, vv * 3.6, limit


def physical(u, v):
    return (min(u, v), max(u, v))


def suitable_edge(g, path, node_xy, home):
    """Index of a random straight edge on the path, at most 50 km/h, two-way, away from home."""
    found = []
    for i, (u, v) in enumerate(zip(path[:-1], path[1:])):
        _, d = edge_data(g, u, v)
        lim = limit_of(d)
        straight = np.hypot(*(node_xy[v] - node_xy[u]))
        if (d.get("length", 0) > 120 and straight > 0.97 * d["length"]
                and np.isfinite(lim) and lim <= 50 and u in g.successors(v)
                and np.hypot(*(node_xy[u] - home)) > 1000
                and physical(u, v) not in USED_EDGES):
            found.append(i)
    return int(RNG.choice(found)) if found else None


def has_reversal(route):
    """True if the route turns back by more than 150 degrees outside a placed U-turn."""
    xy = np.asarray(route.xy, float)
    cap = np.asarray(route.cap, float)
    d = np.diff(xy, axis=0)
    keep = np.flatnonzero(np.hypot(*d.T) > 1.0)
    head = np.degrees(np.arctan2(d[keep, 0], d[keep, 1]))
    turn = np.abs((np.diff(head) + 180) % 360 - 180)
    for j in np.flatnonzero(turn > 150):
        a, b = keep[j], keep[j + 1] + 1
        if not (cap[a:b + 1] <= UTURN_KMH / 3.6 + 1e-6).any():
            return True
    return False


def random_ride(g, start, node_xy, target_min, uturns=0):
    """Route from start through random nodes and back, of about target_min minutes.

    The route does not turn back on itself, apart from the U-turns placed in
    it, and does not pass the starting area between departure and return, so
    that each ride has one departure and one return.
    """
    import networkx as nx
    nodes = np.array(list(g.nodes))
    home = node_xy[start]
    dist = np.hypot(*(np.array([node_xy[n] for n in nodes]) - home).T)
    pool = nodes[(dist > 2000) & (dist < 5500)]
    fast = {u for u, v, d in g.edges(data=True) if limit_of(d) >= 70}
    pool_fast = np.array([n for n in pool if n in fast])
    near = set(nodes[dist < 120]) - {start}
    h = g.subgraph([n for n in g.nodes if n not in near])
    budget = target_min * 60 * 7.5

    def length(p):
        return sum(edge_data(g, a, b)[1]["length"] for a, b in zip(p[:-1], p[1:]))

    while True:
        legs, current, prev, total = [], start, None, 0.0
        while True:
            target = RNG.choice(pool_fast if RNG.random() < 0.5 else pool)
            try:
                path = nx.shortest_path(h, current, target, weight="travel_time")
                back = nx.shortest_path(h, target, start, weight="travel_time")
            except nx.NetworkXNoPath:
                continue
            if len(path) < 2 or len(back) < 2:
                continue
            if prev is not None and path[1] == prev:
                continue
            if back[1] == path[-2]:
                continue
            if legs and total + length(path) + length(back) > budget:
                break
            legs.append(path)
            total += length(path)
            current, prev = target, path[-2]
        back = nx.shortest_path(h, current, start, weight="travel_time")
        if back[1] == prev or total + length(back) < 0.8 * budget:
            continue
        legs.append(back)

        n_planted = len(PLANTED_XY)
        used_now = set()
        route, placed = Route(), 0
        for path in legs:
            i = suitable_edge(g, path, node_xy, home) if placed < uturns else None
            if i is None:
                drive_path(g, path, route, node_xy)
                continue
            # Drive halfway along the edge, turn, return, and continue by another way.
            u, v = path[i], path[i + 1]
            blocked = {(u, v), (v, u)}
            def weight(a, b, d, blocked=blocked):
                if (a, b) in blocked:
                    return None
                return min(e["travel_time"] for e in d.values())
            try:
                rest = nx.shortest_path(h, u, path[-1], weight=weight)
            except nx.NetworkXNoPath:
                drive_path(g, path, route, node_xy)
                continue
            drive_path(g, path[:i + 1], route, node_xy)
            add_uturn(g, route, u, v, node_xy)
            drive_path(g, rest, route, node_xy)
            USED_EDGES.add(physical(u, v))
            used_now.add(physical(u, v))
            placed += 1
        if has_reversal(route):
            del PLANTED_XY[n_planted:]
            USED_EDGES.difference_update(used_now)
            continue
        return route


def recording(rec_id, parts):
    frames, t0 = [], 0.0
    for tt, x, y, v, lim in parts:
        frames.append(pd.DataFrame(dict(t_s=tt + t0, x=x, y=y, speed_kmh=v, speed_limit=lim)))
        t0 = frames[-1].t_s.iloc[-1] + 1
    df = pd.concat(frames, ignore_index=True)
    df["recording_id"] = rec_id
    return df


def standstill(xy, seconds, limit=np.nan):
    tt = np.arange(seconds, dtype=float)
    return tt, np.full(seconds, xy[0]), np.full(seconds, xy[1]), np.zeros(seconds), np.full(seconds, limit)


def main() -> int:
    import osmnx as ox
    g = load_graph()
    node_xy = {n: np.array(geo.to_rd(d["x"], d["y"])) for n, d in g.nodes(data=True)}
    start = ox.distance.nearest_nodes(g, *START_LONLAT)
    home = node_xy[start]

    def ride(uturns=0):
        return simulate(random_ride(g, start, node_xy, RNG.uniform(26, 40), uturns=uturns))

    recs = []
    for i in range(N_RECORDINGS):
        rec_id = f"S{i + 1:02d}"
        CURRENT[0] = rec_id
        kind = RNG.choice(["one", "one", "one", "two", "no_return", "short"],
                          p=[0.25, 0.25, 0.2, 0.15, 0.08, 0.07])
        uturns = int(RNG.choice([0, 0, 0, 1, 2], p=[0.3, 0.3, 0.15, 0.2, 0.05]))
        parts = [standstill(home, int(RNG.integers(20, 120)))]
        if kind == "two":
            parts += [ride(uturns), standstill(home, int(RNG.integers(120, 600))), ride(0)]
        elif kind == "short":
            parts.append(simulate(random_ride(g, start, node_xy, 14)))
        elif kind == "no_return":
            tt, x, y, v, lim = ride(uturns)
            cut = int(RNG.uniform(0.4, 0.8) * len(tt))
            parts.append((tt[:cut], x[:cut], y[:cut], v[:cut], lim[:cut]))
        else:
            parts.append(ride(uturns))
        if kind != "no_return":
            parts.append(standstill(home, int(RNG.integers(20, 120))))
        rec = recording(rec_id, parts)
        if RNG.random() < 0.1:   # a recording gap of 6-10 s
            k = int(RNG.integers(len(rec) // 4, 3 * len(rec) // 4))
            rec = rec.drop(rec.index[k:k + int(RNG.integers(6, 11))])
        recs.append(rec)
        print(f"  {rec_id}: {kind}, {len(rec)} positions", flush=True)

    df = pd.concat(recs, ignore_index=True)
    # GPS error as a slowly varying offset of about 1.5 m per axis, and speed
    # noise of about 0.5 km/h while moving
    def drift(n):
        e = np.zeros(n)
        w = RNG.normal(0, 1.5 * np.sqrt(1 - 0.98 ** 2), n)
        for i in range(1, n):
            e[i] = 0.98 * e[i - 1] + w[i]
        return e
    moving = df.speed_kmh > 0
    ex, ey = drift(len(df)), drift(len(df))
    # While the vehicle stands still, the phone reports an unchanged position
    held = (~moving).to_numpy() & np.r_[False, (~moving).to_numpy()[:-1]]
    for i in np.flatnonzero(held):
        ex[i], ey[i] = ex[i - 1], ey[i - 1]
    df["x"] += ex
    df["y"] += ey
    df.loc[moving, "speed_kmh"] = (df.loc[moving, "speed_kmh"] + RNG.normal(0, 0.5, moving.sum())).clip(0)
    lon, lat = geo.to_wgs(df.x.to_numpy(), df.y.to_numpy())
    out = pd.DataFrame(dict(recording_id=df.recording_id, t_s=df.t_s.round(1),
                            lon=np.round(lon, 7), lat=np.round(lat, 7),
                            speed_kmh=df.speed_kmh.round(2), speed_limit=df.speed_limit))
    out.to_csv(cfg.POSITIONS_CSV, sep=";", index=False)
    print(f"U-turns placed: {len(PLANTED_XY)}")
    planted = pd.DataFrame(PLANTED_XY, columns=["recording_id", "x", "y"])
    lon, lat = geo.to_wgs(planted.x.to_numpy(), planted.y.to_numpy())
    pd.DataFrame(dict(recording_id=planted.recording_id, lon=np.round(lon, 7), lat=np.round(lat, 7))).to_csv(
        cfg.DATA_DIR / "synthetic_uturns.csv", sep=";", index=False)
    print(f"Written {len(out)} positions in {out.recording_id.nunique()} recordings to {cfg.POSITIONS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
