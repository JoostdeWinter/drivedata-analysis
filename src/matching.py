"""Road geometry and nearest-edge assignment.

Two road identifiers are derived from the matched edge:

  OSM way id           the osmid attribute of the matched edge. The U-turn
                       detector uses it to test whether both flanks of a
                       manoeuvre lie on the same road.
  physical segment id  (min(u, v), max(u, v), key). Merges the two stored
                       directions of one road segment and is used for the
                       ride counts per segment in Figure 3.
"""
from __future__ import annotations

import numpy as np

import config as cfg


def physical_segment_id(u: int, v: int, k: int) -> tuple[int, int, int]:
    """Direction-independent id that keeps parallel links distinct."""
    return (min(u, v), max(u, v), k)


class RoadGeometry:
    """Projected geometry of every directed edge of the road network."""

    def __init__(self, graphml_path=None):
        import osmnx as ox
        from shapely import STRtree

        graph = ox.load_graphml(graphml_path or cfg.ROAD_GRAPHML)
        edges = ox.convert.graph_to_gdfs(graph, nodes=False).to_crs(cfg.CRS_RD)
        keys, geoms, osmid = [], [], {}
        for (u, v, k) in sorted(edges.index, key=lambda t: (int(t[0]), int(t[1]), int(t[2]))):
            geom = edges.loc[(u, v, k), "geometry"]
            if geom is None or geom.is_empty:
                continue
            keys.append((int(u), int(v), int(k)))
            geoms.append(geom)
        for u, v, k, data in graph.edges(keys=True, data=True):
            value = data.get("osmid")
            if isinstance(value, (list, tuple)):
                value = value[0] if len(value) else None
            osmid[(int(u), int(v), int(k))] = value
        self.uvk = np.asarray(keys, dtype=np.int64)
        self.geometries = geoms
        self.by_key = dict(zip(keys, geoms))
        self.osmid = osmid
        self.tree = STRtree(geoms)


def assign_edges(geometry: RoadGeometry, x, y) -> np.ndarray:
    """Nearest edge (u, v, key) per point, (-1, -1, -1) for invalid points.

    Exact ties are broken by the lexicographically smallest physical segment id,
    so the result does not depend on the order in which edges were indexed.
    """
    from shapely import points as shapely_points

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = np.full((len(x), 3), -1, dtype=np.int64)
    usable = np.isfinite(x) & np.isfinite(y)
    if not usable.any():
        return out
    idx_usable = np.flatnonzero(usable)
    pts = shapely_points(x[usable], y[usable])
    input_idx, tree_idx = geometry.tree.query_nearest(pts, all_matches=True,
                                                      return_distance=False)
    uvk = geometry.uvk
    order = np.lexsort((tree_idx, input_idx))
    input_idx, tree_idx = input_idx[order], tree_idx[order]
    starts = np.flatnonzero(np.r_[True, input_idx[1:] != input_idx[:-1]])
    ends = np.r_[starts[1:], len(input_idx)]
    for s, e in zip(starts, ends):
        cand = tree_idx[s:e]
        if len(cand) == 1:
            best = cand[0]
        else:
            best = min(cand, key=lambda i: (physical_segment_id(*uvk[i]),
                                            tuple(int(c) for c in uvk[i])))
        out[idx_usable[input_idx[s]]] = uvk[best]
    return out
