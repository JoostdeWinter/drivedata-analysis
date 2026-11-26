"""Drawing of the road-coverage map (Figure 3).

Road geometry is resampled along a spline, driven segments are coloured by the
number of rides on a logarithmic scale, every road is drawn as a thin hairline,
and U-turn candidates are shown as arrows pointing at their location.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config as cfg


def resample_spline(coords, step: float = 3.0) -> np.ndarray:
    """Resample a polyline along a cubic spline at fixed intervals, in metres.

    Removes the angular joints that appear when raw graph vertices are drawn at
    a wide line width. Returns the input unchanged when it is too short to fit
    a spline.
    """
    from scipy.interpolate import splev, splprep

    pts = np.asarray(coords, dtype=float)
    if len(pts) < 2:
        return pts
    steps = np.sqrt((np.diff(pts, axis=0) ** 2).sum(axis=1))
    pts = pts[np.concatenate([[True], steps > 1e-3])]
    if len(pts) < 2:
        return pts
    total = steps[steps > 1e-3].sum()
    if total < step:
        return pts
    order = min(3, len(pts) - 1)
    n_new = max(int(total / step) + 1, 3)
    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0, k=order)
        xs, ys = splev(np.linspace(0, 1, n_new), tck)
        return np.stack([xs, ys], axis=1)
    except Exception:
        return pts


def colourbar_ticks(vmin: int, vmax: int, min_ratio: float | None = None) -> list:
    """Integer ticks for a logarithmic colour bar, ending at the maximum.

    A pool tick within min_ratio of the maximum is dropped so the top two
    labels cannot overprint each other.
    """
    if min_ratio is None:
        min_ratio = cfg.FIG3_TICK_MIN_RATIO
    pool = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200]
    ticks = [t for t in pool if vmin <= t <= vmax and vmax / t >= min_ratio]
    ticks.append(vmax)
    return ticks


def near_groups(xy: np.ndarray, radius_m: float) -> list[list[int]]:
    """Indices of points that lie within radius_m of one another.

    Every point keeps its own entry; the grouping only records which points are
    close enough that their arrows need to be fanned apart.
    """
    groups: list[list[int]] = []
    centres: list[np.ndarray] = []
    for i, point in enumerate(xy):
        for j, centre in enumerate(centres):
            if np.hypot(*(point - centre)) <= radius_m:
                groups[j].append(i)
                n = len(groups[j])
                centres[j] = centre + (point - centre) / n
                break
        else:
            groups.append([i])
            centres.append(point.astype(float))
    return groups


def arrow_offsets(xy: np.ndarray, offset_m: float, min_sep_m: float,
                  group_radius_m: float | None = None):
    """Tail positions for one callout arrow per point.

    Points far from any other get a tail at offset_m in a direction chosen to
    stay clear of earlier tails and of other points. Points lying within
    group_radius_m of one another are too close for that search to separate
    them, so their tails are fanned: directions spread evenly over the full
    circle and lengths alternate, which keeps the arrows of a dense group
    distinguishable instead of radiating from one spot.
    """
    if group_radius_m is None:
        group_radius_m = cfg.FIG3_CLUSTER_M
    xy = np.asarray(xy, dtype=float)
    tails = np.zeros_like(xy)
    placed: list[np.ndarray] = []

    for group in near_groups(xy, group_radius_m):
        if len(group) > 1:
            centre = xy[group].mean(axis=0)
            base = np.deg2rad((group[0] * 53) % 360)
            for rank, i in enumerate(group):
                angle = base + 2 * np.pi * rank / len(group)
                length = offset_m * (1.0 + cfg.FIG3_FAN_STAGGER * (rank % 2))
                tails[i] = centre + length * np.array([np.sin(angle),
                                                       np.cos(angle)])
                placed.append(tails[i])
            continue

        i = group[0]
        point = xy[i]
        best, best_score = None, -np.inf
        for attempt in range(24):
            angle = np.deg2rad((i * 73 + attempt * 15) % 360)
            tail = point + offset_m * np.array([np.sin(angle), np.cos(angle)])
            near_tail = min((np.hypot(*(tail - o)) for o in placed), default=np.inf)
            near_tip = min((np.hypot(*(tail - q)) for j, q in enumerate(xy)
                            if j != i), default=np.inf)
            score = min(near_tail, near_tip)
            if score >= min_sep_m:
                best = tail
                break
            if score > best_score:
                best, best_score = tail, score
        placed.append(best)
        tails[i] = best
    return tails


def draw(ax, fig, geoms, physical_key, seg_counts, uturns_xy, anchor,
         n_shown: int, count_label: str, uturn_label: str, anchor_label: str,
         arrow_colour: str | None = None, ring_colour: str | None = None):
    """Draw the network, the traversed segments, the manoeuvres and the centre.

    seg_counts maps a physical segment id to a count of the unit being plotted,
    rides. count_label names that unit on the colour bar;
    uturn_label and anchor_label name the two legend entries. Which manoeuvres
    are passed in, and which are held back, is decided by the caller.

    Returns the drawn segment geometries and any further points that must stay
    inside the frame, so the extent can be cropped to what is actually drawn.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    arrow_colour = arrow_colour or cfg.FIG3_ARROW_COLOUR
    ring_colour = ring_colour or cfg.FIG3_RING_COLOUR
    driven = set(seg_counts)
    vmax = max(2, max(seg_counts.values()) if seg_counts else 2)
    base = plt.get_cmap("Reds")
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "Reds_trunc", base(np.linspace(cfg.FIG3_COLOUR_FLOOR, 1.0, 256)))
    norm = mcolors.LogNorm(vmin=1, vmax=vmax)

    ax.set_facecolor(cfg.FIG3_LAND_COLOUR)
    ax.add_collection(LineCollection(
        [np.asarray(g.coords) for g in geoms.values()],
        colors=cfg.FIG3_UNDRIVEN_COLOUR, linewidths=cfg.FIG3_UNDRIVEN_WIDTH,
        alpha=cfg.FIG3_UNDRIVEN_ALPHA, zorder=2))

    segments, colours, seen = [], [], set()
    for (u, v, k), geom in geoms.items():
        key = physical_key(u, v, k)
        if key not in driven or key in seen:
            continue
        seen.add(key)
        pts = resample_spline(np.asarray(geom.coords), cfg.FIG3_RESAMPLE_M)
        if len(pts) < 2:
            continue
        segments.append(pts)
        colours.append(cmap(norm(min(seg_counts[key], vmax))))
    ax.add_collection(LineCollection(
        segments, colors=colours, linewidths=cfg.FIG3_DRIVEN_WIDTH,
        capstyle="round", joinstyle="round", alpha=0.95, zorder=3))

    extras = [np.asarray([anchor], dtype=float)]
    if len(uturns_xy):
        # One arrow per manoeuvre, so the tips stay the road-projected event
        # locations and the legend count matches the number of arrows.
        tips = np.asarray(uturns_xy, dtype=float)
        # Arrow lengths scale with the map extent, so that the arrows have the
        # same size on the page whatever area the rides cover.
        allxy = np.vstack(segments + [tips, np.asarray([anchor], dtype=float)])
        extent = max(np.ptp(allxy[:, 0]), np.ptp(allxy[:, 1])) + 2 * cfg.FIG3_MARGIN_M
        scale = extent / cfg.FIG3_REFERENCE_EXTENT_M
        tails = arrow_offsets(tips, cfg.FIG3_ARROW_TAIL_M * scale,
                              cfg.FIG3_ARROW_MIN_SEP_M * scale,
                              cfg.FIG3_CLUSTER_M * scale)
        extras += [tips, tails]
        for tip, tail in zip(tips, tails):
            ax.add_patch(FancyArrowPatch(
                tuple(tail), tuple(tip), arrowstyle="-|>",
                mutation_scale=cfg.FIG3_ARROW_HEAD,
                linewidth=cfg.FIG3_ARROW_WIDTH,
                color=arrow_colour, shrinkA=0, shrinkB=0, zorder=12))

    ax.scatter([anchor[0]], [anchor[1]], s=cfg.FIG3_RING_SIZE, marker="o",
               facecolor="none", edgecolor=ring_colour,
               linewidth=cfg.FIG3_RING_WIDTH, zorder=13)

    handles = []
    if n_shown:
        # A stem with a head at its end, so the legend shows the arrow that is
        # drawn on the map rather than a bare triangle.
        handles.append(Line2D([0, 1], [0, 0], color=arrow_colour,
                              linewidth=cfg.FIG3_ARROW_WIDTH,
                              marker=">", markevery=[1],
                              markerfacecolor=arrow_colour,
                              markeredgecolor=arrow_colour,
                              markersize=cfg.FIG3_LEGEND_ARROW_HEAD,
                              label=f"{uturn_label} (n = {n_shown})"))
    handles.append(Line2D([0], [0], marker="o", color="none",
                          markerfacecolor="none", markeredgecolor=ring_colour,
                          markeredgewidth=3, markersize=14, label=anchor_label))
    ax.legend(handles=handles, fontsize=cfg.FIG3_LEGEND_FONTSIZE,
              loc="upper right", framealpha=0.92)

    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    bar = fig.colorbar(mappable, ax=ax, shrink=0.55, pad=0.02,
                       ticks=colourbar_ticks(1, vmax))
    bar.ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%d"))
    bar.ax.minorticks_off()
    bar.set_label(count_label, fontsize=cfg.FIG3_LABEL_FONTSIZE)
    bar.ax.tick_params(labelsize=cfg.FIG3_TICK_FONTSIZE)
    return segments, np.vstack(extras)


def finish_axes(ax, anchor, segments, extras=None,
                step: float | None = None) -> None:
    """Extent, kilometre ticks relative to the centre, labels and aspect.

    The frame is cropped to what is drawn, the traversed segments together with
    any extra points, plus FIG3_MARGIN_M. Areas of the network that no ride or
    ride reached fall outside the frame.
    """
    import matplotlib.pyplot as plt

    if step is None:
        step = cfg.FIG3_TICK_STEP_M
    parts = list(segments) if segments else []
    if extras is not None and len(extras):
        parts.append(np.asarray(extras, dtype=float))
    allxy = np.vstack(parts) if parts else np.empty((0, 2))
    ax.set_xlim(allxy[:, 0].min() - cfg.FIG3_MARGIN_M,
                allxy[:, 0].max() + cfg.FIG3_MARGIN_M)
    ax.set_ylim(allxy[:, 1].min() - cfg.FIG3_MARGIN_M,
                allxy[:, 1].max() + cfg.FIG3_MARGIN_M)
    for setter, getter, a in ((ax.set_xticks, ax.get_xlim, anchor[0]),
                              (ax.set_yticks, ax.get_ylim, anchor[1])):
        lo, hi = getter()
        setter(np.arange(a + step * np.ceil((lo - a) / step), hi, step))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _p: f"{(v - anchor[0]) / 1000.0:+.0f}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _p: f"{(v - anchor[1]) / 1000.0:+.0f}"))
    ax.set_xlabel("km E of location centre", fontsize=cfg.FIG3_LABEL_FONTSIZE)
    ax.set_ylabel("km N of location centre", fontsize=cfg.FIG3_LABEL_FONTSIZE)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=cfg.FIG3_TICK_FONTSIZE)


def render(path, geoms, physical_key, seg_counts, uturns_xy, anchor, n_shown):
    """Write the map to path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=cfg.FIG3_FIGSIZE, facecolor="white")
    drawn, extras = draw(ax, fig, geoms, physical_key, seg_counts, uturns_xy,
                         anchor, n_shown,
                         count_label="Number of rides per road segment (log scale)",
                         uturn_label="U-turn", anchor_label="Location centre")
    finish_axes(ax, anchor, drawn, extras)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
