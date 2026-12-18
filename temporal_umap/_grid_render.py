"""Fitted guides with nearby, jointly aligned labels clear of plotted points."""

import numpy as np
from scipy.spatial import cKDTree
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox, IdentityTransform

COLOR = "#59646c"
STROKES = {"cross": (.32, .35), "decades": (.62, .5)}
LABEL_PAD = 2  # minimum clearance from marker edges, in points


class PointObstacles:
    """Visible scatter marker bounds in the current renderer's coordinates."""

    def __init__(self, ax, renderer):
        positions, radii = [], []
        for collection in ax.collections:
            if not isinstance(collection, PathCollection) or not collection.get_visible():
                continue
            offsets = np.ma.filled(collection.get_offsets(), np.nan)
            points = collection.get_offset_transform().transform(offsets)
            sizes = np.resize(collection.get_sizes(), len(points))
            widths = np.resize(collection.get_linewidths(), len(points))
            # Include marker shape and stroke, including large highlight rings.
            extent = max((np.abs(path.vertices).max() for path in collection.get_paths()), default=.5)
            radius = renderer.points_to_pixels(extent*np.sqrt(sizes) + widths/2)
            visible = np.isfinite(points).all(1) & np.isfinite(radius)
            if collection.get_clip_on():
                visible &= ((points[:, 0] >= ax.bbox.x0-radius) &
                            (points[:, 0] <= ax.bbox.x1+radius) &
                            (points[:, 1] >= ax.bbox.y0-radius) &
                            (points[:, 1] <= ax.bbox.y1+radius))
            positions.extend(points[visible]); radii.extend(radius[visible])
        self.points = np.asarray(positions).reshape(-1, 2)
        self.radii = np.asarray(radii)
        self.tree = cKDTree(self.points) if len(self.points) else None
        self.max_radius = float(self.radii.max()) if len(self.radii) else 0.

    def overlaps(self, box, clearance=0):
        if self.tree is None:
            return False
        center = np.array([(box.x0+box.x1)/2, (box.y0+box.y1)/2])
        reach = np.hypot(box.width, box.height)/2+self.max_radius+clearance
        ids = self.tree.query_ball_point(center, reach)
        points, radius = self.points[ids], self.radii[ids]+clearance
        return bool(np.any((points[:, 0]+radius >= box.x0) &
                           (points[:, 0]-radius <= box.x1) &
                           (points[:, 1]+radius >= box.y0) &
                           (points[:, 1]-radius <= box.y1)))


def _blockers(ax, renderer):
    texts = [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(),
             *ax.get_yticklabels(), *ax.texts, *ax.figure.texts]
    texts += [text for other in ax.figure.axes if other is not ax for text in other.texts]
    boxes = [text.get_window_extent(renderer) for text in texts
             if text.get_visible() and text.get_text()]
    boxes += [other.bbox for other in ax.figure.axes
              if other is not ax and other.get_visible() and other.has_data()]
    boxes += [other.get_legend().get_window_extent(renderer) for other in ax.figure.axes
              if other.get_legend() is not None]
    boxes += [legend.get_window_extent(renderer) for legend in ax.figure.legends]
    boxes += [artist.get_window_extent(renderer) for artist in ax.artists
              if artist.get_visible() and artist.get_gid() == "map-coordinate-key"]
    return boxes


def _annotation(ax, label, center, size, rotation):
    position = ax.transAxes.inverted().transform(center)
    annotation = Annotation(label, position, xycoords="axes fraction",
        ha="center", va="center", rotation=rotation, fontsize=size, color=COLOR,
        annotation_clip=False, clip_on=False,
        bbox=dict(facecolor="white", edgecolor="none", alpha=.92, pad=.12))
    annotation.axes = ax
    annotation.set_figure(ax.figure)
    return annotation


def _spread_labels(anchors, widths, lower, upper, gap):
    """Closest ordered centers with minimum text spacing, in display units.

    Subtracting cumulative required spacings turns the problem into isotonic
    least squares. Pool adjacent violations, then apply the shared end bounds.
    This moves crowded labels together, instead of pushing each independently.
    """
    offsets = np.r_[0., np.cumsum((widths[:-1]+widths[1:])/2+gap)]
    lo, hi = lower+widths[0]/2, upper-widths[-1]/2-offsets[-1]
    if lo > hi:
        return None
    blocks = []
    for index, value in enumerate(anchors-offsets):
        blocks.append([index, index+1, float(value), 1])
        while len(blocks) > 1 and blocks[-2][2] > blocks[-1][2]:
            right, left = blocks.pop(), blocks.pop()
            weight = left[3]+right[3]
            blocks.append([left[0], right[1],
                           (left[2]*left[3]+right[2]*right[3])/weight, weight])
    centers = np.empty(len(anchors))
    for start, end, mean, _ in blocks:
        centers[start:end] = np.clip(mean, lo, hi)
    return centers+offsets


def _aligned_labels(ax, curves, obstacles, blockers, renderer, size):
    """Place an ordered family on one common row near the data envelope.

    The dominant curve direction selects a horizontal row or vertical column.
    Try the upper/right side first and the opposite side only as a whole. All
    labels share the same outward coordinate, including after display stretch.
    """
    paths = [ax.transData.transform(curve["xy"]) for curve in curves]
    if any(len(path) < 2 for path in paths):
        return None
    directions = np.argsort(-np.abs(np.median([path[-1]-path[0] for path in paths], axis=0)))
    normal = next((int(axis) for axis in directions
        if all(np.all(np.diff(path[:, axis]) >= -1e-7) or
               np.all(np.diff(path[:, axis]) <= 1e-7) for path in paths)), None)
    if normal is None:
        return None
    along = 1-normal
    rotation = 0 if normal == 1 else 90
    probes = [_annotation(ax, curve["label"], ax.bbox.get_points().mean(0), size, rotation)
              for curve in curves]
    boxes = [probe.get_window_extent(renderer) for probe in probes]
    padding = renderer.points_to_pixels(.8)
    clearance = renderer.points_to_pixels(LABEL_PAD)
    widths = np.array([box.width if along == 0 else box.height for box in boxes])+2*padding
    half_height = max(box.height if normal == 1 else box.width for box in boxes)/2+padding
    bounds = ax.bbox.get_points()
    lower, upper = bounds[0, along]+clearance, bounds[1, along]-clearance
    point_bounds = (np.column_stack([obstacles.points[:, normal]-obstacles.radii,
                                     obstacles.points[:, normal]+obstacles.radii])
                    if len(obstacles.points) else np.concatenate(paths)[:, [normal, normal]])
    for sign in (1, -1):
        edge = float(point_bounds.max() if sign == 1 else point_bounds.min())
        for extra in (0, 2, 4, 7, 10, 14):
            rail = edge+sign*(clearance+half_height+renderer.points_to_pixels(extra))
            # Intersect each fitted curve with the inner edge of the label row.
            # Clamp at its endpoint; any extra connection is a geometric guide.
            inner = rail-sign*half_height
            connection = inner-sign*renderer.points_to_pixels(3)
            anchors = []
            for path in paths:
                path = path[np.argsort(path[:, normal])]
                anchor = np.empty(2)
                anchor[normal] = np.clip(connection, path[0, normal], path[-1, normal])
                anchor[along] = np.interp(anchor[normal], path[:, normal], path[:, along])
                anchors.append(anchor)
            anchors = np.array(anchors)
            order = np.argsort(anchors[:, along], kind="stable")
            centers = _spread_labels(anchors[order, along], widths[order], lower, upper,
                                     renderer.points_to_pixels(3))
            if centers is None:
                continue
            positions = np.empty((len(curves), 2))
            positions[:, normal] = rail
            positions[order, along] = centers
            annotations = [_annotation(ax, curve["label"], position, size, rotation)
                           for curve, position in zip(curves, positions)]
            placed = [text.get_window_extent(renderer).padded(padding) for text in annotations]
            if any(obstacles.overlaps(box, clearance) or
                   any(box.padded(clearance/2).overlaps(other) for other in blockers) or
                   not ax.figure.bbox.contains(box.x0, box.y0) or
                   not ax.figure.bbox.contains(box.x1, box.y1) for box in placed):
                continue
            leaders = []
            for anchor, position in zip(anchors, positions):
                end = position.copy()
                end[normal] -= sign*half_height
                if np.linalg.norm(anchor-end) > renderer.points_to_pixels(1):
                    leader = Line2D([anchor[0], end[0]], [anchor[1], end[1]],
                        transform=IdentityTransform(), color=COLOR, linewidth=.4,
                        alpha=.65, solid_capstyle="round", clip_on=False)
                    leader.axes = ax
                    leader.set_figure(ax.figure)
                    leaders.append(leader)
            return annotations, leaders, dict(side=("top" if sign == 1 else "bottom")
                if normal == 1 else ("right" if sign == 1 else "left"),
                normal_axis=normal, common_coordinate_pixels=float(rail),
                centers_pixels=positions.tolist(), curve_anchors_pixels=anchors.tolist())
    return None


def _candidates(ax, curve, obstacles, renderer, size):
    """Search just beyond the local data envelope, on either end of a curve.

    Display units preserve clearance under stretching, rotation and export DPI.
    No curve is extended to the axes boundary.
    """
    points = ax.transData.transform(curve["xy"])
    if len(points) < 2:
        return []
    probe = _annotation(ax, curve["label"], ax.bbox.get_points().mean(0), size, 0)
    box = probe.get_window_extent(renderer)
    clearance = renderer.points_to_pixels(LABEL_PAD)
    if obstacles.tree is not None:
        distance, index = cKDTree(points).query(obstacles.points)
        near = distance <= max(box.width, box.height)/2+obstacles.radii+clearance
        covered = index[near]
    else:
        covered = np.flatnonzero(np.asarray(curve["support"]) >= .1)
    if not len(covered):
        return []
    closed = np.allclose(points[0], points[-1], atol=1e-6, rtol=0)
    if closed:
        ends = [(int(np.argmax(points[:, 1])), np.array([0., 1.])),
                (int(np.argmin(points[:, 1])), np.array([0., -1.]))]
    else:
        lo, hi = int(covered.min()), int(covered.max())
        ends = []
        for index, sign in ((hi, 1), (lo, -1)):
            ahead, behind = min(index+3, len(points)-1), max(index-3, 0)
            direction = sign*(points[ahead]-points[behind])
            length = np.linalg.norm(direction)
            if length > 1e-8:
                ends.append((index, direction/length))
    ends.sort(key=lambda end: (-end[1][1], -end[1][0]))
    candidates = []
    for index, direction in ends:
        rotation = 90 if abs(direction[0]) > abs(direction[1]) else 0
        width, height = (box.height, box.width) if rotation else (box.width, box.height)
        half_extent = (abs(direction[0])*width+abs(direction[1])*height)/2
        # A 2 pt initial gap and at most 14 pt additional displacement.
        for extra in (0, 2, 4, 7, 10, 14):
            center = points[index]+direction*(half_extent+clearance+renderer.points_to_pixels(extra))
            candidates.append(_annotation(ax, curve["label"], center, size, rotation))
    return candidates


class GridLabels(Artist):
    """Place dates near actual data using the final renderer's marker bounds."""

    def __init__(self, ax, grid, labels, max_labels, label_size):
        super().__init__()
        self.target, self.grid = ax, grid
        self.labels, self.max_labels, self.label_size = labels, max_labels, label_size
        self.annotations = []
        self.leaders = []
        self.placement = None
        self.obstacles = None
        self.set_clip_on(False)
        self.set_zorder(4)

    def _layout(self, renderer):
        ax = self.target
        self.annotations = []
        self.leaders = []
        self.placement = None
        if not self.labels:
            return
        self.obstacles = PointObstacles(ax, renderer)
        dates = {}
        for curve in self.grid["decades"]:
            if max(curve["support"], default=0) >= .1:
                dates.setdefault(curve["label"], []).append(curve)
        selected = np.unique(np.linspace(0, len(dates)-1, min(self.max_labels, len(dates))).astype(int))
        blockers, occupied = _blockers(ax, renderer), []
        clearance = renderer.points_to_pixels(LABEL_PAD)
        curves = [max(dates[list(dates)[index]], key=lambda curve: max(curve["support"]))
                  for index in selected]
        if self.grid["mode"] == "ordered" and len(curves) > 1:
            for count in range(len(curves), 1, -1):
                keep = np.unique(np.linspace(0, len(curves)-1, count).astype(int))
                aligned = _aligned_labels(ax, [curves[index] for index in keep],
                    self.obstacles, blockers, renderer, self.label_size)
                if aligned is not None:
                    self.annotations, self.leaders, self.placement = aligned
                    return
            # In a crowded panel, retain one central date rather than scatter
            # independently selected dates over opposite ends of the chart.
            selected = selected[[len(selected)//2]]
        for index in selected:
            curves = dates[list(dates)[index]]
            curves = sorted(curves, key=lambda curve: max(curve["support"]), reverse=True)
            choices = [annotation for curve in curves
                       for annotation in _candidates(ax, curve, self.obstacles, renderer, self.label_size)]
            for annotation in choices:
                box = annotation.get_window_extent(renderer).padded(renderer.points_to_pixels(.8))
                if (self.obstacles.overlaps(box, clearance) or
                        any(box.padded(clearance/2).overlaps(other) for other in occupied+blockers) or
                        not ax.figure.bbox.contains(box.x0, box.y0) or
                        not ax.figure.bbox.contains(box.x1, box.y1)):
                    continue
                self.annotations.append(annotation); occupied.append(box)
                break

    def get_tightbbox(self, renderer=None):
        renderer = renderer or self.target.figure.canvas.get_renderer()
        self._layout(renderer)
        boxes = [annotation.get_window_extent(renderer) for annotation in self.annotations]
        return Bbox.union(boxes) if boxes else Bbox.null()

    def draw(self, renderer):
        self._layout(renderer)
        for leader in self.leaders:
            leader.draw(renderer)
        for annotation in self.annotations:
            annotation.draw(renderer)
        self.stale = False


def draw_grid(ax, grid, labels=True, max_labels=4, label_size=6):
    """Draw fitted curves with support fading and dates clear of actual points."""
    for family, (opacity, width) in STROKES.items():
        segments, colors = [], []
        for curve in grid[family]:
            points, support = np.asarray(curve["xy"]), np.asarray(curve["support"])
            segments.extend(np.stack([points[:-1], points[1:]], axis=1))
            rgba = np.tile(to_rgba(COLOR), (len(points)-1, 1))
            rgba[:, 3] = opacity*np.minimum(support[:-1], support[1:])
            colors.extend(rgba)
        if segments:
            ax.add_collection(LineCollection(segments, colors=colors, linewidths=width,
                antialiaseds=True, zorder=2), autolim=False)
    ax.add_artist(GridLabels(ax, grid, labels, max_labels, label_size))
    return grid["mode"]


def verify_labels(fig, renderer):
    """Check marker clearance, date collisions and canvas bounds at export size."""
    count = 0
    for ax in fig.axes:
        for artist in ax.artists:
            if not isinstance(artist, GridLabels):
                continue
            artist._layout(renderer)
            boxes = [annotation.get_window_extent(renderer).padded(renderer.points_to_pixels(.8))
                     for annotation in artist.annotations]
            if artist.placement is not None:
                centers = np.asarray(artist.placement["centers_pixels"])
                if np.ptp(centers[:, artist.placement["normal_axis"]]) > 1e-6:
                    raise ValueError("Time-grid dates do not share one label row")
            for index, box in enumerate(boxes):
                if (artist.obstacles.overlaps(box, renderer.points_to_pixels(LABEL_PAD)) or
                        any(box.overlaps(other) for other in boxes[index+1:])):
                    raise ValueError("Time-grid dates overlap markers or another date")
                if not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1):
                    raise ValueError("Time-grid date exceeds the figure canvas")
            count += len(boxes)
    return count
