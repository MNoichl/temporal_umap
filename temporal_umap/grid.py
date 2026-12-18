"""Time grid lines over a finished embedding.

The pull towards time is soft, so time does not run evenly across the map: a cluster may sit a little early or late
on x. The grid lines show where a given time lies locally. A smooth surface x = f(time rank, y), increasing in the
rank, is fitted to the finished coordinates; the lines of equal time are drawn from it, together with unlabelled
cross lines at right angles to them. The lines fade where there are no points. The embedding itself is not changed.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from scipy.optimize import isotonic_regression
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

TIME_BANDWIDTH = .065
Y_BANDWIDTH = .075


def time_ranks(time):
    """Midranks keep tied dates together and match the evaluation convention."""
    time = np.asarray(time, dtype=float)
    return (rankdata(time, method="average") - .5) / len(time)


def time_cuts(time, values=None):
    """The time values that get a line: `values`, or round steps chosen from the range of `time`."""
    time = np.asarray(time, dtype=float)
    unique, first = np.unique(time, return_index=True)
    ranks = time_ranks(time)[first]
    low, high = unique[[0, -1]]
    if values is None:
        span = max(high - low, 1e-12)
        scale = 10 ** np.floor(np.log10(span / 5))
        step = next(v * scale for v in (1, 2, 5, 10) if v * scale >= span / 6)
        values = np.arange(np.ceil(low / step) * step, high + step * 1e-8, step)
    return [dict(value=float(value), quantile=float(np.interp(value, unique, ranks)),
                 label=f"{value:g}") for value in values if low <= value <= high]


class OrderedTimeChart:
    """Smooth ordered conditional x field, with derivatives in raw units."""

    def __init__(self, xy, ranks):
        self.u = np.linspace(0, 1, 97)
        ylo, yhi = np.quantile(xy[:, 1], [.002, .998])
        pad = (yhi - ylo) * .06
        self.y = np.linspace(ylo - pad, yhi + pad, 97)
        self.span = np.ptp(self.y)
        self.slope = float(np.cov(ranks, xy[:, 0], ddof=0)[0, 1] / ranks.var())
        self.intercept = float(xy[:, 0].mean() - self.slope * ranks.mean())
        residual = xy[:, 0] - (self.intercept + self.slope * ranks)
        wu = np.exp(-.5 * ((ranks[:, None] - self.u) / TIME_BANDWIDTH) ** 2)
        wy = np.exp(-.5 * ((xy[:, 1, None] - self.y) / (self.span * Y_BANDWIDTH)) ** 2)
        self.mass = wy.T @ wu
        prior = .012 * float(self.mass.max())
        baseline = self.intercept + self.slope * self.u[None, :]
        raw = baseline + (wy.T @ (wu * residual[:, None])) / (self.mass + prior)
        minimum_slope = .12 * self.slope
        ordered = np.array([
            isotonic_regression(row - minimum_slope * self.u, weights=weight + prior).x
            + minimum_slope * self.u for row, weight in zip(raw, self.mass)])
        self.x = baseline + gaussian_filter(ordered - baseline, sigma=(1.4, 1.2), mode="nearest")
        self.spline = PchipInterpolator(self.u, self.x, axis=1, extrapolate=False)
        self.derivative = self.spline.derivative()

    def _blend(self, values, ordinate):
        position = (np.asarray(ordinate) - self.y[0]) / (self.y[1] - self.y[0])
        index = np.floor(position).astype(int)
        t = position - index
        ids = np.clip(np.asarray([index - 1, index, index + 1, index + 2]), 0, len(self.y) - 1)
        weights = np.asarray([(1-t)**3, 3*t**3-6*t*t+4,
                              -3*t**3+3*t*t+3*t+1, t**3]) / 6
        derivatives = np.asarray([-.5*(1-t)**2, 1.5*t*t-2*t,
                                  -1.5*t*t+t+.5, .5*t*t]) / (self.y[1] - self.y[0])
        selected = values[ids] if values.ndim == 1 else values[ids, np.arange(np.size(ordinate))]
        return np.sum(weights * selected, axis=0), np.sum(derivatives * selected, axis=0)

    def evaluate(self, rank, ordinate):
        """Return x, dx/drank, dx/dy; nonnegative y blending preserves order."""
        rank, ordinate = np.asarray(rank), np.asarray(ordinate)
        shape = np.broadcast_shapes(rank.shape, ordinate.shape)
        if rank.ndim:
            rank, ordinate = [np.broadcast_to(value, shape).ravel() for value in (rank, ordinate)]
        x, dy = self._blend(self.spline(rank), ordinate)
        du, _ = self._blend(self.derivative(rank), ordinate)
        return tuple(np.asarray(value).reshape(shape) for value in (x, du, dy))

    def cross_velocity(self, rank, ordinate):
        # With x=f(u,y), a constant-u tangent is (f_y,1). Taking
        # dy/du=-f_u*f_y/(1+f_y**2) makes their dot product zero.
        _, du, dy = self.evaluate(rank, ordinate)
        return -du * dy / (1 + dy * dy)

    def cross_lines(self):
        starts = np.linspace(self.y[0] + .025*self.span, self.y[-1] - .025*self.span, 14)

        def trace(end):
            paths = [[] for _ in starts]
            v = starts.copy()
            active = np.ones(len(starts), dtype=bool)
            times = np.linspace(.5, end, 251)
            for i, u in enumerate(times):
                active &= (v >= self.y[0]) & (v <= self.y[-1])
                if not active.any():
                    break
                # Inactive curves stop at the chart boundary, without reentry.
                v = np.clip(v, self.y[0], self.y[-1])
                x, _, _ = self.evaluate(u, v)
                for j in np.flatnonzero(active):
                    paths[j].append([float(x[j]), float(v[j])])
                if i == len(times) - 1:
                    break
                dt = times[i+1] - u
                a = self.cross_velocity(u, v)
                b = self.cross_velocity(u + dt/2, v + dt*a/2)
                c = self.cross_velocity(u + dt/2, v + dt*b/2)
                d = self.cross_velocity(u + dt, v + dt*c)
                v += dt * (a + 2*b + 2*c + d) / 6
            return paths

        left, right = trace(0), trace(1)
        return [np.asarray(a[::-1] + b[1:]) for a, b in zip(left, right) if len(a) + len(b) > 4]


def _support_function(xy):
    tree = cKDTree(xy)
    sample = np.random.default_rng(42).choice(len(xy), min(2048, len(xy)), replace=False)
    reference = float(np.quantile(tree.query(xy[sample], k=min(33, len(xy)))[0][:, -1], .8))
    scale = max(2.5 * reference, np.linalg.norm(np.ptp(xy, axis=0)) * 1e-6)

    def support(points):
        distance = tree.query(points, k=min(32, len(xy)))[0][:, -1]
        return np.exp(-.5 * (distance / scale) ** 2)

    return support


def _curve(points, support, **metadata):
    return dict(**metadata, xy=np.asarray(points).tolist(), support=support(points).tolist())


def _local_contours(xy, ranks, cuts, support):
    """Fallback: locally smoothed rank contours, without an ordered mesh."""
    import contourpy

    low, high = np.quantile(xy, [.002, .998], axis=0)
    pad = (high - low) * .06
    edges = [np.linspace(a-p, b+p, 98) for a, b, p in zip(low, high, pad)]
    mass = np.histogram2d(*xy.T, bins=edges)[0]
    weighted = np.histogram2d(*xy.T, bins=edges, weights=ranks)[0]
    sigma = (TIME_BANDWIDTH * 97, Y_BANDWIDTH * 97)
    mass = gaussian_filter(mass, sigma=sigma, mode="constant")
    weighted = gaussian_filter(weighted, sigma=sigma, mode="constant")
    field = np.ma.array(weighted / np.maximum(mass, 1e-12), mask=mass < .01*mass.max())
    contour = contourpy.contour_generator(x=(edges[0][:-1] + edges[0][1:])/2,
        y=(edges[1][:-1] + edges[1][1:])/2, z=field.T, line_type="Separate")
    return [_curve(points, support, **cut) for cut in cuts
            for points in contour.lines(cut["quantile"]) if len(points) > 2]


def build_grid(xy, time, values=None):
    """Fit the grid of an embedding `xy` (N, 2) with times `time` (N,). Returns (curves, fitted surface or None).

    `values` are the times that get a line (default: round steps). If time is not ordered from left to right well
    enough for the surface, plain contours of smoothed time are returned instead (mode "local_time_contours").
    """
    xy, time = np.asarray(xy, dtype=float), np.asarray(time, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or time.shape != (len(xy),):
        raise ValueError("Expected (N,2) coordinates and (N,) dates")
    if len(xy) < 3 or not np.isfinite(xy).all() or not np.isfinite(time).all():
        raise ValueError("Time grids require at least three finite observations")
    ranks = time_ranks(time)
    cuts = time_cuts(time, values)
    method = dict(kind="Ordered conditional time chart", time_kernel_bandwidth=TIME_BANDWIDTH,
        y_kernel_fraction_of_span=Y_BANDWIDTH, coordinates_changed=False,
        cross_lines="Unlabelled geometric guides, orthogonal in original map coordinates",
        support="Local data support, not statistical confidence",
        rank_definition="(average rank - 0.5) / N; tied dates retain equal rank",
        prior_weight_fraction_of_peak=.012, minimum_slope_fraction=.12)
    result = dict(available=False, mode="unavailable", decades=[], cross=[], method=method)
    if np.ptp(time) == 0 or np.any(np.ptp(xy, axis=0) <= 1e-12):
        method["reason"] = "Constant time or degenerate embedding axis"
        return result, None
    correlation = float(spearmanr(ranks, xy[:, 0]).statistic)
    method["rank_x_spearman"] = correlation
    support = _support_function(xy)

    def fallback(reason):
        method.update(kind="Local time-rank contours", reason=reason)
        return dict(result, mode="local_time_contours",
                    decades=_local_contours(xy, ranks, cuts, support)), None

    if correlation < .5:
        return fallback("Time is insufficiently ordered left to right (Spearman < 0.5)")
    chart = OrderedTimeChart(xy, ranks)
    min_du = float(chart.derivative(np.linspace(0, 1, 801)).min())
    if min_du <= 0:
        return fallback("The smooth time chart is not strictly ordered")
    dense_y = np.linspace(chart.y[0], chart.y[-1], 401)
    decades = [_curve(np.column_stack([chart.evaluate(cut["quantile"], dense_y)[0], dense_y]),
                      support, **cut) for cut in cuts]
    paths = chart.cross_lines()
    separation = []
    for a, b in zip(paths, paths[1:]):
        if np.any(np.diff(a[:, 0]) <= 0) or np.any(np.diff(b[:, 0]) <= 0):
            return fallback("Orthogonal trajectories fold under numerical integration")
        low, high = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
        if high > low:
            xs = np.linspace(low, high, 501)
            separation.append(float(np.min(np.interp(xs, b[:, 0], b[:, 1])
                                             - np.interp(xs, a[:, 0], a[:, 1]))))
    min_separation = min(separation, default=chart.span)
    if min_separation / chart.span < .001:
        return fallback("Cross-lines compress below 0.1% of the vertical span")
    predicted = chart.evaluate(ranks, xy[:, 1])[0]
    method.update(minimum_dx_drank=min_du, minimum_cross_curve_separation=min_separation,
        conditional_x_fit_rmse=float(np.sqrt(np.mean((predicted - xy[:, 0])**2))),
        fitted_y_range=chart.y[[0, -1]].tolist(), global_slope=chart.slope,
        cross_line_count=len(paths), time_line_count=len(decades))
    result.update(available=True, mode="ordered", decades=decades,
                  cross=[_curve(points, support) for points in paths])
    return result, dict(rank=chart.u, y=chart.y, x=chart.x, local_mass=chart.mass)


def draw_grid(ax, grid, labels=True, max_labels=4, label_size=6):
    """Draw a grid fitted by `build_grid` on the matplotlib axes `ax`. The lines fade where there are no points,
    and the labels keep clear of the points already plotted."""
    from ._grid_render import draw_grid as render
    return render(ax, grid, labels=labels, max_labels=max_labels, label_size=label_size)


def draw_time_grid(ax, embedding, time, values=None, labels=True, max_labels=4, label_size=6):
    """Fit and draw the time grid of `embedding` on the matplotlib axes `ax`, over points already plotted there.

    Call it after the scatter plot, so that the labels can keep clear of the points. `values` are the times that get
    a labelled line; `max_labels` limits how many of them are labelled. Returns the fitted curves.
    """
    grid, _ = build_grid(embedding, time, values=values)
    draw_grid(ax, grid, labels=labels, max_labels=max_labels, label_size=label_size)
    return grid
