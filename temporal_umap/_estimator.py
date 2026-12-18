"""TemporalUMAP: a UMAP embedding whose horizontal axis is time."""

import numpy as np
from sklearn.base import BaseEstimator

from ._layout import INITS, optimize, start_coordinate, starting_layout, time_targets


def _umap():
    import umap
    import umap.label_prop
    import umap.layouts
    import umap.spectral
    import umap.umap_
    version = tuple(int(part) for part in umap.__version__.split(".")[:2])
    if version != (0, 6) or not hasattr(umap.layouts, "optimize_layout_euclidean_single_epoch_adam"):
        raise ImportError(f"temporal-umap extends the layout routine of umap-learn 0.6 and was written against 0.6.0; found umap-learn {umap.__version__}")
    return umap


class TemporalUMAP(BaseEstimator):
    """UMAP with time on the horizontal axis.

    The neighbour graph and the optimization are umap-learn's. One term is added to the loss: every point is pulled
    towards the place on x that its time gives it. The pull is soft, so that clusters keep their shape and local
    time can bend, and `temporal_weight` sets its strength.

    Parameters
    ----------
    n_neighbors, min_dist, spread, metric, metric_kwds, negative_sample_rate
        As in ``umap.UMAP``. The default of 20 neighbours is the setting of the paper.
    n_epochs : int, default 500
    temporal_weight : float, default 0.2
        Strength of the pull towards time (lambda in the paper). 0 gives UMAP's own optimization from the temporal
        starting layout; large values hold every point strictly to its time slot.
    init : "spectral" (default), "pca", "recursive", or an array (n_samples,)
        Where the points start on y; on x they always start at their time position. "spectral" is the first
        spectral coordinate of the neighbour graph and the setting of the paper. "pca" is the first principal
        component of the data, "recursive" the main direction of umap-learn's recursive initialization. Each is
        scaled to the range [0, 10]. An array gives the y positions directly and is used as it is; a spread of
        the order of 10 fits the scale of the time axis.
    random_state : int or None
        With an integer the result is reproducible, and umap-learn then looks for neighbours on a single thread.

    Attributes
    ----------
    embedding_ : array (n_samples, 2), x is the time axis and runs from early to late
    graph_ : the neighbour graph of umap-learn
    start_ : array (n_samples, 2), the starting layout

    Notes
    -----
    Time is used through its ranks: only the order of the time values matters, and ties are allowed. There is no
    `transform` for new data; the embedding is fitted for the data given. At least 1,025 observations are needed.
    """

    def __init__(self, n_neighbors=20, min_dist=0.1, spread=1.0, metric="euclidean", metric_kwds=None, n_epochs=500,
                 temporal_weight=0.2, negative_sample_rate=5, init="spectral", random_state=None):
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.spread = spread
        self.metric = metric
        self.metric_kwds = metric_kwds
        self.n_epochs = n_epochs
        self.temporal_weight = temporal_weight
        self.negative_sample_rate = negative_sample_rate
        self.init = init
        self.random_state = random_state

    def fit(self, X, time, callback=None):
        """Fit the embedding of `X` (n_samples, n_features) with one time value per row in `time`.

        `callback(epoch, coordinates)`, if given, is called before every epoch and after the last.
        """
        umap = _umap()
        if self.temporal_weight < 0:
            raise ValueError("temporal_weight must not be negative")
        if self.random_state is not None and not isinstance(self.random_state, (int, np.integer)):
            raise ValueError("random_state must be an integer or None")
        time = np.asarray(time)
        if time.ndim != 1 or len(time) != X.shape[0]:
            raise ValueError("time needs one value per row of X")
        if np.issubdtype(time.dtype, np.datetime64):
            time = time.astype("datetime64[ns]").astype(np.int64)
        given = None if isinstance(self.init, str) else np.asarray(self.init, dtype=np.float32)
        if given is None and self.init not in INITS:
            raise ValueError(f"init must be one of {INITS} or an array with one y value per observation")
        if given is not None and (given.shape != (len(time),) or not np.isfinite(given).all()):
            raise ValueError("an init array needs one finite y value per row of X")
        centers, bounds = time_targets(time)
        # transform_mode="graph": the library builds the neighbour graph and stops.
        self.graph_ = umap.UMAP(n_neighbors=self.n_neighbors, min_dist=self.min_dist, spread=self.spread, metric=self.metric,
                                metric_kwds=self.metric_kwds, random_state=self.random_state, compatibility_layout=False,
                                transform_mode="graph").fit(X).graph_
        a, b = umap.umap_.find_ab_params(self.spread, self.min_dist)
        if given is None:
            y = start_coordinate(umap, self.init, X, self.graph_, float(a), float(b), self.n_epochs, self.random_state)
            self.start_ = starting_layout(y, centers, self.random_state)
        else:
            self.start_ = np.column_stack([centers, given]).astype(np.float32)
        # The factor negative_sample_rate + 1 (6 at the default) is a fixed scale convention that keeps temporal_weight
        # on the scale of the paper's lambda. It is not a count of terms: the library schedules a varying number of
        # repulsions per sampled edge and sums all gradients of a point before its Adam step.
        self.embedding_ = optimize(umap.layouts, umap.umap_.make_epochs_per_sample, self.graph_, self.start_, bounds,
                                   time_weight=self.temporal_weight * (self.negative_sample_rate + 1), a=float(a), b=float(b),
                                   n_epochs=self.n_epochs, negative_sample_rate=self.negative_sample_rate,
                                   random_state=self.random_state, callback=callback)
        return self

    def fit_transform(self, X, time, callback=None):
        """Fit and return the embedding (n_samples, 2); column 0 is the time axis."""
        return self.fit(X, time, callback=callback).embedding_
