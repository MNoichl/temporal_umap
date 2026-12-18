"""The layout: umap-learn's own graph and optimizer, plus a pull of every point towards its time slot on x.

Everything here follows ``umap.layouts.optimize_layout_euclidean(optimizer="adam")`` of umap-learn 0.6
(``compatibility_layout=False``) for more than 1,024 points. The library's per-epoch routine adds up each point's
attractive and repulsive forces in a buffer and then takes one Adam step per point; the time force is written into
that buffer before every epoch. Nothing else is changed.
"""

import numpy as np

TIME_SCALE = 5.0  # standard deviation of the time targets on x, in layout units


def time_targets(time, scale=TIME_SCALE):
    """Where every point belongs on x.

    Time is used through its ranks only; tied times share one rank. Each distinct time value gets a slot on x, an
    interval that runs half-way to the neighbouring values. Returns the slot centres (N,) and the slot bounds (N, 2).
    """
    time = np.asarray(time, dtype=np.float64)
    if time.ndim != 1 or not np.isfinite(time).all():
        raise ValueError("time must be a vector of finite numbers, one per observation")
    values, inverse, counts = np.unique(time, return_inverse=True, return_counts=True)
    if len(values) < 2:
        raise ValueError("time needs at least two distinct values")
    unique_ranks = (np.cumsum(counts) - counts / 2) / len(time)
    ranks = unique_ranks[inverse]
    mean, factor = ranks.mean(), scale / ranks.std()
    edges = np.r_[0, (unique_ranks[:-1] + unique_ranks[1:]) / 2, 1]
    bounds = (edges - mean) * factor
    return (ranks - mean) * factor, np.column_stack([bounds[inverse], bounds[inverse + 1]])


def time_force(x, bounds, scale=TIME_SCALE):
    """Negative gradient of T(x) = (distance of x to its slot [lower, upper] / scale)^2: zero inside the slot."""
    excess = np.maximum(x - bounds[:, 1], 0) - np.maximum(bounds[:, 0] - x, 0)
    return -2 * excess / scale ** 2


INITS = ("spectral", "pca", "recursive")


def start_coordinate(umap, init, X, graph, a, b, n_epochs, random_state):
    """The y coordinate (N,) of the starting layout, before scaling, from one of umap-learn's initializations.

    "spectral": the first spectral coordinate of the graph. "pca": the first principal component of the data.
    "recursive": the direction of largest spread of umap-learn's recursive initialization (the default start of its
    new layout pipeline), whose two axes are not ordered. `umap` is the imported package, with its submodules.
    """
    if init == "spectral":
        y = np.asarray(umap.spectral.spectral_layout(X, graph, 2, np.random.RandomState(random_state), compatibility_layout=False))[:, 0]
    elif init == "pca":
        from scipy.sparse import issparse
        from sklearn.decomposition import PCA, TruncatedSVD
        model = (TruncatedSVD if issparse(X) else PCA)(n_components=1, random_state=np.random.RandomState(random_state))
        y = model.fit_transform(X)[:, 0]
    elif init == "recursive":
        from umap.label_prop import recursive_init
        graph = graph.tocsr(copy=True)
        graph.data[graph.data < graph.data.max() / n_epochs] = 0  # the library starts from the graph without its weakest edges
        graph.eliminate_zeros()
        layout = np.asarray(recursive_init(graph, X, a, b, n_components=2, random_state=np.random.RandomState(random_state)), dtype=np.float64)
        layout -= layout.mean(0)
        y = layout @ np.linalg.svd(layout, full_matrices=False)[2][0]
    else:
        raise ValueError(f"init must be one of {INITS} or an array with one y value per observation")
    return y.astype(np.float64)


def starting_layout(y, centers, random_state):
    """x = the time target; y = the coordinate `y` (N,), scaled to [0, 10] as UMAP scales a spectral start.

    `random_state` is an integer seed or None.
    """
    noise = np.random.RandomState(random_state).normal(scale=1e-4, size=len(y)).astype(np.float32)
    y = (y * (10 / np.abs(y).max())).astype(np.float32) + noise
    return np.column_stack([centers, 10 * (y - y.min()) / (y.max() - y.min())]).astype(np.float32)


def optimize(layouts, make_epochs_per_sample, graph, start, bounds, *, time_weight, a, b, n_epochs, negative_sample_rate,
             random_state, callback=None):
    """Optimize the layout from `start`. Returns the coordinates (N, 2) as float32.

    The time force on a point is time_weight * n_i * time_force, where n_i is the number of the point's edges that
    an epoch samples on average (its weighted degree divided by the largest edge weight). Points with many strong
    edges feel more pull from the graph, and the clock keeps pace with it.

    `layouts` is the module ``umap.layouts``; `random_state` an integer seed, None or a ``numpy.random.RandomState``.
    `callback(epoch, coordinates)`, if given, is called before every epoch and once after the last; it must not
    change the coordinates.
    """
    n = graph.shape[0]
    if n <= 1024:
        raise ValueError("Temporal UMAP needs more than 1,024 observations: below that umap-learn optimizes with a different routine, which this package does not extend")
    graph = graph.tocsr(copy=True)
    graph.data[graph.data < graph.data.max() / n_epochs] = 0  # the library drops edges too weak to be sampled once
    graph.eliminate_zeros()
    graph.sort_indices()
    if np.any(np.diff(graph.indptr) == 0):
        raise ValueError("Some observations have no neighbours left in the graph; try a larger n_neighbors")
    epochs_per_sample = make_epochs_per_sample(graph.data, n_epochs)
    expected_edges = np.add.reduceat(1 / epochs_per_sample, graph.indptr[:-1])  # n_i
    negative = epochs_per_sample / negative_sample_rate * 1.5  # the library's factor for its Adam optimizer
    next_negative, next_sample = negative.copy(), epochs_per_sample.copy()
    z = np.ascontiguousarray(start, dtype=np.float32).copy()
    updates, m, v = (np.zeros_like(z) for _ in range(3))
    if not isinstance(random_state, np.random.RandomState):
        random_state = np.random.RandomState(random_state)
    node_order = np.arange(n, dtype=np.int32)
    to_node_order = np.arange(n, dtype=np.int32)
    source_ranks = np.arange(n, dtype=np.int32)
    alpha = layouts._create_alpha_schedule("adam", n_epochs, 1.0, True)  # the library's step sizes for a good starting layout
    indptr, indices = graph.indptr.astype(np.int32), graph.indices.astype(np.int32)
    beta1, beta2 = float(np.float32(.9)), float(np.float32(.99))
    for epoch in range(n_epochs):
        if callback is not None:
            callback(epoch, z)
        if time_weight:
            updates[:, 0] = time_weight * expected_edges * time_force(z[:, 0].astype(np.float64), bounds)
        layouts.optimize_layout_euclidean_single_epoch_adam(
            z, z, indptr, indices, n, epochs_per_sample, a, b, 1.0, 2, alpha[epoch],
            negative, next_negative, next_sample, epoch, updates, m, v, beta1, beta2,
            node_order, to_node_order, source_ranks, n, 200_000, 1.0, False)
        updates[:] = 0
        random_state.shuffle(node_order)
        random_state.shuffle(to_node_order)
    if callback is not None:
        callback(n_epochs, z)
    if not np.isfinite(z).all():
        raise ValueError("The layout diverged")
    return z
