import numpy as np
import pytest
from scipy.stats import spearmanr

from temporal_umap import TemporalUMAP, build_grid
from temporal_umap._layout import optimize, time_force, time_targets


def data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    time = rng.uniform(0, 1, n)
    branch = rng.integers(3, size=n)
    X = time[:, None] * rng.normal(size=(3, 12))[branch] * 3 + rng.normal(scale=.3, size=(n, 12))
    return X.astype(np.float32), time


def test_time_targets_follow_ranks_and_share_ties():
    centers, bounds = time_targets([3., 1., 2., 2., 10.])
    assert np.all(np.diff(centers[[1, 2, 0, 4]]) > 0) and centers[2] == centers[3]
    assert np.all((bounds[:, 0] < centers) & (centers < bounds[:, 1]))
    assert np.allclose(time_force(centers, bounds), 0)
    assert time_force(bounds[:1, 1] + 1, bounds[:1]) < 0 < time_force(bounds[:1, 0] - 1, bounds[:1])


def test_embedding_is_ordered_in_time_and_reproducible():
    X, time = data()
    first = TemporalUMAP(n_epochs=100, random_state=1).fit_transform(X, time)
    assert first.shape == (len(X), 2) and np.isfinite(first).all()
    assert spearmanr(first[:, 0], time).statistic > .9
    assert np.array_equal(first, TemporalUMAP(n_epochs=100, random_state=1).fit_transform(X, time))


def test_only_the_order_of_time_matters():
    X, time = data()
    a = TemporalUMAP(n_epochs=50, random_state=1).fit_transform(X, time)
    assert np.array_equal(a, TemporalUMAP(n_epochs=50, random_state=1).fit_transform(X, np.exp(5 * time)))


def test_without_the_time_term_the_optimizer_is_umap_learns_own(monkeypatch):
    """From umap-learn's own starting layout and random state, a time weight of 0 returns exactly umap-learn's embedding."""
    import umap
    import umap.layouts
    import umap.umap_
    X, _ = data()
    seen = {}
    original = umap.umap_.optimize_layout_euclidean

    def spy(head_embedding, *args, **kwargs):
        seen.update(start=head_embedding.copy(), state=kwargs["random_state"].get_state(), a=args[6], b=args[7])
        assert kwargs["good_initialization"] and kwargs["optimizer"] == "adam"
        return original(head_embedding, *args, **kwargs)

    monkeypatch.setattr(umap.umap_, "optimize_layout_euclidean", spy)
    model = umap.UMAP(n_neighbors=20, n_epochs=60, random_state=3, compatibility_layout=False)
    expected = model.fit_transform(X)
    random_state = np.random.RandomState()
    random_state.set_state(seen["state"])
    ours = optimize(umap.layouts, umap.umap_.make_epochs_per_sample, model.graph_, seen["start"], np.zeros((len(X), 2)),
                    time_weight=0., a=seen["a"], b=seen["b"], n_epochs=60, negative_sample_rate=5, random_state=random_state)
    assert np.array_equal(ours, expected)


def test_inputs_are_checked():
    X, time = data()
    with pytest.raises(ValueError):
        TemporalUMAP().fit(X, time[:-1])
    with pytest.raises(ValueError):
        TemporalUMAP().fit(X, np.zeros(len(X)))
    with pytest.raises(ValueError):
        TemporalUMAP().fit(X[:500], time[:500])


def test_grid_has_lines_for_the_requested_times():
    X, time = data()
    z = TemporalUMAP(n_epochs=100, random_state=1).fit_transform(X, time)
    grid, _ = build_grid(z, time, values=[.25, .5, .75])
    assert [curve["value"] for curve in grid["decades"]][:3] == [.25, .5, .75] or grid["mode"] == "local_time_contours"


@pytest.mark.parametrize("init", ["pca", "recursive"])
def test_other_starting_layouts(init):
    X, time = data()
    model = TemporalUMAP(n_epochs=100, init=init, random_state=1).fit(X, time)
    spectral = TemporalUMAP(n_epochs=100, random_state=1).fit(X, time)
    assert np.array_equal(model.start_[:, 0], spectral.start_[:, 0])  # x is the time position whatever the start
    assert model.start_[:, 1].min() == 0 and np.isclose(model.start_[:, 1].max(), 10)
    assert not np.array_equal(model.start_[:, 1], spectral.start_[:, 1])
    assert spearmanr(model.embedding_[:, 0], time).statistic > .9
    assert np.array_equal(model.embedding_, TemporalUMAP(n_epochs=100, init=init, random_state=1).fit_transform(X, time))


def test_a_given_start_is_used_as_it_is():
    X, time = data()
    y = np.random.default_rng(3).normal(scale=3, size=len(X)).astype(np.float32)
    model = TemporalUMAP(n_epochs=20, init=y, random_state=1).fit(X, time)
    assert np.array_equal(model.start_[:, 1], y)
    with pytest.raises(ValueError):
        TemporalUMAP(init=y[:-1]).fit(X, time)
    with pytest.raises(ValueError):
        TemporalUMAP(init="random").fit(X, time)


def test_branching_walk_gives_times_and_lineages():
    from temporal_umap.datasets import branching_walk
    X, time, lineage = branching_walk(n_samples=3000, n_features=20, random_state=0)
    again = branching_walk(n_samples=3000, n_features=20, random_state=0)
    assert X.shape == (3000, 20) and time.shape == lineage.shape == (3000,)
    assert 0 <= time.min() and time.max() <= 1 and np.array_equal(X, again[0])
    assert set(lineage[time < .1]) == {"0"} and len(set(lineage[time > .97])) == 16
    _, closing_time, closing = branching_walk(n_samples=3000, n_features=20, n_loops=2, random_state=0)
    ends = set(closing[closing_time > .97])
    assert len(ends) == 14 and sum(name.endswith("+") for name in ends) == 2  # each pair that has rejoined is one branch less
