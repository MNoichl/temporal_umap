"""Simulated data to try Temporal UMAP on."""

import numpy as np

GRID = 600  # time steps in the unit interval
LOOP = 1.  # how far two branches that rejoin move apart, relative to a free random walk


def branching_walk(n_samples=10_000, n_features=60, noise=.3, random_state=None):
    """A random walk in many dimensions that branches and closes again over time.

    One lineage performs a Gaussian random walk over time 0 to 1. It splits into two at fixed times, and twice a
    pair of branches rejoins::

        trunk ─┬─ A ─┬─ A1 ─┬─ A' ─┬─ A'1
               │     └─ A2 ─┘      └─ A'2
               └─ B ─┬─ B1
                     └─ B2 ─┬─ B2a ─┬─ B2'
                            └─ B2b ─┘

    (splits at 0.15, 0.35, 0.45, 0.65 and 0.8; A1 and A2 rejoin at 0.65, B2a and B2b at 0.9). An observation is
    a random time, a random lineage alive at that time, and its position plus independent Gaussian noise of
    standard deviation `noise` on every feature. In the manner of the artificial tree of Moon et al. (2019), with
    one shared clock.

    Returns the features (n_samples, n_features), the time of every observation in (0, 1), and the name of the
    lineage it was drawn from.
    """
    rng = np.random.default_rng(random_state)
    step = lambda t: int(round(t * GRID))
    paths = {}  # lineage -> (first step, positions)

    def walk(steps, start):
        """A random walk whose increments over the whole unit interval would have standard deviation 1 per feature."""
        return start + np.cumsum(rng.standard_normal((steps, n_features)), 0) / np.sqrt(GRID)

    def grow(name, parent, begin, end):
        origin = paths[parent][1][-1] if parent else np.zeros(n_features)
        paths[name] = (step(begin), walk(step(end) - step(begin), origin))

    def loop(names, parent, begin, end):
        """Two branches that leave `parent` together and meet again: one shared walk plus a Brownian bridge each."""
        steps = step(end) - step(begin)
        shared = walk(steps, paths[parent][1][-1])
        for name in names:
            bridge = walk(steps, 0.)
            paths[name] = (step(begin), shared + LOOP * (bridge - np.linspace(0, 1, steps)[:, None] * bridge[-1]))
        return shared[-1]

    grow("trunk", None, 0, .15)
    grow("A", "trunk", .15, .35)
    grow("B", "trunk", .15, .45)
    rejoined = loop(("A1", "A2"), "A", .35, .65)
    paths["A'"] = (step(.65), walk(step(.8) - step(.65), rejoined))
    grow("A'1", "A'", .8, 1)
    grow("A'2", "A'", .8, 1)
    grow("B1", "B", .45, 1)
    grow("B2", "B", .45, .65)
    rejoined = loop(("B2a", "B2b"), "B2", .65, .9)
    paths["B2'"] = (step(.9), walk(step(1) - step(.9), rejoined))

    moments = rng.integers(0, GRID, n_samples)
    alive = {moment: [name for name, (first, path) in paths.items() if first <= moment < first + len(path)] for moment in np.unique(moments)}
    lineage = np.array([alive[moment][rng.integers(len(alive[moment]))] for moment in moments])
    X = np.stack([paths[name][1][moment - paths[name][0]] for name, moment in zip(lineage, moments)])
    X = (X + noise * rng.standard_normal(X.shape)).astype(np.float32)
    time = (moments + rng.uniform(0, 1, n_samples)) / GRID
    return X, time, lineage
