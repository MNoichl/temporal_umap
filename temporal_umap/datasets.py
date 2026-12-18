"""Simulated data to try Temporal UMAP on."""

import numpy as np

GRID = 600  # time steps in the unit interval
LOOP = 1.  # how far two branches that rejoin move apart, relative to a free random walk


def branching_walk(n_samples=20_000, n_features=60, n_levels=4, n_loops=2, noise=1., random_state=None):
    """A random walk in many dimensions that keeps branching over time, with some branches closing again.

    One lineage performs a Gaussian random walk over time 0 to 1. Every lineage splits into two, `n_levels` times
    over, at times that differ a little from lineage to lineage, which gives ``2 ** n_levels`` branches at the end.
    At the last level, `n_loops` of the lineages do not split for good: their two branches move apart and meet
    again, and go on as one. An observation is a random time, a random lineage alive at that time, and its
    position plus independent Gaussian noise of standard deviation `noise` on every feature; with the default the branches are
    broad and overlap where they have just split, with little noise they are thin strands. In the manner of the
    artificial tree of Moon et al. (2019), with one shared clock.

    Returns the features (n_samples, n_features), the time of every observation in (0, 1), and the name of the
    lineage it was drawn from (``"0"`` is the trunk, ``"01"`` and ``"02"`` its two branches, and so on; a
    rejoined lineage ends in ``"+"``).
    """
    rng = np.random.default_rng(random_state)
    step = lambda t: int(round(t * GRID))
    paths = {}  # lineage -> (first step, positions)

    def walk(steps, start):
        """A random walk whose increments over the whole unit interval would have standard deviation 1 per feature."""
        return start + np.cumsum(rng.standard_normal((steps, n_features)), 0) / np.sqrt(GRID)

    last = [name for name in (f"0{code:0{n_levels - 1}b}".replace("1", "2").replace("0", "1").replace("1", "0", 1) for code in range(2 ** (n_levels - 1)))] if n_levels else []
    closing = set(rng.choice(last, size=min(n_loops, len(last)), replace=False)) if last else set()

    def grow(name, origin, begin, level):
        if level == n_levels:
            paths[name] = (step(begin), walk(step(1) - step(begin), origin))
            return
        split = (level + 1) / (n_levels + 1.5) + rng.uniform(-.03, .03)
        paths[name] = (step(begin), walk(step(split) - step(begin), origin))
        here = paths[name][1][-1]
        if level == n_levels - 1 and name in closing:  # two branches that meet again: one shared walk plus a Brownian bridge each
            close = split + .6 * (1 - split)
            steps = step(close) - step(split)
            shared = walk(steps, here)
            for child in (name + "1", name + "2"):
                bridge = walk(steps, 0.)
                paths[child] = (step(split), shared + LOOP * (bridge - np.linspace(0, 1, steps)[:, None] * bridge[-1]))
            paths[name + "+"] = (step(close), walk(step(1) - step(close), shared[-1]))
        else:
            for child in (name + "1", name + "2"):
                grow(child, here, split, level + 1)

    grow("0", np.zeros(n_features), 0, 0)
    moments = rng.integers(0, GRID, n_samples)
    alive = {moment: [name for name, (first, path) in paths.items() if first <= moment < first + len(path)] for moment in np.unique(moments)}
    lineage = np.array([alive[moment][rng.integers(len(alive[moment]))] for moment in moments])
    X = np.stack([paths[name][1][moment - paths[name][0]] for name, moment in zip(lineage, moments)])
    X = (X + noise * rng.standard_normal(X.shape)).astype(np.float32)
    time = (moments + rng.uniform(0, 1, n_samples)) / GRID
    return X, time, lineage
