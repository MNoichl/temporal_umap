"""A population that splits into three branches over time, embedded with UMAP and with Temporal UMAP.

    python examples/branching.py

Writes examples/branching.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap

from temporal_umap import TemporalUMAP, draw_time_grid


def branching(n=8000, features=30, seed=0):
    """One cluster until 1990; then three branches that move apart until 2020. Returns X, year, branch."""
    rng = np.random.default_rng(seed)
    year = rng.uniform(1980, 2020, n)
    branch = rng.integers(3, size=n)
    directions = rng.normal(size=(3, features))
    drift = np.clip((year - 1990) / 30, 0, None)
    X = drift[:, None] * directions[branch] * .7 + rng.normal(scale=.5, size=(n, features))
    return X, year, branch


def main():
    X, year, branch = branching()
    plain = umap.UMAP(n_neighbors=20, random_state=42).fit_transform(X)
    temporal = TemporalUMAP(random_state=42).fit_transform(X, year)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, z, title in zip(axes, (plain, temporal), ("UMAP", "Temporal UMAP")):
        ax.scatter(*z.T, c=year, s=2, cmap="viridis", linewidths=0, rasterized=True)
        ax.set_title(title, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
    draw_time_grid(axes[1], temporal, year, values=[1980, 1990, 2000, 2010, 2020], max_labels=5)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
