"""A random walk that branches and closes again over time, embedded with UMAP and with Temporal UMAP.

    python examples/branching.py

Writes examples/branching.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import umap

from temporal_umap import TemporalUMAP, draw_time_grid
from temporal_umap.datasets import branching_walk

def corner_key(ax, x_label, y_label, arm=12):
    """A small L in the lower left corner that names the two coordinates of a map: which way they run, not a scale."""
    ax.annotate("", (arm, 0), (0, arm), xycoords="axes points", textcoords="axes points", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color="#171717", lw=1.3, shrinkA=0, shrinkB=0, connectionstyle="angle,angleA=90,angleB=0,rad=0"))
    ax.annotate(x_label, (0, -3), xycoords="axes points", fontsize=8, fontweight="bold", color="#171717", va="top", annotation_clip=False)
    ax.annotate(y_label, (-3, 0), xycoords="axes points", fontsize=8, fontweight="bold", color="#171717", ha="right", va="bottom", rotation=90, annotation_clip=False)


def main():
    X, time, lineage = branching_walk(random_state=42)
    plain = umap.UMAP(n_neighbors=20, random_state=42).fit_transform(X)
    temporal = TemporalUMAP(random_state=42).fit_transform(X, time)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[1, 1.5], constrained_layout=True)
    for ax, z, title, axis_names in zip(axes, (plain, temporal), ("UMAP", "Temporal UMAP"), (("UMAP X", "UMAP Y"), ("Time", "UMAP Y"))):
        points = ax.scatter(*z.T, c=time, cmap="viridis", vmin=0, vmax=1, s=3, alpha=.7, linewidths=0, rasterized=True)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.margins(.04)
        corner_key(ax, *axis_names)
    draw_time_grid(axes[1], temporal, time, values=[.2, .4, .6, .8], max_labels=4)
    bar = fig.colorbar(points, ax=axes, shrink=.5, aspect=24, pad=.015, ticks=[0, .5, 1])
    bar.set_label("Time", fontsize=8, fontweight="bold", color="#171717")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, length=2, colors=".3")
    bar.solids.set_alpha(1)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
