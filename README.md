# Temporal UMAP

UMAP embeddings with time on the horizontal axis.

Temporal UMAP lays out data that carries a time stamp (papers by year, cells by age, paintings by date) so that
time runs from left to right and similar items still sit together. It is ordinary [UMAP](https://github.com/lmcinnes/umap)
with one addition: during the optimization every point is pulled gently towards the place on the x-axis that its
time gives it. Because the pull is soft, clusters keep their shape, and you can read how groups appear, split,
merge and fade over time.

![UMAP and Temporal UMAP of a simulated random walk that keeps branching over time](examples/branching.png)

*A simulated, noisy random walk in 60 dimensions that splits four times over, into sixteen branches. In UMAP (left)
the branches show as arms of one cloud, and the course of time has to be read from the colour. Temporal UMAP
(right) lays the same data out along time, so that the branching can be followed from left to right.*

This package accompanies the paper *Visualizing the Evolution of High-Dimensional Data with Temporal UMAP*
(Maximilian Noichl). The code that produces the paper's experiments, figures and tables is in a separate
replication repository: https://github.com/MNoichl/temporal_umap_paper

## Installation

```
pip install git+https://github.com/MNoichl/temporal_umap
```

This installs umap-learn 0.6, which the package builds on. Python 3.10 or newer is needed.

## Use

```python
from temporal_umap import TemporalUMAP

embedding = TemporalUMAP().fit_transform(X, time)
```

`X` is an array of features, one row per observation, as for UMAP. `time` has one value per row: numbers (years,
ages, steps) or NumPy dates. `embedding[:, 0]` is the time axis, from early to late; `embedding[:, 1]` has no
meaning of its own, as in any UMAP plot.

Since the pull towards time is soft, time does not run perfectly evenly across the plot. Grid lines show where a
given time lies locally:

```python
import matplotlib.pyplot as plt
from temporal_umap import draw_time_grid

fig, ax = plt.subplots()
ax.scatter(*embedding.T, c=time, s=2)
draw_time_grid(ax, embedding, time)   # after the scatter plot, so that labels avoid the points
```

`examples/branching.py` is a complete example and draws the figure above. Its data come with the package:

```python
from temporal_umap.datasets import branching_walk

X, time, lineage = branching_walk(random_state=42)   # a random walk that keeps branching over time
```

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `temporal_weight` | 0.2 | Strength of the pull towards time (λ in the paper). Lower values give UMAP more freedom and a looser time axis; higher values give a stricter time axis and stretch clusters along it. 0 switches the pull off. |
| `n_neighbors` | 20 | As in UMAP. Fewer neighbours give more distinct small clusters, more neighbours a better overall arrangement. |
| `min_dist`, `spread`, `metric`, `metric_kwds`, `negative_sample_rate` | UMAP's defaults | As in UMAP. |
| `n_epochs` | 500 | Number of optimization epochs. |
| `init` | `"spectral"` | Where the points start on the vertical axis; on the horizontal axis they always start at their time position. `"spectral"` (the first spectral coordinate of the neighbour graph; the setting of the paper), `"pca"` (the first principal component of the data), `"recursive"` (the main direction of umap-learn's recursive initialization), or an array with one y value per observation. |
| `random_state` | `None` | An integer makes the result reproducible. As in UMAP, the neighbour search then runs on one thread. |

After fitting, the estimator holds `embedding_`, the neighbour graph `graph_` and the starting layout `start_`.

## How it works

1. umap-learn builds its usual neighbour graph from `X`. Time plays no part in it.
2. The starting layout puts every point at its time on x, and at the first spectral coordinate of the graph on y.
3. umap-learn's optimizer runs as usual, with one more force on x: a point outside its time slot is pulled back
   towards it, in proportion to `temporal_weight` and to the number of graph edges the point takes part in. Inside
   its slot a point feels no pull.

Time enters through its ranks, so only the order of the time values matters, and ties are allowed.

## Limits

- The data need more than 1,024 observations. Below that, umap-learn uses a different optimization routine, which
  this package does not extend.
- There is no `transform` for new data: the embedding is fitted for the data given.
- The package calls an internal routine of umap-learn 0.6 and therefore requires that version (`>=0.6.0,<0.7`).
  It was written and tested against umap-learn 0.6.0.

## Tests

```
pip install pytest
pytest tests
```

One of the tests checks that, with the time term switched off, the optimizer returns exactly the embedding that
umap-learn itself computes.

## Citation

If you use Temporal UMAP, please cite:

> Maximilian Noichl. *Visualizing the Evolution of High-Dimensional Data with Temporal UMAP.*

## Licence

BSD 3-Clause, as umap-learn. See `LICENSE`.
