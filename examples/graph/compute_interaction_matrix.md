> Markdown copy of https://squidpy.scverse.org/en/stable/notebooks/examples/graph/compute_interaction_matrix.html

# Compute interaction matrix

This example shows how to compute the interaction matrix.

The interaction matrix quantifies the number of edges that nodes belonging to a given annotation shares with the other
annotations. It's a descriptive statistics of the spatial graph.

:::{seealso}

    See {doc}`compute_spatial_neighbors` for general usage of
    {func}`squidpy.gr.spatial_neighbors`.

:::

```python
import squidpy as sq

adata = sq.datasets.imc()
adata
```

```text
AnnData object with n_obs × n_vars = 4668 × 34
    obs: 'cell type'
    uns: 'cell type_colors'
    obsm: 'spatial'
```

First, we need to compute a connectivity matrix from spatial coordinates. We can use
{func}`squidpy.gr.spatial_neighbors` for this purpose.

```python
sq.gr.spatial_neighbors(adata)
```

We can compute the interaction matrix with {func}`squidpy.gr.interaction_matrix`. Specify ``normalized = True``
if you want a row-normalized matrix. Results can be visualized with {func}`squidpy.pl.interaction_matrix`.

```python
sq.gr.interaction_matrix(adata, cluster_key="cell type")
sq.pl.interaction_matrix(adata, cluster_key="cell type")
```
