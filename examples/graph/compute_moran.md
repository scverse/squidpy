> Markdown copy of https://squidpy.scverse.org/en/stable/notebooks/examples/graph/compute_moran.html

Compute Moran\'s I score
========================

This example shows how to compute the Moran\'s I global spatial
auto-correlation statistics.

The Moran\'s I global spatial auto-correlation statistics evaluates
whether features (i.e. genes) shows a pattern that is clustered,
dispersed or random in the tissue are under consideration.

::: {seealso}
-   See {doc}`compute_co_occurrence` and
    {doc}`compute_ripley` for other scores to
    describe spatial patterns.
-   See {doc}`compute_spatial_neighbors` for
    general usage of {func}`squidpy.gr.spatial_neighbors`.
    
:::

```python
import squidpy as sq

adata = sq.datasets.visium_hne_adata()
adata
```

```text
[34mINFO    [0m Downloading visium_hne_adata.h5ad from [4;94mhttps://exampledata.scverse.org/squidpy/visium_hne_adata.h5ad[0m      
```

```text
AnnData object with n_obs × n_vars = 2688 × 18078
    obs: 'in_tissue', 'array_row', 'array_col', 'n_genes_by_counts', 'log1p_n_genes_by_counts', 'total_counts', 'log1p_total_counts', 'pct_counts_in_top_50_genes', 'pct_counts_in_top_100_genes', 'pct_counts_in_top_200_genes', 'pct_counts_in_top_500_genes', 'total_counts_mt', 'log1p_total_counts_mt', 'pct_counts_mt', 'n_counts', 'leiden', 'cluster'
    var: 'gene_ids', 'feature_types', 'genome', 'mt', 'n_cells_by_counts', 'mean_counts', 'log1p_mean_counts', 'pct_dropout_by_counts', 'total_counts', 'log1p_total_counts', 'n_cells', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm'
    uns: 'cluster_colors', 'hvg', 'leiden', 'leiden_colors', 'neighbors', 'pca', 'rank_genes_groups', 'spatial', 'umap'
    obsm: 'X_pca', 'X_umap', 'spatial'
    varm: 'PCs'
    obsp: 'connectivities', 'distances'
```

We can compute the Moran\'s I score with `squidpy.gr.spatial_autocorr`
and `mode = 'moran'`. We first need to compute a spatial graph with
`squidpy.gr.spatial_neighbors`. We will also subset the number of genes
to evaluate.

```python
genes = adata[:, adata.var.highly_variable].var_names.values[:100]
sq.gr.spatial_neighbors(adata)
sq.gr.spatial_autocorr(
    adata,
    mode="moran",
    genes=genes,
    n_perms=100,
    n_jobs=1,
)
adata.uns["moranI"].head(10)
```

```text
[34mINFO    [0m Creating graph using `[3;35mNone[0m` transform and `[1;36m1[0m` libraries.                                                  
```

```text
                      I  pval_norm  var_norm  pval_z_sim  pval_sim   var_sim  \
3110035E14Rik  0.665132        0.0  0.000131         0.0  0.009901  0.000251   
Resp18         0.649582        0.0  0.000131         0.0  0.009901  0.000243   
1500015O10Rik  0.605940        0.0  0.000131         0.0  0.009901  0.000234   
Ecel1          0.570304        0.0  0.000131         0.0  0.009901  0.000255   
2010300C02Rik  0.539469        0.0  0.000131         0.0  0.009901  0.000240   
Scg2           0.476060        0.0  0.000131         0.0  0.009901  0.000164   
Ogfrl1         0.457945        0.0  0.000131         0.0  0.009901  0.000199   
Itm2c          0.451842        0.0  0.000131         0.0  0.009901  0.000222   
Tuba4a         0.451810        0.0  0.000131         0.0  0.009901  0.000182   
Satb2          0.429162        0.0  0.000131         0.0  0.009901  0.000188   

               pval_norm_fdr_bh  pval_z_sim_fdr_bh  pval_sim_fdr_bh  
3110035E14Rik               0.0                0.0         0.011929  
Resp18                      0.0                0.0         0.011929  
1500015O10Rik               0.0                0.0         0.011929  
Ecel1                       0.0                0.0         0.011929  
2010300C02Rik               0.0                0.0         0.011929  
Scg2                        0.0                0.0         0.011929  
Ogfrl1                      0.0                0.0         0.011929  
...
```

We can visualize some of those genes with `squidpy.pl.spatial_scatter`.

```python
sq.pl.spatial_scatter(adata, color=["Resp18", "Tuba4a"])
```

We could\'ve also passed `mode = 'geary'` to compute a closely related
auto-correlation statistic, [Geary\'s
C](https://en.wikipedia.org/wiki/Geary%27s_C). See
`squidpy.gr.spatial_autocorr` for more information.

::: {note}
Since squidpy 1.8.2, the analytic p-value for Geary\'s C (`pval_norm`) uses the
correct Geary\'s C normality variance. Earlier versions reused the Moran\'s I
variance, which gave a miscalibrated `pval_norm`/`var_norm` for Geary\'s C.
Geary\'s C analytic p-values therefore differ from earlier versions;
permutation-based p-values are unaffected. See
[#1183](https://github.com/scverse/squidpy/issues/1183).
:::
