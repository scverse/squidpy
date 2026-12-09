> Markdown copy of https://squidpy.scverse.org/en/stable/notebooks/examples/plotting/compute_extract.html

Plot features in adata.obsm
===========================

This example shows how to use `squidpy.pl.extract` to plot features in
`anndata.AnnData.obsm`.

:::{seealso}

    See {doc}`examples/image/compute_summary_features` for
    computing an example of such features.
:::

```python
import squidpy as sq

adata = sq.datasets.slideseqv2()
adata
```

```text
AnnData object with n_obs × n_vars = 41786 × 4000
    obs: 'barcode', 'x', 'y', 'n_genes_by_counts', 'log1p_n_genes_by_counts', 'total_counts', 'log1p_total_counts', 'pct_counts_in_top_50_genes', 'pct_counts_in_top_100_genes', 'pct_counts_in_top_200_genes', 'pct_counts_in_top_500_genes', 'total_counts_MT', 'log1p_total_counts_MT', 'pct_counts_MT', 'n_counts', 'leiden', 'cluster'
    var: 'MT', 'n_cells_by_counts', 'mean_counts', 'log1p_mean_counts', 'pct_dropout_by_counts', 'total_counts', 'log1p_total_counts', 'n_cells', 'highly_variable', 'highly_variable_rank', 'means', 'variances', 'variances_norm'
    uns: 'cluster_colors', 'hvg', 'leiden', 'leiden_colors', 'neighbors', 'pca', 'spatial_neighbors', 'umap'
    obsm: 'X_pca', 'X_umap', 'deconvolution_results', 'spatial'
    varm: 'PCs'
    obsp: 'connectivities', 'distances', 'spatial_connectivities', 'spatial_distances'
```

In this dataset, we have saved deconvolution results in
`anndata.AnnData.obsm` and we would like to plot them with
`squidpy.pl.spatial_scatter`.

```python
adata.obsm["deconvolution_results"].head(10)
```

```text
                Interneurons  Subiculum_Entorhinal_cl2  \
AACGTCATAATCGT      0.113249                  0.203010   
TACTTTAGCGCAGT      0.055718                  0.077973   
CATGCCTGGGTTCG      0.108751                  0.228845   
TCGATATGGCACAA      0.108163                  0.029694   
TTATCTGACGAAGC      0.065790                  0.236463   
GATGCGACTCCTCG      0.000000                  0.000000   
ACGGATGTTCCGAT      0.000000                  0.000000   
TCTCATGGGTGGGA      0.011898                  0.000000   
ACCGGAACTTCTTC      0.016862                  0.000000   
ACAGGGTTTATCGA      0.012235                  0.000000   

                Subiculum_Entorhinal_cl3  DentatePyramids  \
AACGTCATAATCGT                  0.086060         0.247319   
TACTTTAGCGCAGT                  0.048517         0.187755   
CATGCCTGGGTTCG                  0.109581         0.246070   
TCGATATGGCACAA                  0.112905         0.172960   
TTATCTGACGAAGC                  0.012458         0.233441   
GATGCGACTCCTCG                  0.000000         0.222606   
ACGGATGTTCCGAT                  0.000000         0.037305   
...
```

Squidpy provides an easy wrapper that creates a temporary copy of the
feature matrix and pass it to `anndata.AnnData.obs`.

```python
sq.pl.spatial_scatter(
    sq.pl.extract(adata, "deconvolution_results"),
    shape=None,
    color=["Astrocytes", "Mural", "CA1_CA2_CA3_Subiculum"],
    size=4,
)
```

```text
WARNING: Overwriting `adata.obs['barcode']`
WARNING: Please specify a valid `library_id` or set it permanently in {attr}`adata.uns['spatial']`
```
