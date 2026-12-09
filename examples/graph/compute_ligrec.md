> Markdown copy of https://squidpy.scverse.org/en/stable/notebooks/examples/graph/compute_ligrec.html

Receptor-ligand analysis
========================

This example shows how to run the receptor-ligand analysis.

It uses an efficient re-implementation of the `cellphonedb` algorithm
which can handle large number of interacting pairs (100k+) and cluster
combinations (100+).

See also:

See `compute_nhood_enrichment` for
finding cluster neighborhood with `squidpy.gr.nhood_enrichment`.

```python
import squidpy as sq

adata = sq.datasets.seqfish()
adata
```

```text
AnnData object with n_obs × n_vars = 19416 × 351
    obs: 'Area', 'celltype_mapped_refined'
    uns: 'celltype_mapped_refined_colors'
    obsm: 'X_umap', 'spatial'
```

To get started, we just need an `anndata.AnnData` object with some
clustering information. Below are some useful parameters of
`squidpy.gr.ligrec`:

> -   `n_perms` - number of permutations for the permutation test.
> -   `interactions` - list of interaction, by default we fetch all
>     available interactions from `omnipath`.
> -   `{interactions,transmitter,receiver}_params` - parameters used if
>     downloading the `interactions`, see
>     `omnipah.interactions.import_intercell_network` for more
>     information.
> -   `threshold` - percentage of cells required to be expressed in a
>     given cluster.
> -   `corr_method` - false discovery rate (FDR) correction method to
>     use.

Since we're interested in receptors and ligands in this example, we
specify these categories in `receiver_params` and `transmitter_params`,
respectively. If desired, we can also restrict the resources to just a
select few. For example, in order to only use `cellphonedb`, set
`interactions_params={'resources': 'CellPhoneDB'}`.

```python
res = sq.gr.ligrec(
    adata,
    n_perms=1000,
    cluster_key="celltype_mapped_refined",
    copy=True,
    use_raw=False,
    transmitter_params={"categories": "ligand"},
    receiver_params={"categories": "receptor"},
)
```

First, we inspect the calculated means. The resulting object is a
`pandas.DataFrame`, with rows corresponding to interacting pairs and
columns to cluster combinations.

```python
res["means"].head()
```

```text
cluster_1     Allantois
cluster_2     Allantois Anterior somitic tissues Cardiomyocytes
source target
KDR    PECAM1  0.142857                 0.294237       0.150901
IGF1   KDR     0.162338                 0.484172       0.250242
PDGFA  KDR     0.240260                 0.562094       0.328164
NRP1   KDR     0.532468                 0.854302       0.620372
FGF3   FGFR3   0.324675                 0.162744       0.288913
...
```

Next, we take a look at the p-values. If `corr_method != None`, this
will contained the corrected p-values. The p-values marked as
`NaN` correspond to interactions, which did not pass the
filtering `threshold` specified above.

```python
res["pvalues"].head()
```

```text
cluster_1     Allantois
cluster_2     Allantois Anterior somitic tissues Cardiomyocytes
source target
KDR    PECAM1     1.000                    0.941          1.000
IGF1   KDR        1.000                    0.131          0.999
PDGFA  KDR        1.000                    0.321          0.999
NRP1   KDR        0.909                    0.074          0.823
FGF3   FGFR3      0.767                    1.000          1.000
...
```

Any interaction metadata downloaded from `omnipath`, such as the
interaction type, can be accessed as:

```python
res["metadata"].head()
```

```text
              aspect_intercell_source aspect_intercell_target
source target
KDR    PECAM1              functional              functional
IGF1   KDR                 functional              functional
PDGFA  KDR                 functional              functional
NRP1   KDR                 functional              functional
FGF3   FGFR3               functional              functional
...
```

In order to plot the results, we can run `squidpy.pl.ligrec`. Some
useful parameters are:

> -   `{source,target}_groups` - only plot specific source/target
>     clusters.
> -   `dendrogram` - whether to hierarchically cluster the rows, columns
>     or both.
> -   `mean_range` - plot only interactions whose means are in this
>     range.
> -   `pval_threshold` - plot only interactions whose p-values are below
>     this threshold.

In the plot below, to highlight significance, we've marked all p-values
\<= 0.005 with tori.

```python
sq.pl.ligrec(res, source_groups="Erythroid", alpha=0.005)
```
