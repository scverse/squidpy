from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from squidpy.gr import ripley

CLUSTER_KEY = "leiden"


@pytest.mark.parametrize("mode", ["F", "G"])
@pytest.mark.parametrize(("kwargs", "k"), [({}, 2), ({"n_neigh": 1}, 1), ({"n_neigh": 3}, 3)])
def test_ripley_simulation_neighbors(mocker, mode: str, kwargs: dict, k: int):
    # Each query has exactly one neighbor within 0.75, so the pooled fraction is 1/k.
    points = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    coords = np.vstack([points - 0.05, points + 0.05])
    clusters = pd.Categorical(["a"] * 3 + ["b"] * 3)
    adata = AnnData(np.zeros((6, 1)), obs={"cluster": clusters}, obsm={"spatial": coords})
    mocker.patch("squidpy.gr._ripley._ppp", return_value=points)

    res = ripley(
        adata,
        cluster_key="cluster",
        mode=mode,
        n_simulations=1,
        n_observations=3,
        max_dist=1.5,
        n_steps=3,
        copy=True,
        **kwargs,
    )

    for key in (f"{mode}_stat", "sims_stat"):
        stats = res[key].set_index("bins")
        np.testing.assert_allclose(stats.loc[0.75, "stats"], 1 / k)


def test_ripley_L_unsupported_metric_raises(adata_ripley: AnnData):
    with pytest.raises(ValueError, match="Unsupported metric"):
        ripley(adata_ripley, cluster_key=CLUSTER_KEY, mode="L", metric="cosine")


@pytest.mark.parametrize("mode", ["F", "G", "L"])
def test_ripley_modes(adata_ripley: AnnData, mode: str):
    adata = adata_ripley

    ripley(adata, cluster_key=CLUSTER_KEY, mode=mode)

    UNS_KEY = f"{CLUSTER_KEY}_ripley_{mode}"

    # assert uns
    assert UNS_KEY in adata.uns.keys()
    assert f"{mode}_stat" in adata.uns[UNS_KEY].keys()
    assert "sims_stat" in adata.uns[UNS_KEY].keys()
    assert "bins" in adata.uns[UNS_KEY].keys()
    assert "pvalues" in adata.uns[UNS_KEY].keys()

    obs_df = adata.uns[UNS_KEY][f"{mode}_stat"]
    sims_df = adata.uns[UNS_KEY]["sims_stat"]
    bins = adata.uns[UNS_KEY]["bins"]
    pvalues = adata.uns[UNS_KEY]["pvalues"]

    # assert shapes
    np.testing.assert_array_equal(adata.obs[CLUSTER_KEY].cat.categories, obs_df[CLUSTER_KEY].cat.categories)
    assert obs_df.shape[1] == sims_df.shape[1]
    assert pvalues.shape[0] == adata.obs[CLUSTER_KEY].cat.categories.shape[0]
    assert bins.shape[0] == 50


@pytest.mark.parametrize("mode", ["F", "G", "L"])
@pytest.mark.parametrize(
    "n_simulations",
    [20, 50],
)
@pytest.mark.parametrize(
    "n_observations",
    [10, 100],
)
@pytest.mark.parametrize(
    "max_dist",
    [None, 1000],
)
@pytest.mark.parametrize(
    "n_steps",
    [2, 50, 100],
)
def test_ripley_results(
    adata_ripley: AnnData, mode: str, n_simulations: int, n_observations: int, max_dist: np.float_, n_steps: int
):
    adata = adata_ripley
    n_clusters = adata.obs[CLUSTER_KEY].cat.categories.shape[0]

    res = ripley(
        adata,
        cluster_key=CLUSTER_KEY,
        mode=mode,
        n_simulations=n_simulations,
        n_observations=n_observations,
        max_dist=max_dist,
        n_steps=n_steps,
        copy=True,
    )

    obs_df = res[f"{mode}_stat"]
    sims_df = res["sims_stat"]
    bins = res["bins"]
    pvalues = res["pvalues"]

    # assert shapes
    assert obs_df.shape == (n_steps * n_clusters, 3)
    assert bins.shape == (n_steps,)
    assert sims_df.shape == (n_steps * n_simulations, 3)
    assert pvalues.shape == (n_clusters, n_steps)

    # assert first values is 0
    assert sims_df.bins.values[0] == 0.0
    assert sims_df.bins.values[0] == obs_df.bins.values[0]
    assert sims_df.stats.values[0] == 0.0
    assert sims_df.stats.values[0] == obs_df.stats.values[0]

    # assert n_zeros == n_clusters
    idx = np.nonzero(obs_df.bins.values)[0]
    assert idx.shape[0] == n_steps * n_clusters - n_clusters


@pytest.mark.parametrize("mode", ["F", "G", "L"])
def test_ripley_rng(adata_ripley: AnnData, mode: str):
    """Same seed reproduces simulations, different seeds change them, and simulations are not all identical."""
    adata = adata_ripley
    kw = {"cluster_key": CLUSTER_KEY, "mode": mode, "n_simulations": 20, "copy": True}

    res1 = ripley(adata, rng=np.random.default_rng(42), **kw)
    res2 = ripley(adata, rng=np.random.default_rng(42), **kw)
    res3 = ripley(adata, rng=np.random.default_rng(43), **kw)

    sims1 = res1["sims_stat"].pivot(index="bins", columns="simulations", values="stats").to_numpy()
    sims2 = res2["sims_stat"].pivot(index="bins", columns="simulations", values="stats").to_numpy()
    sims3 = res3["sims_stat"].pivot(index="bins", columns="simulations", values="stats").to_numpy()

    # same seed -> identical simulations
    np.testing.assert_array_equal(sims1, sims2)
    # different seed -> different simulations
    assert not np.array_equal(sims1, sims3)
    # regression: simulations must not all be identical to each other
    # (previously every simulation reused the same seed and produced the same point pattern)
    assert not np.allclose(sims1, sims1[:, [0]])
