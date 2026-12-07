from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from squidpy.pl import _ligrec


@pytest.mark.parametrize(
    ("values", "alpha", "expected"),
    [([0.0, 0.052, np.nan, 0.05], 0.05, [0.5, 3.5]), ([0.0, 0.0], 0.0, [0.5, 1.5])],
)
def test_significance_markers_use_raw_pvalues(monkeypatch, values, alpha, expected):
    plots = []

    class CapturePlot(_ligrec.CustomDotplot):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            plots.append(self)

    monkeypatch.setattr(_ligrec, "CustomDotplot", CapturePlot)
    columns = pd.MultiIndex.from_tuples([("source", f"target{i}") for i in range(len(values))])
    index = pd.MultiIndex.from_tuples([("ligand", "receptor")])
    pvalues = pd.DataFrame([values], index=index, columns=columns)
    means = pd.DataFrame(2.0, index=index, columns=columns)
    try:
        _ligrec.ligrec({"pvalues": pvalues, "means": means}, remove_empty_interactions=False, alpha=alpha)
        markers = plots[0].ax_dict["mainplot_ax"].collections[-1]
        np.testing.assert_array_equal(markers.get_facecolors(), np.ones((1, 4)))
        np.testing.assert_array_equal(markers.get_offsets()[:, 0], expected)
        assert np.isfinite(markers.get_sizes()).all()
    finally:
        plt.close("all")
