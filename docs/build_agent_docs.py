"""Write Markdown copies of the tutorials and examples, plus ``llms.txt``, for agents.

The copies are served from https://scverse.org/squidpy/ (GitHub Pages behind the scverse Cloudflare),
so agent requests show up in the scverse.org traffic analytics. The HTML docs stay on Read the Docs.

Usage: ``python docs/build_agent_docs.py <outdir>``
"""

from __future__ import annotations

import json
import re
import sys
from functools import cache
from pathlib import Path

BASE = "https://scverse.org/squidpy"
HTML = "https://squidpy.scverse.org/en/stable"
NOTEBOOKS = Path(__file__).parent / "notebooks"
SECTIONS = {"Tutorials": "tutorials", "Examples": "examples"}


# ImageContainer is replaced in squidpy 2.0, so notebooks built on it would teach agents an outdated API
LEGACY_API = ("ImageContainer", "sq.im.", "squidpy.im")

# What each notebook does and which functions it uses, so that an agent can pick the right one from llms.txt
DESCRIPTIONS = {
    "tutorials/tutorial_fouri": "Spatial analysis of single-cell 4i (iterative indirect immunofluorescence imaging) data from `sq.datasets.four_i()`. Builds a spatial neighbors graph and computes neighborhood enrichment, the cluster interaction matrix and Moran's I with `sq.gr.nhood_enrichment`, `sq.gr.interaction_matrix` and `sq.gr.spatial_autocorr`.",
    "tutorials/tutorial_imc": "Spatial analysis of Imaging Mass Cytometry data of breast cancer (Jackson et al. 2020) from `sq.datasets.imc()`. Covers the spatial neighbors graph, centrality scores, the interaction matrix, neighborhood enrichment and co-occurrence across distances, with the matching `sq.pl` plots.",
    "tutorials/tutorial_merfish": "Spatial analysis of 3D MERFISH data of the mouse hypothalamic preoptic region (Moffitt et al. 2018) from `sq.datasets.merfish()`. Builds a spatial neighbors graph on 3D coordinates, computes neighborhood enrichment and Moran's I, and compares spatially variable genes with Scanpy marker genes.",
    "tutorials/tutorial_nanostring": "End-to-end analysis of a NanoString CosMx FFPE lung cancer dataset read with `sq.read.nanostring`: QC, normalization and Leiden clustering with Scanpy, then segmentation-mask plots with `sq.pl.spatial_segment`. Computes neighborhood enrichment, co-occurrence, centrality scores, Ripley's statistics and Moran's I.",
    "tutorials/tutorial_seqfish": "Spatial analysis of seqFISH data of mouse organogenesis (Lohoff et al. 2020) from `sq.datasets.seqfish()`. Computes co-occurrence across distances, neighborhood enrichment and a ligand-receptor analysis with `sq.gr.ligrec`.",
    "tutorials/tutorial_slideseqv2": "Spatial analysis of Slide-seqV2 data (Stickels et al. 2020) from `sq.datasets.slideseqv2()`. Computes neighborhood enrichment, Ripley's L, Moran's I for spatially variable genes and a ligand-receptor analysis with `sq.gr.ligrec`.",
    "tutorials/tutorial_vizgen": "End-to-end analysis of the Vizgen MERFISH mouse brain receptor map read with `sq.read.vizgen`: QC, normalization and Leiden clustering with Scanpy. Computes centrality scores, co-occurrence, neighborhood enrichment, Ripley's statistics and Moran's I on the spatial graph.",
    "tutorials/tutorial_vizgen_mouse_liver": "Analysis of a Vizgen MERFISH mouse liver slice (347 genes, over 300,000 cells) read with `sq.read.vizgen`: QC, clustering with Scanpy and cell type assignment from marker gene sets. Then computes neighborhood enrichment, centrality scores and Moran's I.",
    "tutorials/tutorial_xenium": "End-to-end analysis of a 10x Xenium human lung cancer dataset read with spatialdata-io: QC, normalization and Leiden clustering with Scanpy, then centrality scores, co-occurrence, neighborhood enrichment and Moran's I. Ends with interactive viewing in napari-spatialdata.",
    "examples/graph/compute_centrality_scores": "Computes closeness centrality, degree centrality and the clustering coefficient per cell type on a spatial graph with `sq.gr.centrality_scores`, and plots them with `sq.pl.centrality_scores`.",
    "examples/graph/compute_co_occurrence": "Computes the co-occurrence probability of cell type pairs across increasing distances with `sq.gr.co_occurrence`, and plots it with `sq.pl.co_occurrence`.",
    "examples/graph/compute_interaction_matrix": "Counts the spatial graph edges shared between each pair of cell types with `sq.gr.interaction_matrix`, and plots the matrix with `sq.pl.interaction_matrix`.",
    "examples/graph/compute_ligrec": "Runs a permutation-based ligand-receptor analysis between clusters (a fast reimplementation of CellPhoneDB that uses Omnipath interactions) with `sq.gr.ligrec`, and plots significant pairs with `sq.pl.ligrec`.",
    "examples/graph/compute_moran": "Finds spatially variable genes with Moran's I global spatial autocorrelation via `sq.gr.spatial_autocorr`, and plots the top genes in tissue coordinates.",
    "examples/graph/compute_nhood_enrichment": "Tests whether cell types are neighbors more or less often than expected by chance, with permutation z-scores from `sq.gr.nhood_enrichment`, and plots them with `sq.pl.nhood_enrichment`.",
    "examples/graph/compute_ripley": "Computes Ripley's L to test whether cell types are clustered, dispersed or random at increasing distances with `sq.gr.ripley`, and plots it with `sq.pl.ripley`.",
    "examples/graph/compute_sepal": "Finds spatially variable genes with the Sepal score, which simulates diffusion on the spatial graph, via `sq.gr.sepal`.",
    "examples/graph/compute_spatial_neighbors": "Builds a spatial neighbors graph with `sq.gr.spatial_neighbors` for grid data (Visium spots) and for generic coordinates (single cells), using k nearest neighbors, a radius or a Delaunay triangulation. Most other `sq.gr` functions need this graph first.",
    "examples/plotting/compute_extract": "Plots the columns of a matrix in `adata.obsm` (e.g. deconvolution results) in tissue coordinates, using `sq.pl.extract` together with `sq.pl.spatial_scatter`.",
    "examples/plotting/plot_scatter": "Plots cluster labels and gene expression in tissue coordinates with `sq.pl.spatial_scatter`, including cropping, a scale bar, several libraries in one object and drawing the spatial graph edges via `connectivity_key`.",
    "examples/plotting/plot_segment": "Plots segmentation masks colored by annotations or gene expression with `sq.pl.spatial_segment`, for a dataset with several libraries (MIBI-TOF).",
    "examples/tools/compute_var_by_distance": "Computes each cell's distance to an anchor cell type (e.g. epithelial cells) per library with `sq.tl.var_by_distance`, and plots a gene or protein as a function of that distance with `sq.pl.var_by_distance`.",
    "examples/tools/sliding_windows": "Splits cells into adjacent, optionally overlapping, square windows per library with `sq.tl.sliding_window`, e.g. to compute statistics per tissue region.",
}


def _notebooks() -> dict[str, list[Path]]:
    return {
        title: [
            p for p in sorted((NOTEBOOKS / sub).rglob("*.ipynb")) if not any(s in p.read_text() for s in LEGACY_API)
        ]
        for title, sub in SECTIONS.items()
    }


@cache
def _published() -> frozenset[str]:
    return frozenset(str(p.relative_to(NOTEBOOKS).with_suffix("")) for ps in _notebooks().values() for p in ps)


# Sphinx-only syntax in the notebooks, rewritten to plain Markdown
ROLE = re.compile(r"\{(?:func|class|attr|meth|mod|doc|data|obj|ref|math)\}`~?([^`<]+?)(?:\s*<[^>]+>)?`")
CITE = re.compile(r"\{cite(?::\w+)?\}`([^`]+)`")
AUTHOR_YEAR = re.compile(r"([A-Za-z]+?)(\d{4})")
RST_LINK = re.compile(r"`([^`<]+?)\s*<(https?://[^>]+)>`__?")
RST_HEADING = re.compile(r"^(\S.*)\n([=\-~])\2{2,}[ \t]*$", re.M)
FENCE = re.compile(r"^:::[ \t]*(?:\{(\w+)\})?[ \t]*$", re.M)
ADMONITIONS = {"seealso": "See also:", "note": "Note:", "warning": "Warning:"}
# boilerplate that is stale or meaningless outside the rendered notebook
DROP_PARAGRAPHS = ("environment.yml", "conda env create")
DROP_CODE_LINES = ("sc.logging.print_header()", "__version__")
NOISE_OUTPUT = re.compile(r"\d+%\||^(?:INFO|WARNING)\b|\b[a-z][\w-]*==\d")  # progress bars, logging, version prints
ANSI = re.compile(r"\x1b\[[0-9;]*m")
MAX_OUTPUT_LINES = 15
MAX_LINE = 200


def _citation(m: re.Match[str]) -> str:
    """Bibliography keys such as `lohoff2020highly` read as "Lohoff et al. 2020"."""
    ay = AUTHOR_YEAR.match(m[1])
    return f"{ay[1].capitalize()} et al. {ay[2]}" if ay else f"({m[1]})"


def _clean_markdown(src: str) -> str:
    src = "\n\n".join(par for par in src.split("\n\n") if not any(d in par for d in DROP_PARAGRAPHS))
    src = CITE.sub(_citation, src)
    src = re.sub(r"^\.\. math::\n", "", src, flags=re.M)
    src = re.sub(r"(?<!`)``(?!`)", "`", src)  # RST literals
    src = ROLE.sub(r"`\1`", src)
    src = RST_LINK.sub(r"[\1](\2)", src)
    src = RST_HEADING.sub(lambda m: ("# " if m[2] == "=" else "## ") + m[1], src)
    if FENCE.search(src):  # admonition bodies are indented, which Markdown would read as a code block
        src = re.sub(r"^ {4}(?=\S)", "", FENCE.sub(lambda m: ADMONITIONS.get(m[1] or "", ""), src), flags=re.M)
    src = re.sub(r"^!\[.*\n?", "", src, flags=re.M)  # images are not copied
    return src.replace("\\'", "'").strip()


def _clean_code(src: str) -> str:
    lines = src.splitlines()
    return "\n".join(ln for ln in lines if not ln.startswith("%") and not any(d in ln for d in DROP_CODE_LINES)).strip()


def _output_text(out: dict) -> str | None:
    if out.get("name") == "stderr" or "image/png" in out.get("data", {}):
        return None  # warnings and figures are noise in text
    text = out.get("text") or out.get("data", {}).get("text/plain")
    lines = [
        line[:MAX_LINE] for line in ANSI.sub("", "".join(text or "")).splitlines() if not NOISE_OUTPUT.search(line)
    ]
    if any(line.endswith("\\") for line in lines):  # pandas wrapped a wide table: keep the first block
        lines = lines[: lines.index("")] if "" in lines else lines
        lines = [line.rstrip(" \\") for line in lines] + ["..."]
    if len(lines) > MAX_OUTPUT_LINES:
        lines = [*lines[:MAX_OUTPUT_LINES], "..."]
    return "\n".join(lines).strip("\n") or None


def to_markdown(nb: dict, rel: str) -> str:
    """Markdown cells in plain Markdown, code cells as Python blocks, short text outputs as text blocks."""
    parts = [f"> Markdown copy of {HTML}/notebooks/{rel}.html"]
    for cell in nb["cells"]:
        src = "".join(cell["source"]).strip()
        if cell["cell_type"] == "markdown" and (md := _clean_markdown(src)):
            parts.append(md)
        elif cell["cell_type"] == "code" and (code := _clean_code(src)):
            parts.append(f"```python\n{code}\n```")
            parts += [f"```text\n{t}\n```" for out in cell.get("outputs", []) if (t := _output_text(out))]
    return "\n\n".join(parts) + "\n"


def _title_and_summary(nb: dict) -> tuple[str, str]:
    lines = [
        line.strip() for c in nb["cells"] if c["cell_type"] == "markdown" for line in "".join(c["source"]).splitlines()
    ]
    # notebooks mix Markdown headings (`# Title`) and RST ones (`Title` underlined with `===`)
    title = next(
        (line.lstrip("# ") if line.startswith("# ") else line)
        for line, below in zip(lines, [*lines[1:], ""], strict=True)
        if line.startswith("# ") or (line and below and set(below) == {"="})
    )
    summary = next(
        line
        for line in lines
        if line and line != title and not line.startswith(("#", "!", "<")) and set(line) - set("=-~")
    )
    return _clean_markdown(title), summary[:200]


def llms_txt() -> str:
    """The llms.txt index: one line per notebook, linking to its Markdown copy."""
    out = [
        "# squidpy",
        "",
        f"> Spatial single-cell analysis in Python, part of scverse. Full documentation: {HTML}/",
        "",
        "Most `sq.gr` functions need a spatial graph from `sq.gr.spatial_neighbors` first, and write their results to"
        " `adata.uns` or `adata.obsp`. Most have a plot of the same name in `sq.pl`, e.g. `sq.pl.nhood_enrichment`.",
    ]
    for section, paths in _notebooks().items():
        out += ["", f"## {section}", ""]
        for path in paths:
            title, summary = _title_and_summary(json.loads(path.read_text()))
            rel = path.relative_to(NOTEBOOKS).with_suffix("")
            out.append(f"- [{title}]({BASE}/{rel}.md): {DESCRIPTIONS.get(str(rel), summary)}")
    out += ["", "## Optional", "", f"- [API reference]({HTML}/api.html)"]
    return "\n".join(out) + "\n"


def alternate_link(pagename: str) -> str | None:
    """``<link rel="alternate">`` pointing an HTML notebook page to its Markdown copy."""
    rel = pagename.removeprefix("notebooks/")
    return f'<link rel="alternate" type="text/markdown" href="{BASE}/{rel}.md">' if rel in _published() else None


def main(outdir: Path) -> None:
    for paths in _notebooks().values():
        for path in paths:
            rel = path.relative_to(NOTEBOOKS).with_suffix("")
            target = outdir / f"{rel}.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(to_markdown(json.loads(path.read_text()), str(rel)))
    (outdir / "llms.txt").write_text(llms_txt())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
