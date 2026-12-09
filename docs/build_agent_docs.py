"""Write Markdown copies of the tutorials and examples, plus ``llms.txt``, for agents.

The copies are served from https://scverse.org/squidpy/ (GitHub Pages behind the scverse Cloudflare),
so agent requests show up in the scverse.org traffic analytics. The HTML docs stay on Read the Docs.

Usage: ``python docs/build_agent_docs.py <outdir>``
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path

BASE = "https://scverse.org/squidpy"
HTML = "https://squidpy.scverse.org/en/stable"
NOTEBOOKS = Path(__file__).parent / "notebooks"
SECTIONS = {"Tutorials": "tutorials", "Examples": "examples"}
MAX_OUTPUT_LINES = 20


# ImageContainer is replaced in squidpy 2.0, so notebooks built on it would teach agents an outdated API
LEGACY_API = ("ImageContainer", "sq.im.", "squidpy.im")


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


def _output_text(out: dict) -> str | None:
    if out.get("name") == "stderr" or "image/png" in out.get("data", {}):
        return None  # warnings and figures are noise in text
    text = out.get("text") or out.get("data", {}).get("text/plain")
    if not text:
        return None
    lines = "".join(text).splitlines()
    return "\n".join(lines[:MAX_OUTPUT_LINES] + ["..."] * (len(lines) > MAX_OUTPUT_LINES))


def to_markdown(nb: dict, rel: str) -> str:
    """Markdown cells as they are, code cells as Python blocks, short text outputs as text blocks."""
    parts = [f"> Markdown copy of {HTML}/notebooks/{rel}.html"]
    for cell in nb["cells"]:
        src = "".join(cell["source"]).strip()
        if not src or all(line.startswith("%") for line in src.splitlines()):
            continue
        if cell["cell_type"] == "markdown":
            parts.append(src)
        elif cell["cell_type"] == "code":
            parts.append(f"```python\n{src}\n```")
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
    return title, summary[:200]


def llms_txt() -> str:
    """The llms.txt index: one line per notebook, linking to its Markdown copy."""
    out = [
        "# squidpy",
        "",
        f"> Spatial single-cell analysis in Python, part of scverse. Full documentation: {HTML}/",
    ]
    for section, paths in _notebooks().items():
        out += ["", f"## {section}", ""]
        for path in paths:
            title, summary = _title_and_summary(json.loads(path.read_text()))
            rel = path.relative_to(NOTEBOOKS).with_suffix("")
            out.append(f"- [{title}]({BASE}/{rel}.md): {summary}")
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
