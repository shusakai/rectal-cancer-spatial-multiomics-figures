"""Convert a `# %%` / `# %% [markdown]` percent-format script into a notebook.

Usage:  python build_nb.py script.py notebook.ipynb
"""

import sys

import nbformat as nbf


def main(src: str, dst: str) -> None:
    lines = open(src).read().split("\n")
    cells, buf, kind = [], [], "code"

    def flush() -> None:
        text = "\n".join(buf).strip("\n")
        if not text:
            return
        if kind == "markdown":
            text = "\n".join(
                ln[2:] if ln.startswith("# ") else ln.lstrip("#")
                for ln in text.split("\n"))
            cells.append(nbf.v4.new_markdown_cell(text))
        else:
            cells.append(nbf.v4.new_code_cell(text))

    for ln in lines:
        if ln.startswith("# %%"):
            flush()
            buf, kind = [], "markdown" if "[markdown]" in ln else "code"
            continue
        buf.append(ln)
    flush()

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, dst)
    print(f"wrote {dst} ({len(cells)} cells)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
