"""Compile a clean elsarticle source bundle and check the actual rendered outputs."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import fitz

PAPER = Path(__file__).resolve().parents[1] / "docs/jcp"


def main():
    tex = (PAPER/"manuscript.tex").read_text(encoding="utf8")
    abstract = tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    highlights = (PAPER/"highlights.txt").read_text(encoding="utf8").splitlines()
    assert len(abstract.split()) <= 250 and 3 <= len(highlights) <= 5
    assert max(map(len, highlights)) <= 85
    figures = [f"figures/fig{i:02}.pdf" for i in range(1, 7)]
    inputs = ["manuscript.tex", "training.tex", "regional.tex", "basis.tex", "budget.tex",
              "coefficients.tex", "referencescale.tex", "conditioning.tex",
              "multifidelity.tex", "attractive.tex"]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        bundle = folder/"jcp-source.zip"
        with ZipFile(bundle, "w") as archive:
            for name in inputs+figures:
                archive.writestr(ZipInfo(name), (PAPER/name).read_bytes(), compress_type=ZIP_DEFLATED)
        with ZipFile(bundle) as archive:
            archive.extractall(folder)
        for _ in range(3):
            proc = subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error",
                                   "manuscript.tex"], cwd=folder)
            log = (folder/"manuscript.log").read_text(encoding="utf8", errors="replace")
            if proc.returncode:
                raise RuntimeError(log[-1800:])
        warnings = [s for s in log.splitlines() if re.search(r"Overfull|undefined|Warning:|^!", s)]
        if warnings:
            raise RuntimeError("\n".join(warnings))
        for name in figures+["manuscript.pdf"]:
            path = folder/name
            assert path.stat().st_size < 5_000_000
            with fitz.open(path) as pdf:
                for page in pdf:
                    assert page.get_text().strip() and "??" not in page.get_text()
                    for font in page.get_fonts():
                        assert font[2] != "Type3" and pdf.extract_font(font[0])[3], (name, font)
                if name == "manuscript.pdf":
                    print(len(pdf), "pages;", len(abstract.split()), "abstract words;",
                          [len(s) for s in highlights], "highlight lengths")
                elif name == figures[0]:
                    pdf[0].get_pixmap(dpi=150).save(PAPER/"projection-preview.png")
        for name in ("jcp-source.zip", "manuscript.pdf"):
            content = (folder/name).read_bytes()
            assert len(content) < 5_000_000
            (PAPER/name).write_bytes(content)
            print(name, len(content), "bytes")


if __name__ == "__main__":
    main()
