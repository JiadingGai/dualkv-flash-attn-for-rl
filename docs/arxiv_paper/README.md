# arXiv Paper Source

## Published v4

[arXiv:2605.15422v4](https://arxiv.org/abs/2605.15422v4) was posted on August 7, 2026.
[The v4 directory](releases/v4/) contains the [published PDF](releases/v4/main.pdf),
the [original source download](releases/v4/source.tar.gz), and its extracted files.
To rebuild v4, run `pdflatex main.tex`, `bibtex main`, and `pdflatex main.tex`
twice more in that directory.

## Published v2

The files listed below belong to [arXiv:2605.15422v2](https://arxiv.org/abs/2605.15422v2).

`arxiv_submission.tar.gz` is the verbatim submission bundle; the extracted files here are its contents.

## Contents

- `main.tex` — paper source
- `main.bbl` — compiled bibliography (arXiv builds from this; no BibTeX pass needed)
- `neurips_2026.sty` — style file
- `figures/` — figure PDFs
- `main.pdf` — reference build (26 pages)
- `arxiv_submission.tar.gz` — the exact bytes uploaded to arXiv

## Rebuild

arXiv ships `main.bbl`, so no BibTeX step is required:

```bash
pdflatex main.tex
pdflatex main.tex   # second pass resolves cross-references
```
