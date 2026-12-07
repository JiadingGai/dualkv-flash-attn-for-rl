DUALKV NEURIPS 2026 POSTER — BLUE GRID WITH ULYSSES

Single-page review variant of the blue-grid poster. Block G shows the
per-GPU attention layout through the Ulysses exchanges, the shared prompt
hidden-state sum, and small-print definitions for the notation in both.
It includes all four Gemma-4-31B memory and policy-update measurements from
Table 12 of the camera-ready paper (arXiv:2605.15422v5, Appendices I–J).

Block E compares forward, backward, and combined attention speedups, with
peak allocated memory reduction for each workload. Both panels use the
four matched H100 Table 1 extension runs. The FA3 values use Table 13
rounding; the FA2 values are the means of the corresponding per-run
ratios. The 64K FA2 baseline ran out of memory in all four runs.

Build from this directory with Python, ReportLab, pypdf and DejaVu Sans. Set
DUALKV_FONT_DIR if the fonts are installed outside the default search paths.

  python3 build_poster.py
  pdftoppm -png -singlefile -scale-to 3000 ../../outputs/blue-grid-ulysses/dualkv-neurips2026-poster-ulysses-preview.pdf ../../outputs/blue-grid-ulysses/dualkv-neurips2026-poster-ulysses-preview

Displayed equations use the vector pages in equations.pdf. After editing
equations.tex, regenerate the equation pages before rebuilding the poster.

  tectonic -X compile --untrusted equations.tex

The vector PDF measures 140 × 90 cm in landscape orientation.
