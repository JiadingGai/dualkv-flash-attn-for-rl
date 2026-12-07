DUALKV NEURIPS 2026 POSTER - DRAFT 01

Files
- dualkv-neurips2026-poster-draft.pdf: vector poster, one page, embedded fonts.
- dualkv-neurips2026-poster-preview.png: 3000 x 2100 preview.
- build_poster.py: editable layout, diagrams, copy, and chart-generation source.
- dualkv-poster-copy.txt: extracted authoring copy for discussion.
- dualkv-poster-data.json: numeric chart data, scope, sources, and QR targets.

This first draft uses the agreed 2x2 left panels + 3x1 right panels, a blue
title band, thin blue dividers, and original vector diagrams inspired by
the user's Tiled Flash Linear Attention poster reference. It is authored
with ReportLab/Python, not LaTeX. The released paper sources are unchanged.

Affiliation update: Jiading Gai is listed with Siemens DAI, as supplied by
the author. The other authors retain their paper affiliations; all numbered
affiliation markers are updated accordingly.
Jiading Gai also carries the dagger marker: Work done while at AWS.

Provisional physical size: 60 x 42 inches (4320 x 3024 PDF points).
The NeurIPS 2026 poster instructions page still states that it has not been
updated to 2026. This draft fits the 2025 San Diego main-conference board
guidance (96 x 48 inches); that is not confirmation of the 2026 requirements.
Recheck before printing. No poster reuse license has been assigned.

Rebuild with Python 3 and reportlab:
  python3 build_poster.py --output-dir ../outputs

Font selection: prefers DejaVu Sans from DUALKV_FONT_DIR or the discovered
runtime/system paths; falls back to ReportLab Vera. To reproduce this draft
on another computer, set DUALKV_FONT_DIR to a directory containing
DejaVuSans.ttf and DejaVuSans-Bold.ttf.

Render preview with Poppler:
  pdftoppm -scale-to 3000 -png -singlefile dualkv-neurips2026-poster-draft.pdf dualkv-neurips2026-poster-preview

Verification completed
- One-page size and embedded text inspected with pypdf/pdfinfo.
- Final 3000 px rendering visually inspected; no clipping or overlap found.
- Separate scientific review checked wording, chart scopes, and labels.
- Both QR codes decoded from the rendered PNG using macOS CoreImage:
  https://arxiv.org/abs/2605.15422
  https://github.com/amazon-science/dualkv-flash-attn-for-rl
- PDF contains matching clickable links over both QR codes.

Evidence
https://arxiv.org/abs/2605.15422v4
Tables 1, 3-5, 11-12; active methods and proofs in the released LaTeX source.
GRPO update speedup shown approximately 2.1x because active figure/prose
means differ slightly. GRPO whole-step values follow Table 3. MoE speedups
include SP1 versus SP4. Ambiguous physical training-memory and MFU numbers
are omitted. Gemma 64K is a capability result, not a comparative speedup.

Design reference
https://neurips.cc/media/PosterPDFs/NeurIPS%202025/117208.png?t=1762765144.401396

Sizing sources (checked 2026-10-11)
https://neurips.cc/Conferences/2026/PosterInstructions
https://neurips.cc/Conferences/2025/PosterInstructions

Canonical project
/Users/jiadinggai/dev/DualKV_Neurips2026/camera-ready/docs/neurips_poster/
Editable source/copy/data: poster/
PDF and preview: outputs/
