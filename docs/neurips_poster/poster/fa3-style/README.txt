DUALKV NEURIPS 2026 POSTER - FA3-STYLE ALTERNATE

Created: November 2, 2026

Design
------
Reference: the official FlashAttention-3 NeurIPS 2024 poster.
https://neurips.cc/virtual/2024/poster/93328
https://neurips.cc/media/PosterPDFs/NeurIPS%202024/93328.png?t=1733852252.1040823

The alternate uses three open columns, a centered black title, black headings,
red phrase-level emphasis, pale-blue callouts, and a compact results grid.
All prose, diagrams, and plots are authored for DualKV. No figures or text
from the FA3 reference are reproduced. This is a separate version from Draft 04.

Content
-------
Left: repeated prompts, full-model packing, and Paper / DualKV-FA2 source code /
DualKV-FA3 source code QR codes.
Center: the FA2 forward and backward mechanisms, plus a concise FA3 note.
Right: FA3 kernel speedup and peak-allocated-memory reduction; FA2-based
policy-update and whole-step speedup; Gemma-4 64K feasibility.

Numerical source: camera-ready branch neurips2026_camera_ready, commit eb7313b,
docs/arxiv_paper/working/v4/main.tex. The FA3 table is in Appendix K.
Affiliations and AWS dagger attribution match the camera-ready paper.
GRPO mb8 whole-step speedup is 1.66x; the prior poster used 1.64x.
Kernel and full-training measurements are explicitly distinguished.
The original poster's Prefix Grouper callout is omitted to keep this version
focused on the attention kernels and complete training workloads.

Sizing
------
Vector PDF: 140 cm wide x 90 cm high, landscape.
Official NeurIPS 2026 instructions, checked November 2, 2026:
https://neurips.cc/Conferences/2026/PosterInstructions
Digital PNG: 4480 x 2880 pixels.
Preview PNG: 3000 x 1929 pixels.

Build from this directory
-------------------------
python3 build_poster.py --output-dir ../../outputs/fa3-style
pdftoppm -scale-to 3000 -png -singlefile ../../outputs/fa3-style/dualkv-neurips2026-poster-fa3-style.pdf ../../outputs/fa3-style/dualkv-neurips2026-poster-fa3-style-preview
pdftoppm -scale-to-x 4480 -scale-to-y 2880 -png -singlefile ../../outputs/fa3-style/dualkv-neurips2026-poster-fa3-style.pdf ../../outputs/fa3-style/dualkv-neurips2026-poster-fa3-style-upload

Dependencies: Python, ReportLab, Poppler, DejaVu Sans.
Set DUALKV_FONT_DIR if the default font search paths do not apply.
The generator also writes extracted poster copy and a data/provenance JSON.

Verification
------------
- One PDF page, 140 x 90 cm; all fonts used for visible text are embedded.
- Preview visually inspected for wrapping, overlap, clipping, and glyphs.
- All five FA3 chart configurations checked against the camera-ready table.
- All three QR codes decoded from the upload PNG using macOS CoreImage and
  matched to the intended paper and source-code URLs.
- Upload PNG is 4480 x 2880 pixels and under 1 MB.

Repository move - November 2, 2026
---------------------------------
This version lives under docs/neurips_poster in the DualKV code repository,
in the neurips2026_camera_ready worktree.
The JSON paper_source is repository-relative at camera_ready_commit.
PDF and PNG exports were preserved byte-for-byte during the move.
