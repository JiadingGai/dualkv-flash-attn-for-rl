DualKV — NeurIPS 2026 presentation workspace
============================================

Project home:
/Users/jiadinggai/dev/DualKV_Neurips2026/camera-ready/docs/neurips_poster

Directories
-----------
poster/       Editable poster source and poster copy.
thumbnail/    Thumbnail design notes and generation prompts.
slides/       Presentation slides and speaking notes.
figures/      Reusable diagrams and scientific plots.
references/   Local paper snapshots and attributed poster references (not in Git).
notes/        Design decisions, requirements, and original handoff.
work/         Temporary builds and intermediate files.
outputs/      Final project exports.

Start with notes/project-brief.txt.

Original version (preserved)
----------------------------
Use the Tiled Flash Linear Attention NeurIPS 2025 poster as the visual reference.
Arrange four panels in a 2x2 block across the left two columns, with three stacked
panels on the right, beneath a blue title band. Include Paper, DualKV–FA2, and DualKV–FA3 QR codes, with Source code captions beneath both implementation labels.

The verified paper snapshot is references/paper/dualkv-arxiv-v4.pdf, dated
2026-08-07. Draft 04 is authored with ReportLab/Python; its 60 x 42-inch print
size remains provisional pending NeurIPS 2026 instructions.

Paper sources are in ../arxiv_paper; implementation is in the containing repository.
Poster source: poster/build_poster.py
Poster PDF and preview: outputs/
Build instructions and verification: poster/README-draft04.txt
Jiading Gai: Siemens DAI; dagger footnote indicates work done while at AWS.
Draft 02 incorporates validated H100 FA3 rebuttal results, with separate
FA2/FA3 implementation notes and training/kernel result scopes.
Draft 03 adds a dedicated FA3 code QR linking to the author-maintained
fa3_devel branch alongside the original Amazon Science release.
Draft 04 orders the right column as E TL;DR, F Kernel & layer efficiency,
and G Faster RL training, retaining the larger training panel.
Slides have not yet been authored.

Workspace established: 2026-10-11

FA3-style alternate - November 2, 2026
--------------------------------------
A separate poster version follows the official FlashAttention-3 poster style:
white background, three open columns, black headings, red emphasis, and
pale-blue callouts. Source: poster/fa3-style/build_poster.py.
Exports and review preview: outputs/fa3-style/.
This version uses the published 140 x 90 cm landscape dimensions and the
camera-ready affiliations and results, including GRPO whole-step 1.66x.
Build instructions and verification are in poster/fa3-style/README.txt.

Technical version 3 - November 2, 2026
-------------------------------------
A separate technical poster keeps the open FA3-inspired styling and widens
the method column: 28% problem/integration, 42% kernels, 30% results.
It includes forward and backward pseudocode, the shared FP32 gradient
reduction, causal/bounds masking, a separate FA3 exact-merge equation,
a dedicated Ulysses SP panel with tensor layouts and the shared-hidden-row
all-reduce, and clearly scoped kernel and full-training results.
Source and build notes: poster/technical-v3/.
PDF, preview, digital PNG, copy, and numerical data: outputs/technical-v3/.
This version uses the same 140 x 90 cm dimensions and current camera-ready
affiliations/results as the second version. All three QR codes were decoded.

Poster versions retained
------------------------
1. Original blue/grid Draft 04
   Source: poster/build_poster.py
   PDF: outputs/dualkv-neurips2026-poster-draft.pdf
2. FA3-style, three equal columns
   Source: poster/fa3-style/build_poster.py
   PDF: outputs/fa3-style/dualkv-neurips2026-poster-fa3-style.pdf
3. Technical, 28/42/30 columns with kernel pseudocode
   Source: poster/technical-v3/build_poster.py
   PDF: outputs/technical-v3/dualkv-neurips2026-poster-technical-v3.pdf

All three poster variants are retained. Their PDF and PNG exports were
preserved byte-for-byte during the move into the code repository.
Only workspace paths and provenance metadata were updated for relocation.

Repository location - November 2, 2026
--------------------------------------
Repository: /Users/jiadinggai/dev/dualkv-flash-attention
Camera-ready worktree: /Users/jiadinggai/dev/DualKV_Neurips2026/camera-ready
Poster workspace: /Users/jiadinggai/dev/DualKV_Neurips2026/camera-ready/docs/neurips_poster
Working branch: neurips2026_camera_ready.
The former standalone Git metadata is retained outside this repository at:
/Users/jiadinggai/dev/DualKV_Neurips2026/presentation-git-history
All poster sources, outputs, local references, notes, and work files were moved.
The poster workspace is now an ordinary directory in the containing repository.

DualKV thumbnail - November 2, 2026
----------------------------------
A separate landscape thumbnail uses a large DualKV wordmark and a single
shared prompt branching to three independent response sequences.
PNG: outputs/thumbnail/dualkv-thumbnail-v1.png (1672 x 941, RGB).
Design notes, exact generation prompt, and metadata: thumbnail/.
Generated with the built-in image_gen tool. No existing poster was changed.

Selected thumbnail - November 2, 2026
-------------------------------------
User selected compact two-pass sample A (Tight landscape).
Current PNG: outputs/thumbnail/dualkv-thumbnail.png
It shows Forward and Backward side by side, with GRPO · DAPO · … at upper right.
Subtitle: Shared-Prompt Flash Attention for RL Training.
Prompts and provenance: thumbnail/two-pass-compact/ and thumbnail/selected.json.
All earlier samples remain available.
