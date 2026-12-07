DUALKV NEURIPS 2026 POSTER - TECHNICAL VERSION 3

Created: November 2, 2026

Design and content
------------------
This is a third, independent version. The original blue-grid Draft 04 and
the FA3-style equal-column alternate remain unchanged.

Open white layout inspired by the official FlashAttention-3 NeurIPS 2024 poster:
https://neurips.cc/virtual/2024/poster/93328
All prose, diagrams, algorithms, and results are authored for DualKV.

Usable column widths: 28% / 42% / 30%.
Left: variable-length prompt packing, token-reduction formula, and a dedicated
      DualKV + Ulysses SP panel. Tensor shapes show the two all-to-all exchanges
      around the unchanged kernel. The owner-masked hidden-row all-reduce
      explains first-response-token log-probs, with Gemma-4 validation below.
Center: FA2 buffer/mask diagrams, forward pseudocode, backward KV-gradient
        pseudocode, and a separate FA3 partition/merge inset.
Right: five FA3 kernel configurations with speedup and memory reduction;
       four full-training configurations with policy-update and whole-step
       speedup; Paper / DualKV-FA2 source / DualKV-FA3 source QR codes.

Technical scope
---------------
- Main algorithms describe the FA2 extension. Shared prompt gradients use
  FP32 atomic accumulation; private response gradients use direct stores.
- Shared gradient conversion occurs after all main-kernel blocks complete.
  Autograd adds the separate prompt-self-attention contribution afterward.
- The inherited FA2 dQ scratch/conversion path is explicitly omitted from
  the compact backward pseudocode, which covers the KV-gradient path.
- Variable response lengths require per-sequence bounds masking. The causal
  diagram shows full causal attention, not the sliding-window variant.
- The FA3 inset uses the same response query for both attention partitions,
  merged using their log-sum-exp values. It is separate from the fused FA2 code.
- Kernel results use DualKV-FA3; complete RL training uses DualKV-FA2.
  Hardware, microbatch, SP, response length, and timing scopes are identified.
- SP repacks before padding and rank slicing; attention exchanges gather
  tokens/scatter heads and then reverse that redistribution. T is the padded
  packed length, H the query-head count, and S the SP degree.
- First-response-token log-probs require each prompt group's last hidden row.
  The owner contributes that row and other ranks contribute zeros to a sum
  all-reduce, followed by LM-head projection. The one-vector/group payload
  refers only to this additional collective, not ordinary Ulysses all-to-all.
- The Gemma-4 strip reports peak allocated memory per GPU at 64K/SP8 and a
  separate first-token log-probability parity test across SP1/2/4/8.

Evidence
--------
Camera-ready branch neurips2026_camera_ready, commit eb7313b:
docs/arxiv_paper/working/v4/main.tex.
Algorithms: Sections 2-3 and implementation appendix.
FA3 kernel results: Appendix K, tab:benchmark-fa3-fwdbwd.
Full-training results: GRPO/DAPO and 30B MoE evaluation tables.
The generated JSON preserves exact numerical values and source URLs.
Affiliations and AWS dagger attribution match the camera-ready author block.
SP implementation cross-check: gemma4-dev commit
ded08e9cb5ad3f306190ef406a34690d20121aad. dense_common.py:_dualkv_shared_logits
performs the owner-masked all-reduce before LM-head projection;
monkey_patch.py wraps attention with Ulysses exchanges. The branch includes
test_dualkv_sp_shared_logits.py. Source inspection only; no GPU reruns.

Sizing
------
Vector PDF: 140 cm wide x 90 cm high, landscape.
Official NeurIPS 2026 instructions, checked November 2, 2026:
https://neurips.cc/Conferences/2026/PosterInstructions
Digital PNG: 4480 x 2880 pixels. Preview: 3000 x 1929 pixels.

Build from this directory
-------------------------
python3 build_poster.py --output-dir ../../outputs/technical-v3
pdftoppm -scale-to 3000 -png -singlefile ../../outputs/technical-v3/dualkv-neurips2026-poster-technical-v3.pdf ../../outputs/technical-v3/dualkv-neurips2026-poster-technical-v3-preview
pdftoppm -scale-to-x 4480 -scale-to-y 2880 -png -singlefile ../../outputs/technical-v3/dualkv-neurips2026-poster-technical-v3.pdf ../../outputs/technical-v3/dualkv-neurips2026-poster-technical-v3-upload

Dependencies: Python, ReportLab, Poppler, DejaVu Sans and DejaVu Sans Mono.
Set DUALKV_FONT_DIR if the default font search paths do not apply.
The generator also writes poster copy, data/provenance JSON, and text boxes
for local layout inspection. The text-box file is an intermediate QA artifact.

Verification
------------
One PDF page; correct physical dimensions; all visible fonts embedded.
Rendered preview inspected for wrapping, overlap, clipping, and math glyphs.
Five kernel rows checked against the camera-ready FA3 table.
All three QR codes decoded from the upload PNG and matched to their targets.
SHA256 checks confirm original and second-version sources/outputs unchanged.

Repository move - November 2, 2026
---------------------------------
This version lives under docs/neurips_poster in the DualKV code repository,
in the neurips2026_camera_ready worktree.
The JSON paper_source is repository-relative at camera_ready_commit.
PDF and PNG exports were preserved byte-for-byte during the move.
