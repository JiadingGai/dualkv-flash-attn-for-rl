DUALKV NEURIPS 2026 POSTER - DRAFT 04

Changes from Draft 03
- Full paper title uses the same bold white font and size across two
  balanced lines.
- Swapped the right-column results panels: F is Kernel & layer efficiency;
  G is Faster RL training. E remains the TL;DR.
- Each panel retains its existing height, chart scale, and internal spacing.
  Kernel/layer results occupy 467 design units; training occupies 570.
- Chart values, evidence captions, authors, and QR links are unchanged.

Changes from Draft 02
- Added a third QR code linking directly to Jiading Gai's public fa3_devel
  branch, alongside the original Amazon Science release and the paper.
- Header labels are Paper, DualKV–FA2, and DualKV–FA3. Both implementation
  QR codes include a Source code caption and retain their physical size.
- Numerical results and method diagrams retain Draft 02 content.
- Live GitHub branch check confirmed fa3_devel at 122a640 on 2026-10-11.

Changes from Draft 01
- E separates 3.38x faster training steps from 7.82x faster attention vs FA3.
- G presents all five H100 DualKV-FA3 configurations as a speedup chart.
- The A100 callout is replaced by H100 FA3 results; Prefix Grouper remains
  as a compact, separately scoped complete-decoder-layer comparison.
- C/D explicitly describe the FA2 implementation and add FA3 extension notes.
- Siemens DAI affiliation, AWS dagger attribution, and Paper/Code QR targets
  are retained.

Files
- dualkv-neurips2026-poster-draft.pdf: one-page vector poster, embedded fonts.
- dualkv-neurips2026-poster-preview.png: 3000 x 2100 preview.
- build_poster.py: editable ReportLab/Python layout, copy, and charts.
- dualkv-poster-copy.txt: authoring copy.
- dualkv-poster-data.json: chart values, scope, protocol, sources, QR targets.

Build
  python3 build_poster.py --output-dir ../outputs
  pdftoppm -scale-to 3000 -png -singlefile dualkv-neurips2026-poster-draft.pdf dualkv-neurips2026-poster-preview

Fonts: DejaVu Sans via DUALKV_FONT_DIR or runtime/system lookup; ReportLab
Vera fallback. See README-draft01.txt for original design/sizing references.
Physical size remains provisional: 60 x 42 inches (4320 x 3024 PDF points).
This update does not recheck NeurIPS print requirements. No reuse license
has been assigned to the poster.

Evidence
Paper: https://arxiv.org/abs/2605.15422v4
FA3 supplement: completed H100 panel in ../../rebuttal/shared_experiments.md
and raw logs in ../../dualkv-flash-attn-for-rl/agent_space/runpod_h100_artifacts/522a210-cu128-torch290-sm90/table1_extension_4x/.
Thread: codex://threads/019f9254-182a-7582-9296-94fe164c2c0e

FA3 measurement scope
- H100 SXM 80GB, FP16, H=32, Hkv=8, d=128, equal R=2048.
- Isolated attention forward + backward, not end-to-end FA3 training.
- Four complete independent benchmark invocations; five warmups and ten
  measurements per phase. Combined time sums the phase medians.
- Chart: mean of per-run FA3/DualKV-FA3 combined-time ratios, rounded to
  two decimals. At 64K/N16 this is 7.8152238 -> 7.82x. Dividing aggregate
  mean latencies instead would give 7.814828 -> 7.81x.
- Memory: torch.cuda.max_memory_allocated. The maximum reduction is
  67982 -> 13117 MB at 64K/N16, 80.705% -> 81%.
- The FA3 evidence is additional to v4's bibliography-only update.

Method distinctions
- FA2: fused two-region online softmax; shared FP32 atomic dK/dV accumulation.
- FA3: two attention partitions merged with LSE weights; private FP32
  context-gradient slices reduced in FP32 before one output-dtype cast.
- Both preserve shared-prompt gradient semantics in exact arithmetic.

Other result scopes
- 3.38x training steps: 30B MoE, 16 H100 GPUs, DualKV SP1 vs FA2 SP4.
- Prefix Grouper comparison: complete decoder layer, H100/BF16, P=8192,
  microbatch 8, variable R=131-2048; PG 232.1ms/25.8GB vs DualKV-FA2
  70.3ms/6.5GB. This is separate from the FA3 attention benchmark.
- Gemma 64K is feasibility evidence, not a comparative speedup.

Canonical workspace
/Users/jiadinggai/dev/DualKV_Neurips2026/camera-ready/docs/neurips_poster/
Source/copy/data: poster/. PDF and preview: outputs/.

Verification completed
- Independent review checked all four raw logs and the FA2/FA3 method notes.
- Final 3000 px rendering visually inspected, without clipping or overlap.
- One-page size, key result labels, embedded fonts, and PDF links checked.
- All three QR codes decoded from the final rendering using macOS CoreImage:
  https://arxiv.org/abs/2605.15422
  https://github.com/amazon-science/dualkv-flash-attn-for-rl
  https://github.com/JiadingGai/dualkv-flash-attn-for-rl/tree/fa3_devel
