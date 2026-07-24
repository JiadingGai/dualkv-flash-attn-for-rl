# DualKV + Flash Attention 3

## Status

The `fa3_devel` branch implements the first exact training extension of DualKV
to FA3. It preserves one physical prompt K/V copy in forward and backward. The
implementation is source- and mathematics-validated, but still requires an
SM90 build and H100 execution before performance or numerical claims are made.

Current support:

- packed variable-length decoded queries and decoded K/V;
- both repository query layouts: Table 1 prompt-once
  `[P + R0, R1, ...]` and Table 2 / production Split-Q `[R0, R1, ...]`;
- a single dense shared prompt K/V per prompt group;
- causal decoded attention;
- BF16 or FP16 through FA3's existing type dispatch;
- GQA, MQA, and MHA through the FP32 dK/dV accumulation epilogue;
- nondeterministic backward.

Not yet supported:

- deterministic shared-prompt backward;
- dropout, local attention, attention chunks, or softcapping in the DualKV API;
- a monolithic single-pass FA3 DualKV kernel.

## Exact two-part algorithm

For each decoded query row, the logical keys are the shared prompt followed by
the causal decoded prefix. The implementation evaluates those disjoint key
partitions with FA3:

```text
(O_context, L_context) = FA3(Q_decoded, K_context, V_context, noncausal)
(O_decoded, L_decoded) = FA3(Q_decoded, K_decoded, V_decoded, causal)

L = logaddexp(L_context, L_decoded)
O = exp(L_context - L) O_context + exp(L_decoded - L) O_decoded
```

`kv_batch_idx` maps every logical response batch to the one physical context
K/V batch. The merge is performed in FP32 and cast to the input dtype.

In backward, each partition receives the merged `O` and `L`. FA backward forms
the correction term `D = dO · O` and probabilities from the supplied global
LSE, so each call produces that partition's exact contribution:

```text
dQ = dQ_context + dQ_decoded
dK_context, dV_context = sum over every response
dK_decoded, dV_decoded = per-response gradients
```

The context K/V is presented to backward as a logical batch with batch stride
zero. FA3's FP32 GQA accumulation epilogue is selected even for MHA when this
shared layout is detected. All logical batches bulk-reduce-add into the same
physical prompt gradient, which is converted to the output dtype once.

## Implementation map

- `flash-attention/hopper/flash_attn_interface.py`
  - `FlashAttnDualKVVarlenFunc`
  - `flash_attn_dualkv_varlen_func`
- `flash-attention/hopper/flash_api.cpp`
  - legacy PyTorch shared-KV detection and FP32 accumulator allocation
- `flash-attention/hopper/flash_api_stable.cpp`
  - equivalent Torch 2.9 stable-ABI implementation
- `flash-attention/hopper/flash_bwd_launch_template.h`
  - zero-batch-stride dK/dV accumulation and single prompt postprocess
- `verl/verl/models/transformers/monkey_patch.py`
  - explicit FA2/FA3 DualKV backend dispatch

## Static validation

Run:

```bash
python -m unittest flash-attention/tests/test_dualkv_fa3_static.py -v
python -m py_compile \
  flash-attention/hopper/flash_attn_interface.py \
  flash-attention/hopper/test_dualkv.py \
  verl/verl/models/transformers/monkey_patch.py
bash -n experiments/run_qwen3_8b_longreason_dualkv_fa3.sh
git diff --check
```

The pure-Python test proves:

1. merging the two partition outputs by their LSE values equals dense attention;
2. using the global merged output and LSE in both backward partitions gives the
   dense-attention gradient;
3. the shared prompt gradient sums contributions from every response;
4. Torch 2.9 and legacy C++ APIs retain the same shared-KV contract.

## Required H100 validation

After building the local Hopper package:

```bash
cd flash-attention/hopper
FLASH_ATTENTION_FORCE_BUILD=TRUE pip install -e . --no-build-isolation
cd ../..
pytest -q flash-attention/hopper/test_dualkv.py
```

`FLASH_ATTENTION_FORCE_BUILD=TRUE` is required. Without it, FA3's setup may
download an upstream cached wheel whose CUDA extension does not contain the
shared-KV backward changes.

The test has named reduced-size versions of the correctness gates used by
`experiments/reproduce_table1.py` and `experiments/reproduce_table2.py`. It
preserves Qwen3-8B's `(H=32, H_k=8, d=128)` topology and each table's packed-Q
layout while keeping sequence lengths small enough for a dense FP32 oracle. It
checks output, LSE, and all five input gradients in FP16. The remaining matrix
covers BF16, MHA/GQA, variable response lengths, prompt and response lengths
around the 128-token tile boundary, and repeated shared-context backward.

## Monolithic performance path

The two-part implementation reads Q and dO twice and stores two partial outputs.
The final performance implementation should add context and decoded TMA
descriptors to a dedicated FA3 mainloop:

1. schedule physical K blocks as `[context blocks][decoded blocks]`;
2. preserve logical positions across the boundary for causal masking;
3. maintain one online softmax across both regions;
4. route context dK/dV to the shared FP32 reduction buffer;
5. route decoded dK/dV to ordinary per-response storage;
6. eliminate partial outputs, the FP32 merge, and the dQ addition.

The existing FA3 append-KV descriptors are a useful structural reference, but
their cache-write semantics must not be reused for DualKV training.
