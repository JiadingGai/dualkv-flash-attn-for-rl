# DualKV + Flash Attention 3

## Status

The `fa3_devel` branch implements an exact two-part DualKV training path on
FA3. It preserves one physical prompt K/V copy in forward and returns the exact
sum of all response contributions to the shared prompt gradients in backward.

H100-validated scope:

- the Table 1 prompt-once query layout `[P + R0, R1, ...]`;
- equal-length decoded responses using FA3's fixed-length batched GQA path;
- Qwen3-8B's `(H=32, H_k=8, d=128)` attention topology;
- FP16 causal attention and nondeterministic backward;
- one dense shared prompt K/V per prompt group;
- H100 SXM 80GB execution, numerical checks, repeated backward, memory
  checking, and the four-backend Table 1 benchmark.

Implemented but not yet fully H100-validated:

- the Table 2 / production Split-Q layout `[R0, R1, ...]`;
- irregular packed variable-length decoded queries and decoded K/V;
- BF16 and the wider MHA, MQA, and GQA configuration matrix.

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

In backward, partition `p` receives the merged output `O`, its local LSE `L_p`,
and the upstream gradient weighted by its global softmax mass:

```text
w_p = exp(L_p - L)
dO_p = w_p dO
```

FA3 backward then forms its probabilities from `L_p` and its correction term
from `dO_p` and the merged `O`. This produces the partition's exact contribution
to the global-attention derivative:

```text
dQ = dQ_context + dQ_decoded
dK_context, dV_context = sum over every response
dK_decoded, dV_decoded = per-response gradients
```

The context-gradient output is exposed as a shared zero-batch-stride view, but
FA3's TMA epilogue does not write concurrently into aliased storage. Instead,
it writes one private FP32 dK/dV accumulator slice per response. A dedicated
FP32 kernel reduces those slices, after which FA3's postprocessor performs one
layout conversion and one cast to the output dtype.

## Implementation map

- `flash-attention/hopper/flash_attn_interface.py`
  - `FlashAttnDualKVVarlenFunc`
  - `flash_attn_dualkv_varlen_func`
- `flash-attention/hopper/flash_api.cpp`
  - legacy PyTorch shared-KV detection and FP32 accumulator allocation
- `flash-attention/hopper/flash_api_stable.cpp`
  - equivalent Torch 2.9 stable-ABI implementation
- `flash-attention/hopper/flash_bwd_launch_template.h`
  - per-response FP32 dK/dV scratch, dedicated reduction, and one postprocess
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

The pure-Python test checks:

1. merging the two partition outputs by their LSE values equals dense attention;
2. using the global merged output, each partition's local LSE, and its weighted
   upstream gradient gives the dense-attention gradient;
3. the shared prompt gradient sums contributions from every response;
4. Torch 2.9 and legacy C++ APIs retain the same shared-KV contract.

These source-level checks do not replace compiled H100 execution.

## Recorded H100 validation and remaining coverage

After building the local Hopper package:

```bash
cd flash-attention/hopper
FLASH_ATTENTION_FORCE_BUILD=TRUE pip install -e . --no-build-isolation
cd ../..
pytest -q \
  flash-attention/hopper/test_dualkv.py::test_table1_prompt_once_kernel_contract_qwen3_fp16
```

`FLASH_ATTENTION_FORCE_BUILD=TRUE` is required. Without it, FA3's setup may
download an upstream cached wheel whose CUDA extension does not contain the
shared-KV backward changes.

The saved H100 SXM 80GB validation for the Table 1 path records:

- output, LSE, dQ, shared dK/dV, and decoded dK/dV agreement with a dense FP32
  reference;
- three repeated backward executions passing;
- zero errors from CUDA Compute Sanitizer;
- all four complete H100 benchmark repetitions finishing successfully.

The source test suite also defines Table 2, BF16, MHA/MQA, irregular
variable-length, and tile-boundary cases. Those broader cases were not all part
of the saved successful H100 run and remain pending full GPU validation. In
particular, the validated equal-length Table 1 path deliberately uses FA3's
fixed-length batched GQA kernel rather than its packed-variable-length GQA
backward path.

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
