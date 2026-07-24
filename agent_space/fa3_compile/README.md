# DualKV + FA3 Section 4.1 compile check

This environment verifies that the DualKV + FlashAttention-3 changes compile
and link for the kernel contract used by the paper's Section 4.1 experiments.
It does not require an NVIDIA GPU or driver and does not execute CUDA kernels.

The build is deliberately limited to:

- Torch 2.9's stable C++ API;
- Hopper `sm_90a`;
- FP16, head dimension 128;
- ordinary and PackGQA forward;
- backward with shared-context dK/dV reduction;
- packed variable-length scheduling.

These instantiations cover both repository layouts:

- Table 1 prompt-once Q: `[P + R0, R1, ...]`;
- Table 2 production Split-Q: `[R0, R1, ...]`.

`N`, `P`, and `R` are runtime values and do not add CUDA template
instantiations.

## Run

On Apple Silicon macOS:

```bash
agent_space/fa3_compile/setup-lima-fa3
agent_space/fa3_compile/run-section41-compile
```

The setup creates an isolated native ARM64 Lima VM named
`dualkv-fa3-build`. The Docker image uses CUDA 12.8.2 and the official
PyTorch 2.9.0+cu128 ARM64 wheel. The generated extension is ARM64 and is only
used for compile/link/import validation; it is not a deployable x86 H100
artifact.

Results and logs are written under `agent_space/fa3_compile/results/`.

## Isolation from HopperAsm

This environment does not reuse HopperAsm's Lima executable, state, VM, disk,
or Docker daemon. It owns:

- Lima executable: `agent_space/fa3_compile/lima/bin/limactl`;
- Lima state: `/tmp/dualkv-fa3-lima`;
- VM: `dualkv-fa3-build`;
- VM-local Docker daemon and image store.

The setup script downloads its pinned Lima 2.1.3 executable into the ignored
`agent_space/fa3_compile/lima/` directory. Neither the executable nor the
state path can be redirected to HopperAsm through environment variables.
