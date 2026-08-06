# Reproduce the DualKV + FA3 compile check on Apple Silicon

This procedure verifies compilation, linking, and Python import for the
DualKV + FA3 kernels required by Tables 1 and 2. It does not require an
NVIDIA GPU or execute CUDA kernels.

## 1. Check out the development branch

```bash
cd /Users/jiadinggai/dev/DualKV_Neurips2026/dualkv-flash-attn-for-rl
git switch fa3_devel
```

## 2. Create the independent compilation VM

```bash
agent_space/fa3_compile/setup-lima-fa3
```

This downloads Lima 2.1.3 into
`agent_space/fa3_compile/lima/` and creates:

- VM: `dualkv-fa3-build`
- Lima state: `/tmp/dualkv-fa3-lima`
- Architecture: native ARM64
- Resources: 6 CPUs, 10 GiB RAM, and 80 GiB disk
- A VM-local Docker daemon and image store independent of HopperAsm

## 3. Compile and validate the extension

```bash
agent_space/fa3_compile/run-section41-compile
```

The container uses:

- Ubuntu 24.04
- CUDA Toolkit 12.8.2
- GCC 13.3
- Python 3.12
- PyTorch 2.9.0+cu128
- CUTLASS commit `7127592069c2fe01b041e174ba4345ef9b279671`

The build is restricted to FP16, head dimension 128, and Hopper `sm_90a`.
It compiles:

```text
flash_api_stable.cpp
flash_prepare_scheduler.cu
flash_fwd_hdim128_fp16_sm90.cu
flash_fwd_hdim128_fp16_packgqa_sm90.cu
flash_bwd_hdim128_fp16_sm90.cu
```

The script links `flash_attn_3/_C.abi3.so`, imports the extension and public
DualKV function, verifies the registered forward and backward operators,
and checks that the generated Ninja graph contains no unwanted
instantiations.

Successful output ends with:

```text
DualKV FA3 extension import: PASS
compile_status=PASS
```

Logs and the manifest are written to a timestamped directory under:

```text
agent_space/fa3_compile/results/
```

## 4. Run the GPU-free regression checks

```bash
python3 flash-attention/tests/test_dualkv_fa3_static.py

python3 -m py_compile \
  flash-attention/hopper/setup.py \
  flash-attention/hopper/flash_attn_interface.py \
  flash-attention/hopper/test_dualkv.py \
  flash-attention/tests/test_dualkv_fa3_static.py \
  experiments/reproduce_table1_h100.py

bash -n \
  agent_space/fa3_compile/setup-lima-fa3 \
  agent_space/fa3_compile/limactl-local \
  agent_space/fa3_compile/run-section41-compile \
  agent_space/fa3_compile/compile-section41-in-container
```

Expected result: 14 tests pass, with no Python or shell syntax errors.

## 5. Stop the VM

```bash
agent_space/fa3_compile/limactl-local stop dualkv-fa3-build
```

The VM disk, Docker cache, and compilation logs remain available for later
reruns.
