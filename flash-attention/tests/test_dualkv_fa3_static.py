"""GPU-free mathematical and source-contract checks for DualKV FA3."""

import ast
import copy
import math
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _dot(lhs, rhs):
    return sum(x * y for x, y in zip(lhs, rhs))


def _softmax(scores):
    maximum = max(scores)
    unnormalized = [math.exp(score - maximum) for score in scores]
    denominator = sum(unnormalized)
    return [value / denominator for value in unnormalized]


def _weighted_sum(weights, values):
    return [
        sum(weight * value[column] for weight, value in zip(weights, values))
        for column in range(len(values[0]))
    ]


def _lse(scores):
    maximum = max(scores)
    return maximum + math.log(sum(math.exp(score - maximum) for score in scores))


def _dense_forward(state):
    outputs = []
    for response_idx, queries in enumerate(state["q"]):
        response_outputs = []
        for query_idx, query in enumerate(queries):
            keys = state["k_context"] + state["k_decoded"][response_idx][: query_idx + 1]
            values = state["v_context"] + state["v_decoded"][response_idx][: query_idx + 1]
            scores = [_dot(query, key) * state["scale"] for key in keys]
            response_outputs.append(_weighted_sum(_softmax(scores), values))
        outputs.append(response_outputs)
    return outputs


def _partitioned_forward(state):
    outputs = []
    for response_idx, queries in enumerate(state["q"]):
        response_outputs = []
        for query_idx, query in enumerate(queries):
            decoded_keys = state["k_decoded"][response_idx][: query_idx + 1]
            decoded_values = state["v_decoded"][response_idx][: query_idx + 1]
            context_scores = [
                _dot(query, key) * state["scale"] for key in state["k_context"]
            ]
            decoded_scores = [
                _dot(query, key) * state["scale"] for key in decoded_keys
            ]
            lse_context = _lse(context_scores)
            lse_decoded = _lse(decoded_scores)
            global_lse = _lse([lse_context, lse_decoded])
            out_context = _weighted_sum(_softmax(context_scores), state["v_context"])
            out_decoded = _weighted_sum(_softmax(decoded_scores), decoded_values)
            weight_context = math.exp(lse_context - global_lse)
            weight_decoded = math.exp(lse_decoded - global_lse)
            response_outputs.append(
                [
                    weight_context * context_value + weight_decoded * decoded_value
                    for context_value, decoded_value in zip(out_context, out_decoded)
                ]
            )
        outputs.append(response_outputs)
    return outputs


def _zeros_like(value):
    if isinstance(value, list):
        return [_zeros_like(item) for item in value]
    return 0.0


def _partitioned_backward(state, dout):
    gradients = {
        name: _zeros_like(state[name])
        for name in ("q", "k_context", "v_context", "k_decoded", "v_decoded")
    }
    outputs = _partitioned_forward(state)
    for response_idx, queries in enumerate(state["q"]):
        for query_idx, query in enumerate(queries):
            visible_decoded = query_idx + 1
            key_partitions = (
                state["k_context"],
                state["k_decoded"][response_idx][:visible_decoded],
            )
            value_partitions = (
                state["v_context"],
                state["v_decoded"][response_idx][:visible_decoded],
            )
            all_scores = [
                _dot(query, key) * state["scale"]
                for partition in key_partitions
                for key in partition
            ]
            global_lse = _lse(all_scores)
            correction = _dot(dout[response_idx][query_idx], outputs[response_idx][query_idx])

            for partition_idx, (keys, values) in enumerate(
                zip(key_partitions, value_partitions)
            ):
                for key_idx, (key, value) in enumerate(zip(keys, values)):
                    probability = math.exp(
                        _dot(query, key) * state["scale"] - global_lse
                    )
                    dscore = probability * (
                        _dot(dout[response_idx][query_idx], value) - correction
                    )
                    if partition_idx == 0:
                        dk = gradients["k_context"][key_idx]
                        dv = gradients["v_context"][key_idx]
                    else:
                        dk = gradients["k_decoded"][response_idx][key_idx]
                        dv = gradients["v_decoded"][response_idx][key_idx]
                    for dim_idx in range(len(query)):
                        gradients["q"][response_idx][query_idx][dim_idx] += (
                            state["scale"] * dscore * key[dim_idx]
                        )
                        dk[dim_idx] += state["scale"] * dscore * query[dim_idx]
                    for value_idx in range(len(value)):
                        dv[value_idx] += (
                            probability * dout[response_idx][query_idx][value_idx]
                        )
    return gradients


def _loss(state, dout):
    return sum(
        _dot(output, output_grad)
        for response_outputs, response_grads in zip(_dense_forward(state), dout)
        for output, output_grad in zip(response_outputs, response_grads)
    )


def _walk_scalars(value, path=()):
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_scalars(item, path + (index,))
    else:
        yield path


def _get_at_path(value, path):
    for index in path:
        value = value[index]
    return value


def _set_at_path(value, path, new_value):
    for index in path[:-1]:
        value = value[index]
    value[path[-1]] = new_value


class DualKVFA3MathTest(unittest.TestCase):
    def setUp(self):
        self.state = {
            "q": [
                [[0.2, -0.1], [0.4, 0.3]],
                [[-0.3, 0.5]],
            ],
            "k_context": [[0.1, 0.6], [-0.5, 0.2]],
            "v_context": [[0.7, -0.2], [0.1, 0.9]],
            "k_decoded": [
                [[0.3, -0.4], [0.8, 0.2]],
                [[-0.2, -0.7]],
            ],
            "v_decoded": [
                [[0.5, 0.4], [-0.6, 0.3]],
                [[0.2, -0.8]],
            ],
            "scale": 1.0 / math.sqrt(2.0),
        }
        self.dout = [
            [[0.3, -0.7], [0.2, 0.4]],
            [[-0.5, 0.6]],
        ]

    def test_partitioned_forward_equals_dense_attention(self):
        dense = _dense_forward(self.state)
        partitioned = _partitioned_forward(self.state)
        for dense_responses, partitioned_responses in zip(dense, partitioned):
            for dense_output, partitioned_output in zip(
                dense_responses, partitioned_responses
            ):
                for dense_value, partitioned_value in zip(
                    dense_output, partitioned_output
                ):
                    self.assertAlmostEqual(dense_value, partitioned_value, places=12)

    def test_global_lse_partition_backward_matches_finite_difference(self):
        analytical = _partitioned_backward(self.state, self.dout)
        epsilon = 1e-6
        for tensor_name in analytical:
            for path in _walk_scalars(self.state[tensor_name]):
                plus = copy.deepcopy(self.state)
                minus = copy.deepcopy(self.state)
                original = _get_at_path(self.state[tensor_name], path)
                _set_at_path(plus[tensor_name], path, original + epsilon)
                _set_at_path(minus[tensor_name], path, original - epsilon)
                numerical = (_loss(plus, self.dout) - _loss(minus, self.dout)) / (
                    2.0 * epsilon
                )
                self.assertAlmostEqual(
                    _get_at_path(analytical[tensor_name], path),
                    numerical,
                    places=6,
                    msg=f"{tensor_name}{path}",
                )

    def test_table1_prompt_once_offsets_reduce_to_split_q_offsets(self):
        prompt_len = 127
        response_lens = [129, 17, 33]
        cu_q = [0, prompt_len + response_lens[0]]
        cu_k_decoded = [0, response_lens[0]]
        for response_len in response_lens[1:]:
            cu_q.append(cu_q[-1] + response_len)
            cu_k_decoded.append(cu_k_decoded[-1] + response_len)
        cu_q_decoded = [cu_q[0], *(offset - prompt_len for offset in cu_q[1:])]
        self.assertEqual(cu_q_decoded, cu_k_decoded)


class DualKVFA3SourceContractTest(unittest.TestCase):
    def test_python_sources_parse(self):
        for relative_path in (
            "flash-attention/hopper/flash_attn_interface.py",
            "verl/verl/models/transformers/monkey_patch.py",
            "flash-attention/hopper/test_dualkv.py",
            "experiments/reproduce_table1_h100.py",
        ):
            source = (REPO_ROOT / relative_path).read_text()
            ast.parse(source, filename=relative_path)

    def test_torch_29_and_legacy_apis_share_the_same_contract(self):
        legacy = (REPO_ROOT / "flash-attention/hopper/flash_api.cpp").read_text()
        stable = (
            REPO_ROOT / "flash-attention/hopper/flash_api_stable.cpp"
        ).read_text()
        required_fragments = (
            "bool const shared_kv",
            "bool const needs_kv_accum",
            "params.total_k = shared_kv ? seqlen_k : total_k;",
            "params.b_k = shared_kv ? 1 : batch_size;",
            "Shared-KV dK and dV must have zero batch stride",
        )
        for fragment in required_fragments:
            self.assertIn(fragment, legacy)
            self.assertIn(fragment, stable)

    def test_shared_gradient_uses_per_response_fp32_then_reduces_once(self):
        launch = (
            REPO_ROOT / "flash-attention/hopper/flash_bwd_launch_template.h"
        ).read_text()
        epilogue = (
            REPO_ROOT / "flash-attention/hopper/epilogue_bwd.hpp"
        ).read_text()
        self.assertIn("params.b_k == 1 && params.b > 1", launch)
        self.assertIn("params.h != params.h_k || params.b_k != params.b", launch)
        self.assertIn("template <typename ElementAccum>", launch)
        self.assertIn("flash_bwd_reduce_shared_dkv_accum", launch)
        self.assertGreaterEqual(
            launch.count("flash_bwd_reduce_shared_dkv_accum<ElementAccum>"), 2
        )
        self.assertIn("for (int batch = 0; batch < batch_size; ++batch)", launch)
        self.assertIn("accum[linear_idx] = sum", launch)
        self.assertIn("batch_k_postprocess = shared_kv ? 1 : batch_k", launch)
        self.assertGreaterEqual(launch.count("!is_varlen_k ?"), 4)
        self.assertIn("SM90_BULK_REDUCE_ADD::copy", epilogue)

    def test_forward_maps_all_responses_to_one_context_batch(self):
        interface = (
            REPO_ROOT / "flash-attention/hopper/flash_attn_interface.py"
        ).read_text()
        mainloop = (
            REPO_ROOT
            / "flash-attention/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp"
        ).read_text()
        self.assertIn("kv_batch_idx = torch.zeros(num_sequences", interface)
        self.assertIn("kv_batch_idx=kv_batch_idx", interface)
        self.assertIn("causal=False", interface)
        self.assertIn(
            "params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb]",
            mainloop,
        )

    def test_public_api_supports_both_table_query_layouts(self):
        interface = (
            REPO_ROOT / "flash-attention/hopper/flash_attn_interface.py"
        ).read_text()
        self.assertIn(
            "leading_prompt_q = q.shape[0] - k_decoded.shape[0]", interface
        )
        self.assertIn("if leading_prompt_q == 0:", interface)
        self.assertIn(
            "cu_seqlens_q_decoded[1:] -= context_seqlen", interface
        )
        self.assertIn("context_result = FlashAttnVarlenFunc.apply(", interface)

    def test_h100_suite_mirrors_table_contracts_and_qwen_topology(self):
        tests = (
            REPO_ROOT / "flash-attention/hopper/test_dualkv.py"
        ).read_text()
        self.assertIn(
            "test_table1_prompt_once_kernel_contract_qwen3_fp16", tests
        )
        self.assertIn(
            "test_table2_split_q_kernel_contract_qwen3_fp16", tests
        )
        self.assertGreaterEqual(tests.count("num_heads=32"), 2)
        self.assertGreaterEqual(tests.count("num_kv_heads=8"), 2)
        for boundary in ("127", "128", "129"):
            self.assertIn(boundary, tests)

    def test_section41_compile_profile_has_only_required_instantiations(self):
        compile_script = (
            REPO_ROOT
            / "agent_space/fa3_compile/compile-section41-in-container"
        ).read_text()
        setup = (REPO_ROOT / "flash-attention/hopper/setup.py").read_text()
        for instantiation in (
            "flash_bwd_hdim128_fp16_sm90.cu",
            "flash_fwd_hdim128_fp16_packgqa_sm90.cu",
            "flash_fwd_hdim128_fp16_sm90.cu",
        ):
            self.assertIn(instantiation, compile_script)
        for disabled_feature in (
            "FLASH_ATTENTION_DISABLE_SM80",
            "FLASH_ATTENTION_DISABLE_BF16",
            "FLASH_ATTENTION_DISABLE_FP8",
            "FLASH_ATTENTION_DISABLE_HDIM64",
            "FLASH_ATTENTION_DISABLE_HDIM96",
            "FLASH_ATTENTION_DISABLE_HDIM192",
            "FLASH_ATTENTION_DISABLE_HDIM256",
        ):
            self.assertIn(f"export {disabled_feature}=TRUE", compile_script)
        self.assertIn("if DISABLE_SM8x", setup)
        self.assertIn("DISABLE_BF16", setup)
        self.assertIn("arch=compute_80", compile_script)

    def test_fa3_vm_does_not_reuse_external_lima_state_or_binary(self):
        setup_script = (
            REPO_ROOT / "agent_space/fa3_compile/setup-lima-fa3"
        ).read_text()
        wrapper = (
            REPO_ROOT / "agent_space/fa3_compile/limactl-local"
        ).read_text()
        for source in (setup_script, wrapper):
            self.assertIn('export LIMA_HOME="/tmp/dualkv-fa3-lima"', source)
            self.assertIn('LIMACTL="$LAB_DIR/lima/bin/limactl"', source)
            self.assertNotIn("LIMACTL_BIN", source)
            self.assertNotIn("DUALKV_FA3_LIMA_HOME", source)
            self.assertNotIn("command -v limactl", source)
            self.assertNotIn("hopperasm", source.lower())
        self.assertIn('VM_NAME="dualkv-fa3-build"', setup_script)

    def test_reproduction_scripts_use_the_two_supported_query_layouts(self):
        table1 = (REPO_ROOT / "experiments/reproduce_table1.py").read_text()
        table2 = (REPO_ROOT / "experiments/reproduce_table2.py").read_text()
        self.assertIn("total_q = P + N * R", table1)
        self.assertIn("cu_q[1] = P + R", table1)
        self.assertIn("q_dec, k_dec, v_dec = q[P:], k[P:], v[P:]", table2)
        self.assertIn(
            "q_dec, k_ctx, v_ctx, k_dec, v_dec,\n"
            "            cu_seqlens_dec, cu_seqlens_dec,",
            table2,
        )

    def test_h100_table1_script_has_all_four_backend_adapters(self):
        table1_h100 = (
            REPO_ROOT / "experiments/reproduce_table1_h100.py"
        ).read_text()
        for adapter in (
            "def bench_fa2(",
            "def bench_dualkv_fa2(",
            "def bench_fa3(",
            "def bench_dualkv_fa3(",
            "def _bench_standard_fixed(",
        ):
            self.assertIn(adapter, table1_h100)
        self.assertIn(
            "from flash_attn_interface import flash_attn_func",
            table1_h100,
        )
        self.assertIn(
            "from flash_attn_interface import flash_attn_dualkv_varlen_func",
            table1_h100,
        )
        self.assertIn('(\"FA3\", bench_fa3)', table1_h100)
        self.assertIn('(\"DualKV-FA3\", bench_dualkv_fa3)', table1_h100)
        self.assertIn("if capability[0] < 9:", table1_h100)
        self.assertIn(
            "out_dualkv_fa3, out_dualkv_fa2, atol=1e-2, rtol=1e-3",
            table1_h100,
        )
        kernel_test = (
            REPO_ROOT / "flash-attention/hopper/test_dualkv.py"
        ).read_text()
        self.assertIn("output_rtol = 1e-3", kernel_test)

    def test_verl_dispatches_dualkv_to_the_selected_backend(self):
        monkey_patch = (
            REPO_ROOT / "verl/verl/models/transformers/monkey_patch.py"
        ).read_text()
        self.assertIn('attention_backend == "flash_attention_3"', monkey_patch)
        self.assertIn(
            "from flash_attn_interface import flash_attn_dualkv_varlen_func",
            monkey_patch,
        )


if __name__ == "__main__":
    unittest.main()
