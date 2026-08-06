"""H100 kernel-correctness tests for the DualKV FA3 extension.

The two named paper-contract tests mirror the numerical gates in
``experiments/reproduce_table1.py`` and ``experiments/reproduce_table2.py``.
Unlike those benchmark gates, these tests also check LSE and all five input
gradients. Sequence lengths are reduced so a dense FP32 reference is practical;
the Qwen3-8B head topology and the table-specific packed layouts are unchanged.
"""

import math

import pytest
import torch

from flash_attn_interface import flash_attn_dualkv_varlen_func


def _require_sm90():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("DualKV FA3 requires an SM90-class CUDA GPU")


def _cu_seqlens(lengths, device):
    return torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )


def _dense_dualkv_reference(
    q,
    k_context,
    v_context,
    k_decoded,
    v_decoded,
    cu_seqlens_q,
    cu_seqlens_k_decoded,
    softmax_scale,
    causal,
):
    outputs = []
    lse_rows = []
    num_sequences = cu_seqlens_q.numel() - 1
    q_per_kv_head = q.shape[1] // k_context.shape[1]
    for batch_idx in range(num_sequences):
        q_start = int(cu_seqlens_q[batch_idx])
        q_end = int(cu_seqlens_q[batch_idx + 1])
        k_start = int(cu_seqlens_k_decoded[batch_idx])
        k_end = int(cu_seqlens_k_decoded[batch_idx + 1])
        q_i = q[q_start:q_end]
        k_i = torch.cat((k_context, k_decoded[k_start:k_end]), dim=0)
        v_i = torch.cat((v_context, v_decoded[k_start:k_end]), dim=0)
        k_i = k_i.repeat_interleave(q_per_kv_head, dim=1)
        v_i = v_i.repeat_interleave(q_per_kv_head, dim=1)

        scores = torch.einsum("ihd,jhd->hij", q_i.float(), k_i.float())
        scores = scores * softmax_scale
        if causal:
            # FlashAttention causal masking is bottom-right aligned. This is
            # offset 0 for Table 1's first [P+R] sequence and offset P for
            # every response-only Split-Q sequence.
            query_positions = k_i.shape[0] - q_i.shape[0] + torch.arange(
                q_i.shape[0], device=q.device
            )
            key_positions = torch.arange(k_i.shape[0], device=q.device)
            causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        outputs.append(torch.einsum("hij,jhd->ihd", probabilities, v_i.float()))
        lse_rows.append(torch.logsumexp(scores, dim=-1))
    return torch.cat(outputs, dim=0), torch.cat(lse_rows, dim=1)


def _make_inputs(
    prompt_len,
    response_lens,
    num_heads,
    num_kv_heads,
    head_dim,
    dtype,
    include_prompt_q,
):
    device = torch.device("cuda")
    total_response = sum(response_lens)
    tensor_shapes = (
        (prompt_len, num_heads, head_dim),
        (total_response, num_heads, head_dim),
        (prompt_len, num_kv_heads, head_dim),
        (prompt_len, num_kv_heads, head_dim),
        (total_response, num_kv_heads, head_dim),
        (total_response, num_kv_heads, head_dim),
    )
    tensors = [
        (torch.randn(shape, device=device, dtype=dtype) * 0.2)
        .detach()
        .requires_grad_(True)
        for shape in tensor_shapes
    ]
    q_prompt, q_response, k_context, v_context, k_decoded, v_decoded = tensors
    if include_prompt_q:
        q = torch.cat((q_prompt, q_response), dim=0).detach().requires_grad_(True)
        q_lens = (prompt_len + response_lens[0], *response_lens[1:])
    else:
        q = q_response
        q_lens = response_lens
    return (
        q,
        k_context,
        v_context,
        k_decoded,
        v_decoded,
        _cu_seqlens(q_lens, device),
        _cu_seqlens(response_lens, device),
    )


def _assert_matches_reference(
    *,
    prompt_len,
    response_lens,
    num_heads,
    num_kv_heads,
    head_dim,
    dtype,
    include_prompt_q,
    repeats=1,
):
    _require_sm90()
    torch.manual_seed(42)
    softmax_scale = 1.0 / math.sqrt(head_dim)

    for _ in range(repeats):
        inputs = _make_inputs(
            prompt_len,
            response_lens,
            num_heads,
            num_kv_heads,
            head_dim,
            dtype,
            include_prompt_q,
        )
        references = tuple(
            tensor.detach().float().requires_grad_(True)
            if tensor.is_floating_point()
            else tensor
            for tensor in inputs
        )
        q, k_context, v_context, k_decoded, v_decoded, cu_q, cu_k = inputs
        (
            ref_q,
            ref_k_context,
            ref_v_context,
            ref_k_decoded,
            ref_v_decoded,
            ref_cu_q,
            ref_cu_k,
        ) = references

        out, lse = flash_attn_dualkv_varlen_func(
            q,
            k_context,
            v_context,
            k_decoded,
            v_decoded,
            cu_q,
            cu_k,
            max(prompt_len + response_lens[0], max(response_lens))
            if include_prompt_q
            else max(response_lens),
            prompt_len,
            max(response_lens),
            softmax_scale=softmax_scale,
            causal=True,
            return_attn_probs=True,
        )
        out_ref, lse_ref = _dense_dualkv_reference(
            ref_q,
            ref_k_context,
            ref_v_context,
            ref_k_decoded,
            ref_v_decoded,
            ref_cu_q,
            ref_cu_k,
            softmax_scale,
            causal=True,
        )

        output_atol = 1e-2 if dtype == torch.float16 else 2e-2
        output_rtol = 1e-3
        grad_atol = 2e-2 if dtype == torch.float16 else 5e-2
        torch.testing.assert_close(
            out.float(), out_ref, atol=output_atol, rtol=output_rtol
        )
        torch.testing.assert_close(lse.float(), lse_ref, atol=2e-3, rtol=2e-3)

        dout = torch.randn_like(out)
        (out.float() * dout.float()).sum().backward()
        (out_ref * dout.float()).sum().backward()
        for name, grad, grad_ref in zip(
            ("dQ", "dK_context", "dV_context", "dK_decoded", "dV_decoded"),
            (
                q.grad,
                k_context.grad,
                v_context.grad,
                k_decoded.grad,
                v_decoded.grad,
            ),
            (
                ref_q.grad,
                ref_k_context.grad,
                ref_v_context.grad,
                ref_k_decoded.grad,
                ref_v_decoded.grad,
            ),
        ):
            try:
                torch.testing.assert_close(
                    grad.float(),
                    grad_ref.float(),
                    atol=grad_atol,
                    rtol=grad_atol,
                )
            except AssertionError as error:
                raise AssertionError(f"{name}\n{error}") from error


def test_table1_prompt_once_kernel_contract_qwen3_fp16():
    """Table 1 layout: Q=[P+R0,R1,...], K/V=[shared P]+[R0,R1,...]."""
    _assert_matches_reference(
        prompt_len=127,
        response_lens=(129, 129, 129),
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        include_prompt_q=True,
    )


def test_table2_split_q_kernel_contract_qwen3_fp16():
    """Table 2 production layout: prompt FA is separate and DualKV receives Q=R."""
    _assert_matches_reference(
        prompt_len=129,
        response_lens=(1, 33, 128, 129),
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        dtype=torch.float16,
        include_prompt_q=False,
    )


@pytest.mark.parametrize(
    "prompt_len,response_lens,num_heads,num_kv_heads,dtype",
    [
        (1, (1,), 4, 4, torch.float16),
        (37, (19, 31), 8, 2, torch.bfloat16),
        (128, (1, 127), 8, 2, torch.float16),
        (129, (17, 129), 8, 2, torch.bfloat16),
        (65, (9, 15), 8, 8, torch.bfloat16),
    ],
)
def test_dualkv_fa3_boundary_dtype_and_head_matrix(
    prompt_len, response_lens, num_heads, num_kv_heads, dtype
):
    _assert_matches_reference(
        prompt_len=prompt_len,
        response_lens=response_lens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        dtype=dtype,
        include_prompt_q=False,
    )


def test_shared_context_gradient_accumulation_repeated():
    """Repeat MHA backward to expose lost or racy shared-prompt reductions."""
    _assert_matches_reference(
        prompt_len=65,
        response_lens=(9, 15, 21),
        num_heads=4,
        num_kv_heads=4,
        head_dim=64,
        dtype=torch.bfloat16,
        include_prompt_q=False,
        repeats=3,
    )


def test_dualkv_fa3_rejects_deterministic_backward():
    _require_sm90()
    q = torch.randn(2, 2, 64, device="cuda", dtype=torch.bfloat16)
    k_context = torch.randn(2, 1, 64, device="cuda", dtype=torch.bfloat16)
    v_context = torch.randn_like(k_context)
    k_decoded = torch.randn(2, 1, 64, device="cuda", dtype=torch.bfloat16)
    v_decoded = torch.randn_like(k_decoded)
    cu_seqlens = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)

    with pytest.raises(NotImplementedError, match="nondeterministic"):
        flash_attn_dualkv_varlen_func(
            q,
            k_context,
            v_context,
            k_decoded,
            v_decoded,
            cu_seqlens,
            cu_seqlens,
            1,
            2,
            1,
            deterministic=True,
        )
