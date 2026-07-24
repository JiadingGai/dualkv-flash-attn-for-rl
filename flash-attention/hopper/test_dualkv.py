import math

import pytest
import torch

from flash_attn_interface import flash_attn_dualkv_varlen_func


def _dense_dualkv_reference(
    q,
    k_context,
    v_context,
    k_decoded,
    v_decoded,
    cu_seqlens,
    softmax_scale,
):
    outputs = []
    num_sequences = cu_seqlens.numel() - 1
    q_per_kv_head = q.shape[1] // k_context.shape[1]
    for batch_idx in range(num_sequences):
        start = int(cu_seqlens[batch_idx])
        end = int(cu_seqlens[batch_idx + 1])
        q_i = q[start:end]
        k_i = torch.cat((k_context, k_decoded[start:end]), dim=0)
        v_i = torch.cat((v_context, v_decoded[start:end]), dim=0)
        k_i = k_i.repeat_interleave(q_per_kv_head, dim=1)
        v_i = v_i.repeat_interleave(q_per_kv_head, dim=1)

        scores = torch.einsum("ihd,jhd->hij", q_i.float(), k_i.float())
        scores = scores * softmax_scale
        response_len = end - start
        prompt_len = k_context.shape[0]
        query_positions = prompt_len + torch.arange(response_len, device=q.device)
        key_positions = torch.arange(prompt_len + response_len, device=q.device)
        causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        outputs.append(torch.einsum("hij,jhd->ihd", probabilities, v_i.float()))
    return torch.cat(outputs, dim=0)


@pytest.mark.parametrize(
    "prompt_len,response_lens,num_kv_heads",
    [
        (37, (19, 31), 2),
        (127, (17, 33), 2),
        (129, (17, 33), 2),
        (65, (9, 15), 8),  # MHA exercises the forced FP32 shared-KV epilogue.
    ],
)
def test_dualkv_fa3_matches_dense_forward_and_backward(
    prompt_len, response_lens, num_kv_heads
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("DualKV FA3 requires an SM90-class CUDA GPU")

    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = 8
    head_dim = 128
    total_response = sum(response_lens)
    softmax_scale = 1.0 / math.sqrt(head_dim)
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(response_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )

    tensors = [
        torch.randn(shape, device=device, dtype=dtype) * 0.2
        for shape in (
            (total_response, num_heads, head_dim),
            (prompt_len, num_kv_heads, head_dim),
            (prompt_len, num_kv_heads, head_dim),
            (total_response, num_kv_heads, head_dim),
            (total_response, num_kv_heads, head_dim),
        )
    ]
    q, k_context, v_context, k_decoded, v_decoded = [
        tensor.detach().requires_grad_(True) for tensor in tensors
    ]
    ref_q, ref_k_context, ref_v_context, ref_k_decoded, ref_v_decoded = [
        tensor.detach().clone().requires_grad_(True) for tensor in tensors
    ]

    out = flash_attn_dualkv_varlen_func(
        q,
        k_context,
        v_context,
        k_decoded,
        v_decoded,
        cu_seqlens,
        cu_seqlens,
        max(response_lens),
        prompt_len,
        max(response_lens),
        softmax_scale=softmax_scale,
        causal=True,
    )
    out_ref = _dense_dualkv_reference(
        ref_q,
        ref_k_context,
        ref_v_context,
        ref_k_decoded,
        ref_v_decoded,
        cu_seqlens,
        softmax_scale,
    )

    torch.testing.assert_close(out.float(), out_ref, atol=2e-2, rtol=2e-2)

    dout = torch.randn_like(out)
    (out.float() * dout.float()).sum().backward()
    (out_ref * dout.float()).sum().backward()

    for grad, grad_ref in zip(
        (q.grad, k_context.grad, v_context.grad, k_decoded.grad, v_decoded.grad),
        (
            ref_q.grad,
            ref_k_context.grad,
            ref_v_context.grad,
            ref_k_decoded.grad,
            ref_v_decoded.grad,
        ),
    ):
        torch.testing.assert_close(grad.float(), grad_ref.float(), atol=5e-2, rtol=5e-2)


def test_dualkv_fa3_rejects_deterministic_backward():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("DualKV FA3 requires an SM90-class CUDA GPU")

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
