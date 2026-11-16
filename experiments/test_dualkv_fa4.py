"""Parity tests for the shared-prompt FA4 composition."""

import math
import sys
from types import ModuleType

import pytest
import torch

from experiments.dualkv_fa4 import dualkv_fa4


def _dense_attention(q, k, v, *, causal, return_lse):
    """Dense FP32 attention with FA4-compatible output and LSE layouts."""
    q, k, v = (tensor.float().transpose(1, 2) for tensor in (q, k, v))
    heads_per_kv = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(heads_per_kv, dim=1)
    v = v.repeat_interleave(heads_per_kv, dim=1)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(mask, -torch.inf)
    output = (scores.softmax(dim=-1) @ v).transpose(1, 2)
    return output, scores.logsumexp(dim=-1) if return_lse else None


def _packed_attention(
    q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, return_lse,
):
    starts = cu_seqlens_q.tolist()
    assert starts == cu_seqlens_k.tolist()
    outputs, lses = [], []
    for start, end in zip(starts, starts[1:]):
        assert end - start <= min(max_seqlen_q, max_seqlen_k)
        output, lse = _dense_attention(
            q[None, start:end], k[None, start:end], v[None, start:end],
            causal=causal, return_lse=return_lse,
        )
        outputs.append(output[0])
        if return_lse:
            lses.append(lse[0])
    return torch.cat(outputs), torch.cat(lses, dim=-1) if return_lse else None


def _replicated_reference(inputs, lengths, packed):
    """Run full causal attention on each complete prompt–response sequence."""
    prompts, responses = inputs[:3], inputs[3:]
    if packed:
        responses = tuple(tensor.split(lengths) for tensor in responses)
    prompt_length = prompts[0].shape[0]
    response_outputs, response_lses = [], []
    for i, response in enumerate(zip(*responses)):
        q, k, v = (torch.cat((p, r))[None] for p, r in zip(prompts, response))
        output, lse = _dense_attention(q, k, v, causal=True, return_lse=True)
        output, lse = output[0], lse[0].transpose(0, 1)
        if i == 0:
            prompt_output, prompt_lse = output[:prompt_length], lse[:prompt_length]
        response_outputs.append(output[prompt_length:])
        response_lses.append(lse[prompt_length:])
    assemble = torch.cat if packed else torch.stack
    return prompt_output, assemble(response_outputs), prompt_lse, assemble(response_lses)


def _assert_parity(device, dtype, layout, return_lse):
    packed = layout == "ragged"
    cuda = device == "cuda"
    prompt_length, dim, query_heads = (137, 128, 32) if cuda else (11, 8, 4)
    lengths = ([3, 131, 17] if cuda else [3, 9, 5]) if packed else [9, 9]
    response_shape = (sum(lengths),) if packed else (len(lengths), lengths[0])
    generator = torch.Generator(device=device).manual_seed(123)

    def random_tensor(shape):
        return torch.randn(shape, device=device, generator=generator).to(dtype).requires_grad_()

    heads = (query_heads, query_heads // 4, query_heads // 4)
    inputs = tuple(
        random_tensor((*tokens, num_heads, dim))
        for tokens in ((prompt_length,), response_shape)
        for num_heads in heads
    )
    reference_inputs = tuple(tensor.detach().float().requires_grad_() for tensor in inputs)
    options = {}
    if packed:
        cu_seqlens = torch.tensor([0, *lengths], dtype=torch.int32, device=device).cumsum(
            dim=0, dtype=torch.int32,
        )
        options = dict(cu_seqlens=cu_seqlens, max_seqlen=max(lengths))

    outputs = dualkv_fa4(*inputs, **options, return_lse=return_lse)
    expected = _replicated_reference(reference_inputs, lengths, packed)[:len(outputs)]
    assert len(outputs) == (4 if return_lse else 2)
    atol, rtol = {
        torch.float32: (1e-5, 1e-5),
        torch.float16: (3e-3, 6e-3),
        torch.bfloat16: (2e-2, 3e-2),
    }[dtype]
    for i, (output, reference) in enumerate(zip(outputs, expected)):
        assert output.dtype == (dtype if i < 2 else torch.float32)
        torch.testing.assert_close(output.float(), reference, atol=atol, rtol=rtol)

    cotangents = tuple(
        torch.randn(tensor.shape, device=device, dtype=tensor.dtype, generator=generator)
        for tensor in outputs
    )
    gradients = torch.autograd.grad(outputs, inputs, cotangents)
    reference_gradients = torch.autograd.grad(
        expected, reference_inputs, tuple(grad.float() for grad in cotangents),
    )
    for gradient, reference in zip(gradients, reference_gradients):
        torch.testing.assert_close(gradient.float(), reference, atol=atol, rtol=rtol)


@pytest.mark.parametrize("layout", ["fixed", "ragged"])
@pytest.mark.parametrize("return_lse", [False, True])
def test_composition_cpu(monkeypatch, layout, return_lse):
    fa4 = ModuleType("flash_attn.cute")
    fa4.flash_attn_func = _dense_attention
    fa4.flash_attn_varlen_func = _packed_attention
    monkeypatch.setitem(sys.modules, "flash_attn.cute", fa4)
    _assert_parity("cpu", torch.float32, layout, return_lse)


@pytest.mark.parametrize("layout", ["fixed", "ragged"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_composition_sm100(layout, dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("FA4 GPU parity requires an SM100-family CUDA device")
    _assert_parity("cuda", dtype, layout, return_lse=True)
