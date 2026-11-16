"""Validate sparse tile ownership and parity against replicated FP32 attention."""

import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from experiments import dualkv_fa4_sparse as sparse
from experiments.dualkv_fa4 import dualkv_fa4
from experiments.dualkv_fa4_sparse import build_sparse_plan, dualkv_fa4_sparse
from experiments.reproduce_table1_b200 import R, WORKLOADS
from experiments.test_dualkv_fa4 import _dense_attention, _packed_attention, _replicated_reference


def _causal_mask(prompt_length, response_length, num_responses):
    """Token-level oracle: each response starts a fresh causal sequence."""
    response = torch.block_diag(
        *([torch.ones((response_length, response_length), dtype=torch.bool).tril()] * num_responses)
    )
    prompt = torch.ones((len(response), prompt_length), dtype=torch.bool)
    return torch.cat((prompt, response), dim=1)


def _listed_tiles(desc, shape):
    """Decode tile tables and reject overlapping or duplicate entries."""
    members = torch.zeros(shape, dtype=torch.int8)
    for kind, counts, indices in (
        (1, desc.mask_block_cnt, desc.mask_block_idx),
        (2, desc.full_block_cnt, desc.full_block_idx),
    ):
        assert counts.shape == (1, 1, shape[0])
        assert indices.shape[:3] == counts.shape
        assert counts.dtype == indices.dtype == torch.int32
        for outer, count in enumerate(counts[0, 0].tolist()):
            assert 0 <= count <= indices.shape[-1]
            inner = indices[0, 0, outer, :count].long()
            assert ((inner >= 0) & (inner < shape[1])).all()
            assert inner.unique().numel() == count
            assert (members[outer, inner] == 0).all()
            members[outer, inner] = kind
    return members


def _assert_tile_tables(plan, expected):
    assert plan.forward.block_size == plan.backward.block_size
    torch.testing.assert_close(_listed_tiles(plan.forward, expected.shape), expected)
    torch.testing.assert_close(_listed_tiles(plan.backward, expected.T.shape), expected.T)


@pytest.mark.parametrize("prompt_length,response_length,num_responses", [
    (256, 256, 1), (384, 512, 2), (384, 256, 4),
])
def test_sparse_plan_matches_causal_mask(prompt_length, response_length, num_responses):
    plan = build_sparse_plan(prompt_length, response_length, num_responses, "cpu")
    q_block, kv_block = plan.forward.block_size
    causal = _causal_mask(prompt_length, response_length, num_responses)
    q_blocks, kv_blocks = causal.shape[0] // q_block, causal.shape[1] // kv_block
    tokens = causal.reshape(q_blocks, q_block, kv_blocks, kv_block)
    # 0 = skip, 1 = use the callback, 2 = every query/key pair is visible.
    expected = tokens.any(dim=(1, 3)).to(torch.int8) + tokens.all(dim=(1, 3)).to(torch.int8)
    _assert_tile_tables(plan, expected)


@pytest.mark.parametrize("num_responses,prompt_length", WORKLOADS)
def test_sparse_plan_block_e_shapes(num_responses, prompt_length):
    plan = build_sparse_plan(prompt_length, R, num_responses, "cpu")
    q_block, kv_block = plan.forward.block_size
    q_start = torch.arange(0, num_responses * R, q_block)[:, None]
    k_start = torch.arange(0, prompt_length + num_responses * R, kv_block)[None, :]
    # Classify with causal bounds at each tile's first/last token. This oracle
    # works at tile granularity even for the longest benchmark workloads.
    prompt = k_start < prompt_length
    private_key = k_start - prompt_length
    own_response = q_start // R == private_key // R
    any_visible = prompt | (own_response & (private_key <= q_start + q_block - 1))
    all_visible = prompt | (own_response & (private_key + kv_block - 1 <= q_start))
    _assert_tile_tables(plan, any_visible.to(torch.int8) + all_visible.to(torch.int8))


def _reference(inputs, prompt_length, response_length, num_responses):
    q_prompt, k_packed, v_packed, q_responses = inputs
    k_prompt, k_responses = k_packed.split((prompt_length, response_length * num_responses))
    v_prompt, v_responses = v_packed.split((prompt_length, response_length * num_responses))
    return _replicated_reference(
        (q_prompt, k_prompt, v_prompt, q_responses,
         k_responses.unflatten(0, (num_responses, response_length)),
         v_responses.unflatten(0, (num_responses, response_length))),
        [response_length] * num_responses,
        packed=False,
    )


def _assert_parity(prompt_length, response_length, num_responses, device, dtype, *, return_lse=True):
    query_heads, kv_heads, dim = (32, 8, 128) if device == "cuda" else (4, 1, 8)
    generator = torch.Generator(device=device).manual_seed(631)
    packed_length = prompt_length + num_responses * response_length
    shapes = (
        (prompt_length, query_heads, dim),
        (packed_length, kv_heads, dim),
        (packed_length, kv_heads, dim),
        (num_responses, response_length, query_heads, dim),
    )
    inputs = tuple(torch.randn(shape, device=device, dtype=dtype, generator=generator)
                   .requires_grad_() for shape in shapes)
    reference_inputs = tuple(tensor.detach().float().requires_grad_() for tensor in inputs)
    plan = build_sparse_plan(prompt_length, response_length, num_responses, device)
    actual = dualkv_fa4_sparse(*inputs, plan, return_lse=return_lse)
    assert len(actual) == (4 if return_lse else 2)
    expected = _reference(reference_inputs, prompt_length, response_length, num_responses)[:len(actual)]
    atol, rtol = (3e-3, 6e-3) if dtype == torch.float16 else (1e-5, 1e-5)

    def check(name, actual_tensor, expected_tensor):
        torch.testing.assert_close(
            actual_tensor.float(), expected_tensor, atol=atol, rtol=rtol,
            msg=lambda error: f"{name}: {error}",
        )

    for name, result, reference in zip(("prompt O", "response O", "prompt LSE", "response LSE"),
                                      actual, expected):
        check(name, result, reference)

    gradients = tuple(torch.randn(tensor.shape, device=device, dtype=tensor.dtype, generator=generator)
                      for tensor in actual)
    actual_grads = torch.autograd.grad(actual, inputs, gradients)
    expected_grads = torch.autograd.grad(expected, reference_inputs,
                                         tuple(grad.float() for grad in gradients))
    for name, result, reference in zip(("prompt dQ", "packed dK", "packed dV", "response dQ"),
                                      actual_grads, expected_grads):
        check(name, result, reference)


@pytest.fixture
def cpu_fa4(monkeypatch):
    """Install a differentiable dense stand-in for FA4."""
    calls = []

    def attention(q, k, v, *, causal=False, return_lse=False, mask_mod=None, aux_scalars=None,
                  block_sparse_tensors=None, block_sparse_tensors_bwd=None, **kwargs):
        calls.append((k.data_ptr(), v.data_ptr()))
        if mask_mod is None:
            return _dense_attention(q, k, v, causal=causal, return_lse=return_lse)
        assert not causal
        _, q_len, q_heads, dim = q.shape
        _, kv_len, kv_heads, _ = k.shape
        q_block, kv_block = block_sparse_tensors.block_size
        shape = (q_len // q_block, kv_len // kv_block)
        tiles = _listed_tiles(block_sparse_tensors, shape)
        backward_tiles = _listed_tiles(block_sparse_tensors_bwd, shape[::-1]).T
        torch.testing.assert_close(tiles, backward_tiles)
        tokens = tiles.repeat_interleave(q_block, dim=0).repeat_interleave(kv_block, dim=1)
        callback = mask_mod(None, None, torch.arange(q_len)[:, None],
                            torch.arange(kv_len)[None, :], None, None, aux_scalars)
        visible = (tokens == 2) | ((tokens == 1) & callback)
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        k, v = (tensor.repeat_interleave(q_heads // kv_heads, dim=1) for tensor in (k, v))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(dim)
        scores = scores.masked_fill(~visible, -torch.inf)
        return (scores.softmax(dim=-1) @ v).transpose(1, 2), scores.logsumexp(dim=-1)

    cutlass = ModuleType("cutlass")
    cutlass.Int32 = int
    cutlass.cute = ModuleType("cutlass.cute")
    cutlass.cute.jit = lambda callback: callback
    fa4 = ModuleType("flash_attn.cute")
    fa4.flash_attn_func = attention
    fa4.flash_attn_varlen_func = _packed_attention
    block_sparsity = ModuleType("flash_attn.cute.block_sparsity")
    block_sparsity.BlockSparseTensorsTorch = SimpleNamespace
    for module in (cutlass, cutlass.cute, fa4, block_sparsity):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    sparse._get_mask_mod.cache_clear()
    try:
        yield calls
    finally:
        sparse._get_mask_mod.cache_clear()


def test_sparse_composition_cpu(cpu_fa4):
    _assert_parity(384, 256, 3, "cpu", torch.float32)
    # Exactly two attention calls reuse the same prompt K/V storage.
    assert len(cpu_fa4) == 2 and cpu_fa4[0] == cpu_fa4[1]


def test_sparse_composition_sm100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Block E sparse FA4 requires an SM100-family CUDA device")

    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        _assert_parity(256, 256, 1, "cuda", torch.float16, return_lse=False)
        # Same packed Q/K/V sizes, but R changes the callback's causal boundaries.
        _assert_parity(384, 512, 2, "cuda", torch.float16)
        _assert_parity(384, 256, 4, "cuda", torch.float16)
    finally:
        torch.set_float32_matmul_precision(precision)


def _assert_policy_update(device, dtype, method):
    """Compare one clipped policy update against a replicated FP32 actor."""
    from flash_attn.cute import flash_attn_func

    prompt_length, response_length, num_responses = 256, 256, 2
    query_heads, kv_heads, dim = (32, 8, 128) if device == "cuda" else (4, 1, 8)
    hidden_size, vocab_size = 16, 32
    generator = torch.Generator(device=device).manual_seed(854)

    def weight(rows, columns):
        values = torch.randn(rows, columns, device=device, generator=generator)
        return (values * columns**-0.5).requires_grad_()

    params = (
        weight(vocab_size, hidden_size),
        weight((query_heads + 2 * kv_heads) * dim, hidden_size),
        weight(vocab_size, query_heads * dim),
    )
    reference_params = tuple(p.detach().clone().requires_grad_() for p in params)
    prompt = torch.randint(vocab_size, (prompt_length,), device=device, generator=generator)
    responses = torch.randint(
        vocab_size, (num_responses, response_length), device=device, generator=generator,
    )
    # Give the shared prompt-end distribution different first-token targets.
    responses[:, 0] = torch.arange(num_responses, device=device)
    replicated = torch.cat((prompt.expand(num_responses, -1), responses), dim=1)

    def project(tokens, weights, attention_dtype):
        qkv = F.linear(F.embedding(tokens, weights[0]), weights[1])
        widths = (query_heads * dim, kv_heads * dim, kv_heads * dim)
        return tuple(x.unflatten(-1, (-1, dim)).to(attention_dtype).contiguous()
                     for x in qkv.split(widths, dim=-1))

    def score(predictors, lm_head):
        logits = F.linear(predictors.flatten(-2).float(), lm_head)
        return logits.log_softmax(dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)

    reference_output, _ = _dense_attention(
        *project(replicated, reference_params, torch.float32), causal=True, return_lse=False,
    )
    expected = score(reference_output[:, prompt_length - 1:-1], reference_params[2])

    if method == "stock":
        output, _ = flash_attn_func(
            *project(replicated, params, dtype), causal=True, return_lse=False,
        )
        predictors = output[:, prompt_length - 1:-1]
    else:
        q, k, v = project(torch.cat((prompt, responses.flatten())), params, dtype)
        q_response = q[prompt_length:].unflatten(0, responses.shape)
        if method == "sparse":
            plan = build_sparse_plan(prompt_length, response_length, num_responses, device)
            prompt_output, response_output = dualkv_fa4_sparse(
                q[:prompt_length], k, v, q_response, plan,
            )
        else:
            prompt_output, response_output = dualkv_fa4(
                q[:prompt_length], k[:prompt_length], v[:prompt_length], q_response,
                k[prompt_length:].unflatten(0, responses.shape),
                v[prompt_length:].unflatten(0, responses.shape),
            )
        predictors = torch.cat(
            (prompt_output[-1].expand(num_responses, 1, -1, -1), response_output[:, :-1]),
            dim=1,
        )
    actual = score(predictors, params[2])

    # Keep first-token gradients active and exercise both clipped branches away from their boundaries.
    offsets = torch.tensor([0.0, -0.3, 0.3], device=device)
    old_log_probs = expected.detach() + offsets[torch.arange(response_length, device=device) % 3]
    advantages = torch.tensor([[1.0], [-1.0]], device=device)

    def update(log_probs, weights):
        ratio = (log_probs - old_log_probs).exp()
        loss = -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()
        optimizer = torch.optim.SGD(weights, lr=0.25)
        loss.backward()
        optimizer.step()
        return loss

    before = tuple(p.detach().clone() for p in params)
    actual_loss = update(actual, params)
    expected_loss = update(expected, reference_params)
    atol = 2e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(actual[:, 0], expected[:, 0], atol=atol, rtol=0)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
    torch.testing.assert_close(actual_loss, expected_loss, atol=atol / 10, rtol=0)
    relative_tol = 0.02 if dtype == torch.float16 else 1e-4
    for name, start, param, reference in zip(("embedding", "QKV", "LM head"),
                                             before, params, reference_params):
        for stage, actual_value, expected_value in (
            ("gradient", param.grad, reference.grad),
            ("update", param.detach() - start, reference.detach() - start),
        ):
            relative_error = (actual_value - expected_value).norm() / expected_value.norm()
            assert relative_error <= relative_tol, f"{method} {name} {stage}: {relative_error:g}"


@pytest.mark.parametrize("method", ["stock", "composed", "sparse"])
def test_policy_update_cpu(cpu_fa4, method):
    _assert_policy_update("cpu", torch.float32, method)


@pytest.mark.parametrize("method", ["stock", "composed", "sparse"])
def test_policy_update_sm100(method):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Policy update requires an SM100-family CUDA device")

    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        _assert_policy_update("cuda", torch.float16, method)
    finally:
        torch.set_float32_matmul_precision(precision)
