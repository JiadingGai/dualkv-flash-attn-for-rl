"""Shared-prompt attention composed from FlashAttention-4 operators."""

import torch


def dualkv_fa4(
    q_prompt: torch.Tensor,
    k_prompt: torch.Tensor,
    v_prompt: torch.Tensor,
    q_responses: torch.Tensor,
    k_responses: torch.Tensor,
    v_responses: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Attend causally within one prompt and a group of its responses.

    Prompt tensors have shape [P, heads, dim]. Response tensors have shape
    [N, R, heads, dim] or [total_R, heads, dim] with CUDA int32 cumulative
    lengths and a maximum response length. Each response's Q and KV have the
    same token layout. Inputs use FP16 or BF16, with positions already applied.

    Returns prompt and response outputs. With return_lse=True, also returns
    their log-sum-exp tensors with shape [P, Hq] and [N, R, Hq] or [total_R, Hq].
    Requires an FA4 build with autograd support for return_lse=True.
    """
    if cu_seqlens is None:
        if q_responses.ndim != 4 or max_seqlen is not None:
            raise ValueError("Use 4D tensors for fixed-length responses without length metadata.")
    elif q_responses.ndim != 3 or max_seqlen is None or max_seqlen <= 0:
        raise ValueError("Packed responses require 3D tensors and a positive max_seqlen.")

    from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

    prompt_q, prompt_k, prompt_v = (tensor.unsqueeze(0) for tensor in (q_prompt, k_prompt, v_prompt))
    prompt_out, prompt_lse = flash_attn_func(
        prompt_q, prompt_k, prompt_v, causal=True, return_lse=return_lse,
    )

    # Queries attend independently to every prompt key. A single batch item
    # shares the prompt K/V across both responses and their backward pass.
    cross_q = q_responses.reshape(1, -1, *q_responses.shape[-2:])
    cross_out, cross_lse = flash_attn_func(
        cross_q, prompt_k, prompt_v, causal=False, return_lse=True,
    )
    if cu_seqlens is None:
        private_out, private_lse = flash_attn_func(
            q_responses, k_responses, v_responses, causal=True, return_lse=True,
        )
    else:
        private_out, private_lse = flash_attn_varlen_func(
            q_responses, k_responses, v_responses,
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
            causal=True, return_lse=True,
        )

    cross_lse = cross_lse[0].transpose(0, 1).reshape(q_responses.shape[:-1])
    private_lse = private_lse.transpose(-1, -2)
    response_lse = torch.logaddexp(cross_lse, private_lse)
    cross_weight = (cross_lse - response_lse).exp().unsqueeze(-1)
    private_weight = (private_lse - response_lse).exp().unsqueeze(-1)
    response_out = (
        cross_out.reshape_as(private_out).float() * cross_weight
        + private_out.float() * private_weight
    ).to(private_out.dtype)

    if return_lse:
        return prompt_out[0], response_out, prompt_lse[0].transpose(0, 1), response_lse
    return prompt_out[0], response_out
