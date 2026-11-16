"""Two-call shared-prompt attention for the aligned SM100 Block E shapes."""

from dataclasses import dataclass
from functools import lru_cache

import torch

Q_BLOCK = 256
KV_BLOCK = 128


@dataclass(frozen=True)
class SparseTiles:
    mask_block_cnt: torch.Tensor
    mask_block_idx: torch.Tensor
    full_block_cnt: torch.Tensor
    full_block_idx: torch.Tensor
    block_size: tuple[int, int] = (Q_BLOCK, KV_BLOCK)


@dataclass(frozen=True)
class DualKVSparsePlan:
    prompt_length: int
    response_length: int
    num_responses: int
    forward: SparseTiles
    backward: SparseTiles


def _pack_rows(rows: list[list[int]], device: torch.device | str):
    counts = [len(row) for row in rows]
    width = max(1, max(counts))
    indices = [row + [0] * (width - size) for row, size in zip(rows, counts)]
    return (
        torch.tensor(counts, dtype=torch.int32, device=device)[None, None],
        torch.tensor(indices, dtype=torch.int32, device=device)[None, None],
    )


def build_sparse_plan(
    prompt_length: int,
    response_length: int,
    num_responses: int,
    device: torch.device | str,
) -> DualKVSparsePlan:
    """Build head-broadcast tile lists once, outside the timed region."""
    if (
        prompt_length <= 0
        or prompt_length % KV_BLOCK
        or response_length <= 0
        or response_length % Q_BLOCK
        or num_responses <= 0
    ):
        raise ValueError("Expected positive P, R, N with P divisible by 128 and R by 256")

    prompt_blocks = prompt_length // KV_BLOCK
    response_q_blocks = response_length // Q_BLOCK
    response_kv_blocks = response_length // KV_BLOCK
    num_kv_blocks = prompt_blocks + num_responses * response_kv_blocks
    q_to_kv_full, q_to_kv_mask = [], []
    kv_to_q_full: list[list[int]] = [[] for _ in range(num_kv_blocks)]
    kv_to_q_mask: list[list[int]] = [[] for _ in range(num_kv_blocks)]
    prefix = list(range(prompt_blocks))
    kv_per_q = Q_BLOCK // KV_BLOCK
    for response in range(num_responses):
        private_begin = prompt_blocks + response * response_kv_blocks
        for q_tile in range(response_q_blocks):
            q_index = response * response_q_blocks + q_tile
            diagonal = private_begin + q_tile * kv_per_q
            full = prefix + list(range(private_begin, diagonal))
            masked = list(range(diagonal, diagonal + kv_per_q))
            q_to_kv_full.append(full)
            q_to_kv_mask.append(masked)
            for k_index in full:
                kv_to_q_full[k_index].append(q_index)
            for k_index in masked:
                kv_to_q_mask[k_index].append(q_index)

    return DualKVSparsePlan(
        prompt_length, response_length, num_responses,
        SparseTiles(*_pack_rows(q_to_kv_mask, device), *_pack_rows(q_to_kv_full, device)),
        SparseTiles(*_pack_rows(kv_to_q_mask, device), *_pack_rows(kv_to_q_full, device)),
    )


def _response_mask(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
    prompt_length, response_length = aux_scalars
    response_start = prompt_length + q_idx - q_idx % response_length
    return (kv_idx < prompt_length) | (
        (kv_idx >= response_start) & (kv_idx <= prompt_length + q_idx)
    )


@lru_cache(maxsize=1)
def _get_mask_mod():
    import cutlass.cute as cute

    return cute.jit(_response_mask)


def dualkv_fa4_sparse(
    q_prompt: torch.Tensor,
    k_packed: torch.Tensor,
    v_packed: torch.Tensor,
    q_responses: torch.Tensor,
    plan: DualKVSparsePlan,
    *,
    return_lse: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run causal prompt self-attention and one block-sparse response call.

    Q has separate prompt [P,Hq,d] and response [N,R,Hq,d] streams. Packed
    K and V each store [P,R1,...,RN] at [P+N*R,Hkv,d]. The two calls share
    storage through views, so autograd adds both prompt KV contributions.
    """
    from cutlass import Int32
    from flash_attn.cute import flash_attn_func
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch

    prompt_length = plan.prompt_length
    if (
        q_prompt.ndim != 3
        or q_prompt.shape[0] != prompt_length
        or q_responses.ndim != 4
        or q_responses.shape[:2] != (plan.num_responses, plan.response_length)
        or k_packed.ndim != 3
        or v_packed.ndim != 3
        or k_packed.shape[0] != prompt_length + plan.num_responses * plan.response_length
        or v_packed.shape[0] != k_packed.shape[0]
    ):
        raise ValueError("Prompt, response, and packed KV shapes must match the sparse plan")

    def as_fa4(tiles: SparseTiles) -> BlockSparseTensorsTorch:
        return BlockSparseTensorsTorch(
            mask_block_cnt=tiles.mask_block_cnt,
            mask_block_idx=tiles.mask_block_idx,
            full_block_cnt=tiles.full_block_cnt,
            full_block_idx=tiles.full_block_idx,
            block_size=tiles.block_size,
        )

    prompt_out, prompt_lse = flash_attn_func(
        q_prompt[None], k_packed[None, :prompt_length], v_packed[None, :prompt_length],
        causal=True, return_lse=return_lse,
    )
    response_out, response_lse = flash_attn_func(
        q_responses.flatten(0, 1)[None], k_packed[None], v_packed[None],
        pack_gqa=False,
        mask_mod=_get_mask_mod(),
        aux_scalars=(Int32(prompt_length), Int32(plan.response_length)),
        block_sparse_tensors=as_fa4(plan.forward),
        block_sparse_tensors_bwd=as_fa4(plan.backward),
        return_lse=return_lse,
    )
    response_out = response_out[0].unflatten(0, q_responses.shape[:2])
    if return_lse:
        return (
            prompt_out[0], response_out, prompt_lse[0].transpose(0, 1),
            response_lse[0].transpose(0, 1).unflatten(0, q_responses.shape[:2]),
        )
    return prompt_out[0], response_out
