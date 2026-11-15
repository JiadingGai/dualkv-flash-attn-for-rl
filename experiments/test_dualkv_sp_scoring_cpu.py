"""Check DualKV fused PPO scoring and gradients with CPU Gloo.

Run with Python to test SP=1, 2, 4, 8, 16, and 32. Pass one or more SP
degrees to run a subset. The Triton head uses a CPU reference operator.
"""

import argparse
import ast
import importlib.util
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers.modeling_outputs import BaseModelOutputWithPast

PACKAGE = Path(__file__).resolve().parents[1] / "verl" / "verl"
ACTOR_FILE = PACKAGE / "workers" / "actor" / "dp_actor.py"
SP_DEGREES = (1, 2, 4, 8, 16, 32)


def import_source(name, relative_path):
    # Loading these files directly avoids importing Ray-dependent verl startup.
    spec = importlib.util.spec_from_file_location(name, PACKAGE / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_actor_helpers():
    tree = ast.parse(ACTOR_FILE.read_text(), filename=str(ACTOR_FILE))
    scope = {"torch": torch}
    names = {"_dualkv_repack", "_dualkv_extract_logprobs_fused"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(ACTOR_FILE), "exec"), scope)
    return scope["_dualkv_repack"], scope["_dualkv_extract_logprobs_fused"]


def install_cpu_triton_stub():
    # Both wrapper paths are exercised, with only the GPU-specific head replaced.
    def linear_cross_entropy(hidden, weight, labels, temperature, reduction):
        assert reduction == "none"
        logp = ((hidden @ weight.T) / temperature).log_softmax(-1)
        return logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1), -(logp.exp() * logp).sum(-1)

    name = "verl.utils.kernel.linear_cross_entropy"
    stub = ModuleType(name)
    stub.linear_cross_entropy = linear_cross_entropy
    sys.modules[name] = stub


def pack_inputs(repack):
    prompt = [1, 5, 3]
    responses = ([4, 6, 7, 8, 2, 5, 9, 3, 2], [7, 2, 9, 1, 4])
    originals = [prompt + response for response in responses]
    ids = torch.tensor([sum(originals, [])])
    offsets = torch.tensor([0, len(originals[0]), ids.numel()])
    positions = torch.tensor([sum([list(range(len(seq))) for seq in originals], [])])
    packed_ids, packed_positions, context, info = repack(ids, offsets, positions, [len(prompt)], [2])
    prompt_ends = [g["prompt_start"] + g["prompt_len"] - 1 for g in info["group_info"]]
    return packed_ids, packed_positions, context, info, prompt_ends


def entropy(logits):
    logp = logits.log_softmax(-1)
    return -(logp.exp() * logp).sum(-1)


def score(forward, extract, ulysses, hidden, weight, ids, positions, labels, context, info, prompt_ends, pad):
    model = SimpleNamespace(
        config=SimpleNamespace(output_attentions=False, output_hidden_states=False),
        model=lambda **_: BaseModelOutputWithPast(last_hidden_state=hidden.unsqueeze(0)),
        lm_head=SimpleNamespace(weight=weight),
    )
    kwargs = {} if labels is None else {"shift_labels": labels}
    result = forward(
        model, input_ids=ids, position_ids=positions, return_dict=True,
        temperature=0.73, dualkv_context=context, dualkv_shared_positions=prompt_ends, **kwargs,
    )
    logp = ulysses.gather_outputs_and_unpad(result.log_probs.squeeze(0), 0, 0, pad)
    ent = ulysses.gather_outputs_and_unpad(result.entropy.squeeze(0), 0, 0, pad)
    values = extract(logp, ent, result.shared_logits, info, 9, 2, True, entropy)
    return values, result.shared_logits


def objective(logp, entropy, _nan):
    weights = torch.linspace(0.13, 1.51, logp.numel()).reshape(logp.shape)
    return (weights * logp).sum() + 0.2 * (weights.flip(-1) * entropy).sum()


def check_case(rank, world, forward, repack, extract, ulysses):
    ids, positions, context, info, prompt_ends = pack_inputs(repack)
    generator = torch.Generator().manual_seed(5423)
    features = torch.randn((ids.numel(), 5), generator=generator)
    backbone = torch.randn((5, 7), generator=generator, requires_grad=True)
    weight = torch.randn((10, 7), generator=generator, requires_grad=True)
    labels = ids.roll(-1, dims=1)

    ulysses.set_ulysses_sequence_parallel_group(None)
    reference_hidden = features @ backbone
    expected, expected_shared = score(
        forward, extract, ulysses, reference_hidden, weight, ids, positions,
        None, context, info, prompt_ends, 0,
    )
    ref_hidden_grad, ref_backbone_grad, ref_weight_grad = torch.autograd.grad(
        objective(*expected), (reference_hidden, backbone, weight),
    )

    ulysses.set_ulysses_sequence_parallel_group(dist.group.WORLD)
    local_ids, local_positions, pad = ulysses.ulysses_pad_and_slice_inputs(ids, positions, world)
    local_labels, _, _ = ulysses.ulysses_pad_and_slice_inputs(labels, sp_size=world)
    local_hidden = ulysses.slice_input_tensor(features, dim=0) @ backbone
    actual, actual_shared = score(
        forward, extract, ulysses, local_hidden, weight, local_ids, local_positions,
        local_labels, context, info, prompt_ends, pad,
    )
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual_shared, expected_shared)
    assert not actual[2].any()

    # Independently score the actual response token at every within-response
    # shard crossing, plus each response's distinct first token.
    logits = ((reference_hidden @ weight.T) / 0.73).log_softmax(-1)
    width = local_ids.size(1)
    crossing_count = 0
    for response, (start, stop) in enumerate(info["response_slices"]):
        first_token = ids[0, start]
        torch.testing.assert_close(actual[0][response, 0], logits[prompt_ends[0], first_token])
        for source in range(start, stop - 1):
            if (source + 1) % width == 0:
                target = ids[0, source + 1]
                assert ids[0, source + 1 - width] != target, "test must catch the wrong local rollover"
                torch.testing.assert_close(actual[0][response, source + 1 - start], logits[source, target])
                crossing_count += 1
    assert (crossing_count > 0) == (world > 1)
    empty_ranks = world - len({position // width for position in prompt_ends})
    assert empty_ranks == world - 1

    hidden_grad, backbone_grad, weight_grad = torch.autograd.grad(
        objective(*actual), (local_hidden, backbone, weight),
    )
    local_reference_grad = ulysses.slice_input_tensor(ref_hidden_grad, dim=0)
    torch.testing.assert_close(hidden_grad / world, local_reference_grad, atol=1e-5, rtol=1e-5)
    # Match FSDP's averaging across the identical replicated SP losses.
    for grad, expected_grad in ((backbone_grad, ref_backbone_grad), (weight_grad, ref_weight_grad)):
        dist.all_reduce(grad)
        torch.testing.assert_close(grad / world, expected_grad, atol=1e-5, rtol=1e-5)
    if rank == 0:
        print(f"SP={world} {forward.__name__}: logp, entropy, first-token and seam scores, "
              f"hidden and averaged parameter gradients match SP=1 "
              f"({crossing_count} response seams, {empty_ranks} ownerless ranks).", flush=True)


def run_rank(rank, world, rendezvous):
    torch.set_num_threads(1)
    ulysses = import_source("verl.utils.ulysses", "utils/ulysses.py")
    import_source("verl.utils.experimental.torch_functional", "utils/experimental/torch_functional.py")
    dense = import_source("dualkv_main_dense_common", "models/transformers/dense_common.py")
    repack, extract = load_actor_helpers()
    install_cpu_triton_stub()
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=90),
    )
    try:
        for forward in (dense.forward_with_torch_backend, dense.forward_with_triton_backend):
            check_case(rank, world, forward, repack, extract, ulysses)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world_sizes", type=int, nargs="*", metavar="SP")
    args = parser.parse_args()
    world_sizes = args.world_sizes or SP_DEGREES
    if any(size not in SP_DEGREES for size in world_sizes):
        parser.error(f"SP degrees must be in {SP_DEGREES}")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    for world_size in world_sizes:
        with tempfile.TemporaryDirectory(prefix="dualkv-main-gloo-") as tmp:
            address = (Path(tmp) / "rendezvous").as_uri()
            mp.spawn(run_rank, args=(world_size, address), nprocs=world_size, join=True)
