#!/usr/bin/env bash
# Use the gemma4-dev Python environment and a running KernelGYM evaluator.
# For inspect_ptx, apply kernelgym_capture_ptx.patch to the evaluator checkout
# and set KERNELGYM_CAPTURE_PTX=1 in the GPU worker environment.
# TRAIN_FILE and VAL_FILE accept the published Dr. Kernel Parquet files directly.
# Run on one 8-GPU training node. Set SP_SIZE=1 for the control, or 8 for SP.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
: "${KERNELGYM_SERVER_URL:?set to the KernelGYM HTTP endpoint}"
: "${TRAIN_FILE:?set to the Dr. Kernel training Parquet file}"
: "${VAL_FILE:?set to the Dr. Kernel validation Parquet file}"
sp_size="${SP_SIZE:-8}"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"

exec "${PYTHON:-python3}" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    "data.train_files=$TRAIN_FILE" "data.val_files=$VAL_FILE" \
    data.train_batch_size=8 data.max_prompt_length=4096 data.max_response_length=8192 \
    "actor_rollout_ref.model.path=${MODEL_DIR:-google/gemma-4-31B-it}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.use_dualkv=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    "actor_rollout_ref.actor.ulysses_sequence_parallel_size=$sp_size" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.max_model_len=12288 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.agent.default_agent_loop=kernelgym_triton \
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$repo_dir/experiments/kernelgym_triton_agent.yaml" \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=gemma4 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=3 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=1280 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=$repo_dir/experiments/kernelgym_triton_tools.yaml" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.KERNELGYM_SERVER_URL='$KERNELGYM_SERVER_URL'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='$PYTHONPATH'" \
    trainer.n_gpus_per_node=8 trainer.nnodes=1 \
    trainer.total_training_steps=3 trainer.val_before_train=False \
    trainer.save_freq=-1 trainer.test_freq=-1 trainer.resume_mode=disable \
    trainer.project_name=dualkv-kernelgym "trainer.experiment_name=gemma4-31b-sp$sp_size" \
    'trainer.logger=["console"]' \
    "$@"
