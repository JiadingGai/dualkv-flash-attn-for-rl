#!/usr/bin/env python3
"""Measure post-training prompt/response lengths without running an LLM.

The GSM8K adapter intentionally mirrors:
  verl/examples/data_preprocess/gsm8k.py

Its stored reference solutions are response-length proxies. They are not
claimed to be sampled RL rollouts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=script_dir / "workload_length_datasets.yaml",
    )
    parser.add_argument("--dataset-key", default="gsm8k")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Override the configured sample cap; omit to use every example.",
    )
    return parser.parse_args()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def hf_revision(repo_id: str, repo_type: str, revision: str) -> str | None:
    api = HfApi()
    try:
        if repo_type == "dataset":
            return api.dataset_info(repo_id, revision=revision).sha
        return api.model_info(repo_id, revision=revision).sha
    except Exception as exc:  # Metadata failure must not invalidate analysis.
        print(f"warning: could not resolve {repo_type} revision: {exc}")
        return None


def select_dataset_config(config: dict[str, Any], key: str) -> dict[str, Any]:
    matches = [item for item in config["datasets"] if item["key"] == key]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one dataset with key={key!r}")
    return matches[0]


def gsm8k_messages(example: dict[str, Any], dataset_cfg: dict[str, Any]) -> list[dict[str, str]]:
    question = example["question"]
    suffix = dataset_cfg["instruction_suffix"]
    return [{"role": "user", "content": f"{question} {suffix}"}]


def build_prompt(
    adapter: str,
    example: dict[str, Any],
    dataset_cfg: dict[str, Any],
) -> list[dict[str, str]]:
    if adapter == "gsm8k_verl":
        return gsm8k_messages(example, dataset_cfg)
    raise ValueError(f"unsupported prompt adapter: {adapter}")


def encode_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    chat_kwargs: dict[str, Any],
) -> tuple[list[int], str]:
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        **chat_kwargs,
    )
    if isinstance(encoded, Mapping):
        ids = encoded["input_ids"]
    else:
        ids = encoded
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("expected one tokenized prompt")
        ids = ids[0]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **chat_kwargs,
    )
    ids = list(ids)
    independently_encoded = tokenizer.encode(rendered, add_special_tokens=False)
    if ids != independently_encoded:
        raise AssertionError("chat-template token IDs do not match rendered-text tokenization")
    return ids, rendered


def response_text(example: dict[str, Any], dataset_cfg: dict[str, Any]) -> str | None:
    if dataset_cfg["response_source"] == "reference_solution_proxy":
        return example.get("answer")
    return None


def rho(prompt_tokens: int, response_tokens: int, rollout_multiplicity: int) -> float:
    n = rollout_multiplicity
    return n * (prompt_tokens + response_tokens) / (prompt_tokens + n * response_tokens)


def sampled_indices(length: int, cap: int | None, seed: int) -> list[int]:
    if cap is None or cap >= length:
        return list(range(length))
    if cap <= 0:
        raise ValueError("max_examples must be positive")
    return sorted(random.Random(seed).sample(range(length), cap))


def percentile(series: pd.Series, q: float) -> float:
    return float(series.quantile(q, interpolation="linear"))


def summarize(
    frame: pd.DataFrame,
    dataset_cfg: dict[str, Any],
    rollout_multiplicities: list[int],
) -> pd.DataFrame:
    row: dict[str, Any] = {
        "dataset": dataset_cfg["name"],
        "config": dataset_cfg["config"],
        "split": dataset_cfg["split"],
        "domain": dataset_cfg["domain"],
        "examples": len(frame),
        "prompt_p10": percentile(frame["prompt_tokens"], 0.10),
        "prompt_p50": percentile(frame["prompt_tokens"], 0.50),
        "prompt_p90": percentile(frame["prompt_tokens"], 0.90),
        "prompt_p99": percentile(frame["prompt_tokens"], 0.99),
        "response_p50": percentile(frame["response_tokens"], 0.50),
        "response_p90": percentile(frame["response_tokens"], 0.90),
        "response_p99": percentile(frame["response_tokens"], 0.99),
        "prompt_response_ratio_p50": percentile(frame["prompt_response_ratio"], 0.50),
        "prompt_response_ratio_p90": percentile(frame["prompt_response_ratio"], 0.90),
        "truncated_examples": int(frame["truncated"].sum()),
        "truncated_fraction": float(frame["truncated"].mean()),
    }
    for n in rollout_multiplicities:
        column = f"rho_n{n}"
        row[f"{column}_p25"] = percentile(frame[column], 0.25)
        row[f"{column}_p50"] = percentile(frame[column], 0.50)
        row[f"{column}_p75"] = percentile(frame[column], 0.75)
    return pd.DataFrame([row])


def plot_prompt_cdf(frame: pd.DataFrame, output_dir: Path) -> None:
    values = np.sort(frame["prompt_tokens"].to_numpy())
    cdf = np.arange(1, len(values) + 1) / len(values)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.step(values, cdf, where="post", linewidth=2)
    ax.set_xlabel("Prompt tokens")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("GSM8K train prompts (Qwen3 chat template)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"prompt_length_cdf.{suffix}", dpi=200)
    plt.close(fig)


def plot_rho(
    frame: pd.DataFrame,
    rollout_multiplicities: list[int],
    output_dir: Path,
) -> None:
    columns = [f"rho_n{n}" for n in rollout_multiplicities]
    data = [frame[column].to_numpy() for column in columns]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.boxplot(data, tick_labels=[str(n) for n in rollout_multiplicities], showfliers=False)
    ax.set_xlabel("Rollout multiplicity N")
    ax.set_ylabel(r"Token-reduction ratio $\rho$")
    ax.set_title("GSM8K reference-response proxy")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"rho_by_dataset.{suffix}", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    dataset_cfg = select_dataset_config(config, args.dataset_key)
    tokenizer_cfg = config["tokenizer"]
    analysis_cfg = config["analysis"]
    rollout_multiplicities = [int(n) for n in analysis_cfg["rollout_multiplicities"]]
    max_prompt_tokens = int(analysis_cfg["max_prompt_tokens"])
    validation_examples = int(analysis_cfg["validation_examples"])
    sample_cap = args.max_examples
    if sample_cap is None:
        sample_cap = dataset_cfg.get("max_examples")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_cfg["name_or_path"],
        revision=tokenizer_cfg["revision"],
        use_fast=bool(tokenizer_cfg.get("use_fast", True)),
    )
    chat_kwargs = dict(tokenizer_cfg.get("apply_chat_template_kwargs", {}))
    dataset = load_dataset(
        dataset_cfg["name"],
        dataset_cfg["config"],
        split=dataset_cfg["split"],
        revision=dataset_cfg["revision"],
    )
    indices = sampled_indices(len(dataset), sample_cap, int(dataset_cfg["seed"]))

    records: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for output_index, source_index in enumerate(indices):
        example = dataset[source_index]
        messages = build_prompt(dataset_cfg["prompt_adapter"], example, dataset_cfg)
        prompt_ids, rendered_prompt = encode_prompt(tokenizer, messages, chat_kwargs)
        answer = response_text(example, dataset_cfg)
        if answer is None:
            raise ValueError("GSM8K analysis requires stored reference responses")
        response_ids = tokenizer.encode(answer, add_special_tokens=False)
        p = len(prompt_ids)
        r = len(response_ids)
        if r == 0:
            raise ValueError(f"empty tokenized response at source index {source_index}")
        record: dict[str, Any] = {
            "dataset": dataset_cfg["name"],
            "domain": dataset_cfg["domain"],
            "split": dataset_cfg["split"],
            "id": f"{dataset_cfg['split']}:{source_index}",
            "source_index": source_index,
            "prompt_tokens": p,
            "prompt_tokens_post_truncation": min(p, max_prompt_tokens),
            "response_tokens": r,
            "prompt_response_ratio": p / r,
            "truncated": p > max_prompt_tokens,
        }
        for n in rollout_multiplicities:
            record[f"rho_n{n}"] = rho(p, r, n)
        records.append(record)
        if output_index < validation_examples:
            validation.append(
                {
                    "id": record["id"],
                    "question": example["question"],
                    "reference_answer": answer,
                    "rendered_prompt": rendered_prompt,
                    "prompt_token_ids": prompt_ids,
                    "response_token_ids": response_ids,
                    "prompt_tokens": p,
                    "response_tokens": r,
                }
            )

    frame = pd.DataFrame.from_records(records)
    if len(frame) != len(indices):
        raise AssertionError("row count changed during analysis")
    if not frame["id"].is_unique:
        raise AssertionError("example identifiers are not unique")
    if (frame["prompt_tokens"] <= 0).any() or (frame["response_tokens"] <= 0).any():
        raise AssertionError("all prompts and responses must be non-empty")
    for n in rollout_multiplicities:
        values = frame[f"rho_n{n}"]
        if not ((values >= 1.0) & (values <= float(n))).all():
            raise AssertionError(f"rho_n{n} is outside [1, N]")

    summary = summarize(frame, dataset_cfg, rollout_multiplicities)
    frame.to_parquet(args.output_dir / "per_example.parquet", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    with (args.output_dir / "validation_samples.json").open("w", encoding="utf-8") as handle:
        json.dump(validation, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    plot_prompt_cdf(frame, args.output_dir)
    plot_rho(frame, rollout_multiplicities, args.output_dir)
    installed = sorted(
        {
            f"{distribution.metadata['Name']}=={distribution.version}"
            for distribution in importlib.metadata.distributions()
            if distribution.metadata["Name"]
        },
        key=str.casefold,
    )
    (args.output_dir / "environment_freeze.txt").write_text(
        "\n".join(installed) + "\n",
        encoding="utf-8",
    )

    source_repo = Path(__file__).resolve().parents[1]
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_semantics": {
            "prompt": "Question plus the exact veRL GSM8K instruction, rendered with the Qwen3 chat template and generation prompt.",
            "response": "Stored GSM8K reference solution token count; a proxy, not an LLM-generated or RL rollout response.",
            "rho": "N*(P+R)/(P+N*R), evaluated per stored prompt/reference-response pair.",
            "truncation": f"Flagged when pre-truncation prompt length exceeds {max_prompt_tokens} tokens; rho uses the pre-truncation length.",
            "llm_inference": False,
        },
        "dataset": {
            **dataset_cfg,
            "resolved_revision": hf_revision(
                dataset_cfg["name"], "dataset", dataset_cfg["revision"]
            ),
            "huggingface_fingerprint": getattr(dataset, "_fingerprint", None),
            "source_examples": len(dataset),
            "analyzed_examples": len(frame),
        },
        "tokenizer": {
            **tokenizer_cfg,
            "resolved_revision": hf_revision(
                tokenizer_cfg["name_or_path"], "model", tokenizer_cfg["revision"]
            ),
            "class": tokenizer.__class__.__name__,
            "chat_template_sha256": sha256_text(tokenizer.chat_template or ""),
        },
        "analysis": analysis_cfg,
        "config_path": str(args.config.resolve()),
        "config_sha256": sha256_text(args.config.read_text(encoding="utf-8")),
        "source_repo": {"path": str(source_repo), **git_state(source_repo)},
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: package_version(name)
                for name in (
                    "datasets",
                    "huggingface-hub",
                    "Jinja2",
                    "matplotlib",
                    "numpy",
                    "pandas",
                    "pyarrow",
                    "PyYAML",
                    "transformers",
                )
            },
        },
        "artifacts": [
            "per_example.parquet",
            "summary.csv",
            "metadata.json",
            "validation_samples.json",
            "environment_freeze.txt",
            "prompt_length_cdf.png",
            "prompt_length_cdf.pdf",
            "rho_by_dataset.png",
            "rho_by_dataset.pdf",
        ],
    }
    with (args.output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(summary.to_string(index=False))
    print(f"wrote {len(frame)} rows to {args.output_dir}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
