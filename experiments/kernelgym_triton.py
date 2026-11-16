"""Triton evaluation and inspection tools for the VeRL Gemma pilot."""

import ast
import math
from uuid import uuid4

import httpx

from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.tools.base_tool import BaseTool, ToolResponse


_CANDIDATE_ERRORS = (
    "VALIDATION_ERROR",
    "COMPILATION_ERROR",
    "RUNTIME_ERROR",
    "CORRECTNESS_ERROR",
    "SYNTAX_ERROR",
    "IMPORT_ERROR",
    "INSTANTIATION_ERROR",
)


class KernelGymTritonLoop(ToolAgentLoop):
    async def run(self, sampling_params, **kwargs):
        messages = list(kwargs["raw_prompt"])
        last_message = messages[-1]
        messages[-1] = {
            **last_message,
            "content": last_message["content"] + (
                "\n\nFor this run, submit your complete Python implementation as raw source in "
                "evaluate_kernel's code argument, without Markdown. Call evaluate_kernel with an "
                "initial kernel. If the reply says PTX is available, call inspect_ptx. Otherwise "
                "call analyze_kernel. Use the feedback to revise the kernel, call evaluate_kernel "
                "again, and finish with a brief summary."
            ),
        }
        kwargs["raw_prompt"] = messages
        task = {
            "reference_code": kwargs["reward_model"]["ground_truth"],
            "entry_point": (kwargs.get("extra_info") or {}).get("entry_point") or "Model",
        }
        kwargs["tools_kwargs"] = {
            **(kwargs.get("tools_kwargs") or {}),
            "evaluate_kernel": task,
        }
        # Leave room for three tool replies and a closing assistant turn.
        output = await super().run({**sampling_params, "max_tokens": self.response_length // 5}, **kwargs)
        # VeRL turns tool failures into observations. Stop before GRPO consumes this batch.
        if "evaluator_error" in task:
            raise RuntimeError(f"KernelGYM evaluation failed: {task['evaluator_error']}")
        scores = output.extra_fields.get("kernel_scores", [])
        output.reward_score = task["last_score"] if len(scores) >= 2 else 0.0
        return output


class EvaluateKernelTool(BaseTool):
    async def execute(self, instance_id, parameters, *, agent_data, **kwargs):
        task = agent_data.tools_kwargs[self.name]
        code = parameters.get("code")
        task.pop("ptx", None)
        task["last_score"] = 0.0
        if not isinstance(code, str) or len(code.strip()) < 10 or len(code) > 100_000:
            return ToolResponse(text="Submit complete Python source in the code argument."), 0.0, {}

        task["last_code"] = code
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
                response = await client.post(
                    f"{self.config['server_url'].rstrip('/')}/evaluate",
                    json={
                        "task_id": uuid4().hex,
                        "reference_code": task["reference_code"],
                        "kernel_code": code,
                        "entry_point": task["entry_point"],
                        "backend": "triton",
                        "num_correct_trials": 5,
                        "num_perf_trials": 100,
                        "run_triton_detection": True,
                        "timeout": 120,
                    },
                )
                response.raise_for_status()
                result = response.json()
            score, feedback = _score_evaluation(result)
        except (httpx.HTTPError, ValueError) as error:
            task.setdefault("evaluator_error", str(error))
            return ToolResponse(text="KernelGYM evaluation unavailable."), 0.0, {}

        metadata = result.get("metadata")
        if score > 0 and isinstance(metadata, dict):
            ptx = metadata.get("triton_ptx")
            if isinstance(ptx, str) and ptx:
                task["ptx"] = ptx
                feedback += " PTX available."

        task["last_score"] = score
        agent_data.extra_fields.setdefault("kernel_scores", []).append(score)
        return ToolResponse(text=feedback), score, {}


def _score_evaluation(result):
    if not isinstance(result, dict):
        raise ValueError("Expected a KernelGYM result object.")

    status = result.get("status")
    error_code = result.get("error_code")
    error = str(result.get("error_message") or result.get("error") or "")
    correct = result.get("correctness")
    compiled = result.get("compiled")
    candidate_error = error_code in _CANDIDATE_ERRORS and correct is not True
    if (
        status not in ("completed", "failed")
        or error.startswith("Reference ")
        or ((status == "failed" or error_code is not None) and not candidate_error)
    ):
        raise ValueError(error or f"Unexpected KernelGYM result ({status}, {error_code}).")

    if result.get("decoy_kernel"):
        return 0.0, "The candidate did not execute the expected Triton kernel."
    if candidate_error or correct is False:
        return 0.0, f"Incorrect. Compiled: {bool(compiled)}. {error}"

    speedup = result.get("speedup")
    timings = (result.get("reference_runtime"), result.get("kernel_runtime"), speedup)
    if compiled is not True or correct is not True or not all(
        type(value) in (int, float) and math.isfinite(value) and value > 0 for value in timings
    ):
        raise ValueError("KernelGYM did not return valid timing for the correct candidate.")
    return 1.0 + min(speedup, 3.0), f"Correct. Speedup over PyTorch: {speedup:.3g}x."


class AnalyzeKernelTool(BaseTool):
    async def execute(self, instance_id, parameters, *, agent_data, **kwargs):
        code = agent_data.tools_kwargs["evaluate_kernel"].get("last_code")
        if code is None:
            return ToolResponse(text="Submit a kernel with evaluate_kernel first."), 0.0, {}
        return ToolResponse(text=analyze_triton_source(code)), 0.0, {}


class InspectPTXTool(BaseTool):
    async def execute(self, instance_id, parameters, *, agent_data, **kwargs):
        ptx = agent_data.tools_kwargs["evaluate_kernel"].get("ptx")
        if ptx is None:
            return ToolResponse(text="No PTX from the last evaluation."), 0.0, {}

        offset = parameters.get("offset", 0)
        if type(offset) is not int or not 0 <= offset < len(ptx):
            return ToolResponse(text="Use a valid zero-based PTX character offset."), 0.0, {}

        # Leave room for the range marker within the launcher's tool response cap.
        excerpt = ptx[offset : offset + 1200]
        if offset + len(excerpt) < len(ptx):
            line_end = excerpt.rfind("\n") + 1
            excerpt = excerpt[:line_end] if line_end else excerpt
            excerpt = f"// PTX excerpt. Next offset: {offset + len(excerpt)}\n{excerpt}"
        return ToolResponse(text=excerpt), 0.0, {}


def analyze_triton_source(code: str) -> str:
    """Inspect source without importing, compiling, or running it."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return f"Python syntax error on line {error.lineno}: {error.msg}."

    findings = ["Python syntax is valid."]
    if not any(isinstance(node, ast.ClassDef) and node.name == "ModelNew" for node in tree.body):
        findings.append("Define a top-level ModelNew class.")
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    launch_sites = sum(isinstance(func, ast.Subscript) for func in calls)
    if launch_sites == 0:
        findings.append("No kernel[grid](...) launch is visible in the source.")
    elif launch_sites > 1:
        findings.append("Multiple grid-call sites. Consider fusing consecutive launches where valid.")
    if any(isinstance(func, ast.Attribute) and ast.unparse(func) == "torch.cuda.synchronize" for func in calls):
        findings.append("Review whether torch.cuda.synchronize() is needed on the hot path.")
    return " ".join(findings)
