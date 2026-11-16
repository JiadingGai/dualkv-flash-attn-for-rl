"""CPU checks for the KernelGYM pilot's trajectory reward."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from experiments.kernelgym_triton import EvaluateKernelTool, KernelGymTritonLoop
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.tools.schemas import OpenAIFunctionToolSchema


_CODE = "class ModelNew:\n    pass\n"
_CORRECT = {
    "status": "completed",
    "compiled": True,
    "correctness": True,
    "reference_runtime": 2.4,
    "kernel_runtime": 2.0,
    "speedup": 1.2,
}
_COMPILE_ERROR = {
    "status": "failed",
    "compiled": False,
    "correctness": False,
    "error_code": "COMPILATION_ERROR",
}


@pytest.fixture
def run_trajectory(monkeypatch):
    async_client = httpx.AsyncClient

    def run(submissions, evaluations):
        results = iter(evaluations)
        requests = []

        def evaluate(request):
            assert request.url.path == "/evaluate"
            requests.append(request)
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return httpx.Response(200, json=result)

        transport = httpx.MockTransport(evaluate)
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
        tool = EvaluateKernelTool(
            {"server_url": "https://kernelgym.test"},
            OpenAIFunctionToolSchema(type="function", function={"name": "evaluate_kernel", "description": "Evaluate"}),
        )

        async def scripted_rollout(self, sampling_params, **kwargs):
            agent_data = SimpleNamespace(tools_kwargs=kwargs["tools_kwargs"], extra_fields={})
            for code in submissions:
                await tool.execute("test", {"code": code}, agent_data=agent_data)
            return SimpleNamespace(extra_fields=agent_data.extra_fields, reward_score=None)

        monkeypatch.setattr(ToolAgentLoop, "run", scripted_rollout)
        loop = object.__new__(KernelGymTritonLoop)
        loop.response_length = 8192
        output = asyncio.run(
            loop.run(
                {},
                raw_prompt=[{"role": "user", "content": "Optimize the kernel."}],
                reward_model={"ground_truth": "PyTorch reference"},
            )
        )
        return output, len(requests)

    return run


@pytest.mark.parametrize(
    ("submissions", "evaluations", "expected_scores", "reward"),
    [
        (["", _CODE], [_CORRECT], [2.2], 0.0),
        ([_CODE, _CODE], [_CORRECT, _CORRECT], [2.2, 2.2], 2.2),
        ([_CODE, _CODE], [_COMPILE_ERROR, _CORRECT], [0.0, 2.2], 2.2),
        ([_CODE, _CODE], [_CORRECT, _COMPILE_ERROR], [2.2, 0.0], 0.0),
        ([_CODE, _CODE, ""], [_CORRECT, _CORRECT], [2.2, 2.2], 0.0),
    ],
    ids=["empty-first", "two-actual", "compile-error-first", "compile-error-final", "empty-final"],
)
def test_reward_requires_two_kernelgym_outcomes(run_trajectory, submissions, evaluations, expected_scores, reward):
    output, calls = run_trajectory(submissions, evaluations)
    assert calls == len(evaluations)
    assert output.extra_fields["kernel_scores"] == pytest.approx(expected_scores)
    assert output.reward_score == pytest.approx(reward)


@pytest.mark.parametrize(
    ("failed_result", "diagnostic"),
    [
        (
            {**_CORRECT, "status": "failed", "speedup": 0, "error_message": "Reference timing failed"},
            "Reference timing failed",
        ),
        ({**_CORRECT, "kernel_runtime": 0}, "did not return valid timing"),
        ({**_CORRECT, "speedup": 0}, "did not return valid timing"),
        (httpx.ConnectError("Worker unreachable"), "Worker unreachable"),
    ],
    ids=["reference-failed", "kernel-time-zero", "speedup-zero", "transport-error"],
)
def test_evaluator_failure_stops_the_trajectory(run_trajectory, failed_result, diagnostic):
    with pytest.raises(RuntimeError, match=diagnostic):
        run_trajectory([_CODE, _CODE], [_CORRECT, failed_result])
