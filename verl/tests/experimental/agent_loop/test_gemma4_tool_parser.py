import json
from unittest.mock import Mock

import pytest

from verl.experimental.agent_loop.tool_parser import Gemma4ToolParser


@pytest.mark.asyncio
async def test_multiline_code_argument_keeps_punctuation_and_indentation():
    code = 'def kernel(a, b):\n    return {"sum": a + b}\n'
    tokenizer = Mock(pad_token=None)
    tokenizer.decode.return_value = f'<|tool_call>call:evaluate_kernel{{code:<|"|>{code}<|"|>}}<tool_call|>'
    parser = Gemma4ToolParser(tokenizer)

    _, calls = await parser.extract_tool_calls([1, 2, 3])

    assert len(calls) == 1
    assert calls[0].name == "evaluate_kernel"
    assert json.loads(calls[0].arguments) == {"code": code}
