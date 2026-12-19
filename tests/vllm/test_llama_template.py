"""Check how the Llama chat template writes an assistant turn's tool calls into the prompt."""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest, ChatCompletionToolsParam
from vllm.tool_parsers import ToolParserManager

TEMPLATE_PATH = Path(
    os.environ.get("LLAMA_CHAT_TEMPLATE", "/vllm-workspace/examples/tool_chat_template_llama3.2_json.jinja")
)
# The tool parser the Llama config names.
PARSER = "llama3_json"
ASSISTANT_TURN = "<|start_header_id|>assistant<|end_header_id|>\n\n"
END_OF_TURN = "<|eot_id|>"
TOOL_TURN = "<|start_header_id|>ipython<|end_header_id|>\n\n"
CALLS = [
    ("set_offset", {"sensor": "0042", "offset_tenths_c": -25}),
    ("log_change", {"quantity": 37, "note": "first; second", "urgent": False}),
]


@pytest.fixture(scope="module")
def template():
    environment = ImmutableSandboxedEnvironment()
    # The filter the tokenizer library gives a chat template.
    environment.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)

    def raise_exception(message):
        raise ValueError(message)

    environment.globals["raise_exception"] = raise_exception
    return environment.from_string(TEMPLATE_PATH.read_text())


def tools() -> list[dict]:
    return [
        {"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object"}}}
        for name, _ in CALLS
    ]


def conversation(calls: list[tuple[str, dict]]) -> list[dict]:
    """A request, the assistant's calls in one turn, and a result for each."""
    turn = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": f"call_{position}", "type": "function", "function": {"name": name, "arguments": arguments}}
            for position, (name, arguments) in enumerate(calls)
        ],
    }
    results = [{"role": "tool", "tool_call_id": f"call_{position}", "content": "done"} for position in range(len(calls))]
    return [{"role": "user", "content": "Record both changes."}, turn, *results]


def rendered(template, calls: list[tuple[str, dict]]) -> str:
    return template.render(
        messages=conversation(calls), tools=tools(), bos_token="<|begin_of_text|>", add_generation_prompt=True
    )


def assistant_turn(prompt: str) -> str:
    start = prompt.index(ASSISTANT_TURN) + len(ASSISTANT_TURN)
    return prompt[start : prompt.index(END_OF_TURN, start)]


def test_one_tool_call_is_written_as_one_object(template):
    [(name, arguments)] = CALLS[:1]
    turn = assistant_turn(rendered(template, CALLS[:1]))
    assert json.loads(turn) == {"name": name, "parameters": arguments}


def test_several_tool_calls_of_one_turn_are_written_as_the_parser_reads_them(template):
    prompt = rendered(template, CALLS)
    tokenizer = MagicMock()
    # No token of its own for any tag, so the parser reads the text.
    tokenizer.get_vocab.return_value = {}
    declared = [ChatCompletionToolsParam(**tool) for tool in tools()]
    request = ChatCompletionRequest(model="gpt-oss-120b", messages=[], tools=declared)
    parser = ToolParserManager.get_tool_parser(PARSER)(tokenizer, tools=declared)
    result = parser.extract_tool_calls(assistant_turn(prompt), request)
    assert [(call.function.name, json.loads(call.function.arguments)) for call in result.tool_calls] == CALLS
    assert prompt.count(TOOL_TURN) == len(CALLS)
