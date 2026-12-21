"""Check that a constrained GLM tool call starts and ends with the tokens its parser reads."""

import pytest
import xgrammar as xgr
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionNamedToolChoiceParam, ChatCompletionToolsParam
from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel

# The structural tag the GLM tool parser names.
MODEL = "glm_4_7"
EOS = "<eos>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
# Markers that are single tokens in a GLM vocabulary.
MARKERS = [CALL_START, CALL_END, "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<think>", "</think>"]
# Ordinary tokens: enough to spell every marker, the tool names and an answer in plain text.
PLAIN = ["<", ">", "/", "_", "tool", "call", "arg", "key", "value", "calculate", "get_weather", "expression", "city", "2", "+", " ", "Hi"]
VOCABULARY = [EOS, *MARKERS, *PLAIN]
# The call start and end markers written with ordinary tokens.
SPELLED_CALL_START = ["<", "tool", "_", "call", ">"]
SPELLED_CALL_END = ["<", "/", "tool", "_", "call", ">"]
# One whole call of the calculator, as the model writes it.
CALL = [CALL_START, "calculate", "<arg_key>", "expression", "</arg_key>", "<arg_value>", "2", "+", "2", "</arg_value>", CALL_END]


def tool(name: str, argument: str, *, strict: bool) -> ChatCompletionToolsParam:
    parameters = {"type": "object", "properties": {argument: {"type": "string"}}, "required": [argument], "additionalProperties": False}
    return ChatCompletionToolsParam(type="function", function={"name": name, "parameters": parameters, "strict": strict})


def named(name: str) -> ChatCompletionNamedToolChoiceParam:
    return ChatCompletionNamedToolChoiceParam(type="function", function={"name": name})


@pytest.fixture(scope="module")
def compiler() -> xgr.GrammarCompiler:
    return xgr.GrammarCompiler(xgr.TokenizerInfo(VOCABULARY, vocab_type=xgr.VocabType.RAW, stop_token_ids=[VOCABULARY.index(EOS)]))


def grammar(compiler: xgr.GrammarCompiler, tools, tool_choice) -> xgr.CompiledGrammar:
    tag = get_model_structural_tag(model=MODEL, tools=tools, tool_choice=tool_choice, reasoning=False, strict_level=ToolStrictLevel.AUTO)
    assert tag is not None
    return compiler.compile_structural_tag(tag)


def accepts(compiler: xgr.GrammarCompiler, tools, tool_choice, written: list[str]) -> bool:
    """Whether the grammar of a request accepts the tokens `written`, one after the other."""
    matcher = xgr.GrammarMatcher(grammar(compiler, tools, tool_choice))
    return all(matcher.accept_token(VOCABULARY.index(token)) for token in written)


def allowed_after(compiler: xgr.GrammarCompiler, tools, tool_choice, written: list[str]) -> set[str]:
    """Tokens the grammar of a request accepts after the tokens `written`."""
    compiled = grammar(compiler, tools, tool_choice)
    accepted = set()
    for candidate in VOCABULARY:
        matcher = xgr.GrammarMatcher(compiled)
        for token in written:
            assert matcher.accept_token(VOCABULARY.index(token)), f"{token!r} was refused after {written[: written.index(token)]}"
        if matcher.accept_token(VOCABULARY.index(candidate)):
            accepted.add(candidate)
    return accepted


FORCED = {
    "required, strict tool": ([tool("calculate", "expression", strict=True)], "required"),
    "required, plain tool": ([tool("calculate", "expression", strict=False)], "required"),
    "required, two tools": ([tool("calculate", "expression", strict=True), tool("get_weather", "city", strict=False)], "required"),
    "named tool": ([tool("get_weather", "city", strict=True), tool("calculate", "expression", strict=True)], named("calculate")),
}


@pytest.mark.parametrize("case", FORCED)
def test_forced_call_starts_with_the_call_token(compiler, case):
    tools, tool_choice = FORCED[case]
    assert allowed_after(compiler, tools, tool_choice, []) == {CALL_START}


@pytest.mark.parametrize("case", FORCED)
def test_forced_call_written_with_the_tokens_is_accepted(compiler, case):
    tools, tool_choice = FORCED[case]
    assert EOS in allowed_after(compiler, tools, tool_choice, CALL)


@pytest.mark.parametrize("case", FORCED)
def test_forced_call_ends_with_the_call_token(compiler, case):
    tools, tool_choice = FORCED[case]
    assert CALL_END in allowed_after(compiler, tools, tool_choice, CALL[:-1])
    assert not accepts(compiler, tools, tool_choice, [*CALL[:-1], *SPELLED_CALL_END])


def test_named_call_is_the_only_one(compiler):
    tools, tool_choice = FORCED["named tool"]
    assert allowed_after(compiler, tools, tool_choice, [CALL_START]) == {"calculate"}
    assert allowed_after(compiler, tools, tool_choice, CALL) == {EOS}


def test_spelled_marker_stays_text_when_the_model_may_choose(compiler):
    tools = [tool("calculate", "expression", strict=True)]
    assert "Hi" in allowed_after(compiler, tools, "auto", [])
    assert "Hi" in allowed_after(compiler, tools, "auto", SPELLED_CALL_START)
    assert allowed_after(compiler, tools, "auto", [CALL_START]) == {"calculate"}
