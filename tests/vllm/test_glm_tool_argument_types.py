"""Check that GLM tool call arguments get the JSON types their schemas admit."""

import json
from unittest.mock import MagicMock

import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest, ChatCompletionToolsParam
from vllm.tool_parsers import ToolParserManager

# The tool parser the GLM config names.
PARSER = "glm47"
# How much of the output the parser is fed at a time when it is streamed: less than any of its tags.
STREAMED_CHARACTERS = 5

DEFINITIONS = {
    "OrderId": {"type": "integer"},
    "Amount": {"type": "number"},
    "NoScheduledDate": {"type": "null"},
    "Label": {"type": "string"},
    "Window": {"type": "object", "properties": {"start": {}, "open": {"const": False}}},
}

# A parameter's schema and a value it admits. GLM writes every value as raw text, with no mark for a string.
ADMITTED = {
    "const integer": ({"const": -25}, -25),
    "const boolean": ({"const": True}, True),
    "const string": ({"const": "0042"}, "0042"),
    "no type, integer": ({}, 37),
    "no type, boolean": ({}, False),
    "no type, null": ({}, None),
    "no type, object": ({}, {"offset": -25, "open": False}),
    "no type, text": ({}, "Tokyo"),
    "properties without a type": ({"properties": {"count": {"type": "integer"}}}, {"count": 3}),
    "reference to an integer": ({"$ref": "#/$defs/OrderId"}, 2074401997807193),
    "reference to a number": ({"$ref": "#/$defs/Amount"}, 149.99),
    "reference to null": ({"$ref": "#/$defs/NoScheduledDate"}, None),
    "reference to a string": ({"$ref": "#/$defs/Label"}, "0042"),
    "reference to an object": ({"$ref": "#/$defs/Window"}, {"start": 5, "open": False}),
    "nullable reference": ({"anyOf": [{"$ref": "#/$defs/Amount"}, {"type": "null"}]}, -12.5),
    "nullable const, null": ({"anyOf": [{"const": -1}, {"type": "null"}]}, None),
    "not a string": ({"not": {"type": "string"}}, -2500),
    "string": ({"type": "string"}, "0042"),
    "nullable string": ({"type": ["string", "null"]}, "0042"),
    "string of an enum": ({"enum": ["7", "8"]}, "7"),
}

# A parameter's schema, the text the model writes for it, and the value the caller gets.
READ_AS = {
    "integer": ({"type": "integer"}, "42", 42),
    "boolean": ({"type": "boolean"}, "true", True),
    "null for a nullable string": ({"type": ["string", "null"]}, "null", None),
    "number for a string": ({"type": "string"}, "12345", "12345"),
    "number for a string by reference": ({"$ref": "#/$defs/Label"}, "12345", "12345"),
    "word for an integer by reference": ({"$ref": "#/$defs/OrderId"}, "many", "many"),
    "more than a number can hold": ({}, "1e999", "1e999"),
}

# Raw texts of no type whose beginning reads as something else.
READ_ONLY_WHEN_COMPLETE = ["true", "null", "12.5", '{"offset": -25}', "Tokyo"]


def tool(name: str, properties: dict) -> ChatCompletionToolsParam:
    parameters = {"type": "object", "properties": properties, "$defs": DEFINITIONS}
    return ChatCompletionToolsParam(type="function", function={"name": name, "parameters": parameters})


def written(value) -> str:
    """A value as GLM writes it: a string as it is, anything else as JSON."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def call(name: str, arguments: dict[str, str]) -> str:
    body = "".join(f"<arg_key>{key}</arg_key><arg_value>{text}</arg_value>" for key, text in arguments.items())
    return f"<tool_call>{name}{body}</tool_call>"


def new_parser(tools: list[ChatCompletionToolsParam]):
    tokenizer = MagicMock()
    # No token of its own for any tag, so the parser finds the tags in the text.
    tokenizer.get_vocab.return_value = {}
    # No template to read, so the parser takes thinking as its request sets it.
    tokenizer.chat_template = None
    return ToolParserManager.get_tool_parser(PARSER)(tokenizer, tools=tools)


def request_with(tools: list[ChatCompletionToolsParam]) -> ChatCompletionRequest:
    return ChatCompletionRequest(model="gpt-oss-120b", messages=[], tools=tools)


def whole(tools: list[ChatCompletionToolsParam], output: str) -> list[tuple[str, str]]:
    """Each call's name and arguments, as a response that is not streamed carries them."""
    result = new_parser(tools).extract_tool_calls(output, request_with(tools))
    return [(found.function.name, found.function.arguments) for found in result.tool_calls]


def streamed(
    tools: list[ChatCompletionToolsParam], output: str, characters: int = STREAMED_CHARACTERS
) -> list[tuple[str, str]]:
    """Each call's name and arguments, put together from the pieces a streamed response carries."""
    parser, request = new_parser(tools), request_with(tools)
    deltas, sent = [], ""
    for start in range(0, len(output), characters):
        piece = output[start : start + characters]
        deltas.append(parser.extract_tool_calls_streaming(sent, sent + piece, piece, [], [], [1], request))
        sent += piece
    deltas.append(parser.finish_streaming())
    names: dict[int, str] = {}
    arguments: dict[int, str] = {}
    for delta in deltas:
        for found in (delta.tool_calls if delta else None) or []:
            if found.function.name:
                names[found.index] = found.function.name
            arguments[found.index] = arguments.get(found.index, "") + (found.function.arguments or "")
    return [(names[index], arguments[index]) for index in sorted(names)]


def typed(value) -> str:
    """JSON text of a value, in which 1, 1.0, true and "1" all differ."""
    return json.dumps(value, sort_keys=True)


def returned(read, schema: dict, text: str) -> str:
    """What the caller gets for one parameter with that schema, when the model writes that text for it."""
    tools = [tool("adjust", {"value": schema})]
    [(name, arguments)] = read(tools, call("adjust", {"value": text}))
    assert name == "adjust"
    return typed(json.loads(arguments)["value"])


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, value", ADMITTED.values(), ids=ADMITTED.keys())
def test_a_value_its_schema_admits_is_returned_with_its_type(read, schema, value):
    assert returned(read, schema, written(value)) == typed(value)


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, text, expected", READ_AS.values(), ids=READ_AS.keys())
def test_text_is_read_as_a_type_its_schema_admits(read, schema, text, expected):
    assert returned(read, schema, text) == typed(expected)


@pytest.mark.parametrize("read", [whole, streamed])
def test_a_key_the_properties_do_not_list_is_read_as_json_when_it_is_json(read):
    branches = [
        {"type": "object", "properties": {"ticket_id": {"type": "integer"}}},
        {"type": "object", "properties": {"reference": {"type": "string"}}},
    ]
    function = {"name": "get_ticket", "parameters": {"anyOf": branches}}
    tools = [ChatCompletionToolsParam(type="function", function=function)]
    [(_, arguments)] = read(tools, call("get_ticket", {"ticket_id": "48213", "note": "urgent"}))
    assert typed(json.loads(arguments)) == typed({"ticket_id": 48213, "note": "urgent"})


@pytest.mark.parametrize("text", READ_ONLY_WHEN_COMPLETE)
def test_a_value_streamed_one_character_at_a_time_is_read_as_the_whole_is(text):
    tools = [tool("adjust", {"value": {}, "after": {"type": "string"}})]
    output = call("adjust", {"value": text, "after": "x"})
    [(_, arguments)] = streamed(tools, output, characters=1)
    [(_, expected)] = whole(tools, output)
    assert typed(json.loads(arguments)) == typed(json.loads(expected))


@pytest.mark.parametrize("read", [whole, streamed])
def test_every_call_of_a_response_keeps_its_types(read):
    tools = [
        tool("calibrate_sensor", {"sensor_offset_tenths_c": {"const": -25}, "sensor": {"type": "string"}}),
        tool("clear_schedule", {"scheduled": {"$ref": "#/$defs/NoScheduledDate"}, "renew": {}}),
    ]
    calls = [
        ("calibrate_sensor", {"sensor_offset_tenths_c": -25, "sensor": "0042"}),
        ("clear_schedule", {"scheduled": None, "renew": False}),
    ]
    output = "".join(call(name, {key: written(value) for key, value in arguments.items()}) for name, arguments in calls)
    got = read(tools, output)
    assert [(name, typed(json.loads(arguments))) for name, arguments in got] == [
        (name, typed(arguments)) for name, arguments in calls
    ]
