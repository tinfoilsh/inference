"""Check that Gemma 4 tool call arguments keep the JSON types the model wrote them with."""

import json
from unittest.mock import MagicMock

import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest, ChatCompletionToolsParam
from vllm.tool_parsers import ToolParserManager

# The tool parser the Gemma 4 config names.
PARSER = "gemma4"
# How much of the output the parser is fed at a time when it is streamed: less than any of its tags.
STREAMED_CHARACTERS = 5
# Gemma 4 writes a string between two of these and every other value bare.
STRING = '<|"|>'

DEFINITIONS = {
    "OrderId": {"type": "integer"},
    "NoScheduledDate": {"type": "null"},
    "Customer": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "age": {"type": "integer"}, "vip": {"type": "boolean"}},
    },
    "Line": {"type": "object", "properties": {"sku": {"type": "string"}, "quantity": {"type": "integer"}}},
    "Itself": {"$ref": "#/$defs/Itself"},
}

# A parameter's schema and a value it admits, which the model writes bare.
BARE = {
    "const integer": ({"const": -25}, -25),
    "const boolean": ({"const": True}, True),
    "no type, integer": ({}, 37),
    "no type, number": ({}, -0.75),
    "no type, boolean": ({}, False),
    "no type, null": ({}, None),
    "reference to an integer": ({"$ref": "#/$defs/OrderId"}, 2074401997807193),
    "reference to null": ({"$ref": "#/$defs/NoScheduledDate"}, None),
    "nullable const": ({"anyOf": [{"const": -1}, {"type": "null"}]}, None),
    "not a string": ({"not": {"type": "string"}}, -2500),
    "if, then, else": ({"if": {"type": "integer"}, "then": {"minimum": -100000000}, "else": {"type": "string"}}, -2500),
    "items by position": (
        {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}, {"type": "boolean"}]},
        ["cpu", 250, False],
    ),
    "items of no type": ({"type": "array", "items": {}}, [1, False, None, 0.5]),
    "properties by pattern": (
        {"type": "object", "patternProperties": {"^x_": {"type": "integer"}}},
        {"x_refunds": 340, "x_signups": -12},
    ),
    "nested properties": (
        {
            "type": "object",
            "properties": {"offset": {"const": -25}, "count": {}, "scheduled": {"$ref": "#/$defs/NoScheduledDate"}},
        },
        {"offset": -25, "count": 37, "scheduled": None},
    ),
}

# A parameter's schema and a string it admits, which reads as a value of another type.
STRINGS = {
    "no type": ({}, "37"),
    "no type, the word null": ({}, "null"),
    "const": ({"const": "0042"}, "0042"),
    "item of no type": ({"type": "array", "items": {}}, ["true", "7"]),
}

# A parameter's schema, the bare text the model writes for it, and the value the caller gets.
BARE_TEXT = {
    "number for a string": ({"type": "string"}, "12345", "12345"),
    "null for a string": ({"type": "string"}, "null", "null"),
    "word for a string": ({"type": "string"}, "celsius", "celsius"),
    "word of no type": ({}, "celsius", "celsius"),
    "number with a leading zero": ({}, "007", "007"),
    "not a number": ({}, "NaN", "NaN"),
    "more than a number can hold": ({}, "1e999", "1e999"),
}

# A schema that names a model by reference, the bare text the model writes, and the value the caller gets.
# The model cannot see a field's type behind a reference and leaves the delimiter off a string that reads as a number.
BEHIND_A_REFERENCE = {
    "string field of a model": (
        {"$ref": "#/$defs/Customer"},
        "{id:7,age:52,vip:true}",
        {"id": "7", "age": 52, "vip": True},
    ),
    "string field of an optional model": (
        {"anyOf": [{"$ref": "#/$defs/Customer"}, {"type": "null"}]},
        "{id:7,age:52,vip:true}",
        {"id": "7", "age": 52, "vip": True},
    ),
    "string field of a model with a description": (
        {"allOf": [{"$ref": "#/$defs/Customer"}], "description": "Who placed the order."},
        "{id:7,age:52,vip:true}",
        {"id": "7", "age": 52, "vip": True},
    ),
    "optional model left out": ({"anyOf": [{"$ref": "#/$defs/Customer"}, {"type": "null"}]}, "null", None),
    "string field of the models of a list": (
        {"type": "array", "items": {"$ref": "#/$defs/Line"}},
        "[{sku:77,quantity:1},{sku:<|\"|>0042<|\"|>,quantity:2}]",
        [{"sku": "77", "quantity": 1}, {"sku": "0042", "quantity": 2}],
    ),
    "reference that leads back to itself": ({"$ref": "#/$defs/Itself"}, "{id:7}", {"id": 7}),
}

# Bare values whose beginning reads as something else: a number before its exponent, a word before its end.
READ_ONLY_WHEN_COMPLETE = ["1e2", "-12.5e-3", "true", "null"]


def tool(name: str, properties: dict) -> ChatCompletionToolsParam:
    parameters = {"type": "object", "properties": properties, "$defs": DEFINITIONS}
    return ChatCompletionToolsParam(type="function", function={"name": name, "parameters": parameters})


def written(value) -> str:
    """A value as Gemma 4 writes it."""
    if isinstance(value, str):
        return f"{STRING}{value}{STRING}"
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{written(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(written(item) for item in value) + "]"
    return json.dumps(value)


def call(name: str, arguments: str) -> str:
    return f"<|tool_call>call:{name}{{{arguments}}}<tool_call|>"


def model_output(calls: list[tuple[str, dict]]) -> str:
    return "".join(
        call(name, ",".join(f"{key}:{written(value)}" for key, value in arguments.items())) for name, arguments in calls
    )


def new_parser(tools: list[ChatCompletionToolsParam]):
    tokenizer = MagicMock()
    # No token of its own for any tag, so the parser finds the tags in the text.
    tokenizer.get_vocab.return_value = {}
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
    [(name, arguments)] = read(tools, call("adjust", f"value:{text}"))
    assert name == "adjust"
    return typed(json.loads(arguments)["value"])


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, value", BARE.values(), ids=BARE.keys())
def test_a_bare_value_its_schema_admits_is_returned_as_written(read, schema, value):
    assert returned(read, schema, written(value)) == typed(value)


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, value", STRINGS.values(), ids=STRINGS.keys())
def test_a_string_its_schema_admits_stays_a_string(read, schema, value):
    assert returned(read, schema, written(value)) == typed(value)


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, text, expected", BARE_TEXT.values(), ids=BARE_TEXT.keys())
def test_bare_text_that_is_no_json_value_or_is_excluded_by_its_schema_is_a_string(read, schema, text, expected):
    assert returned(read, schema, text) == typed(expected)


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, text, expected", BEHIND_A_REFERENCE.values(), ids=BEHIND_A_REFERENCE.keys())
def test_a_nested_value_behind_a_reference_is_read_by_its_field(read, schema, text, expected):
    assert returned(read, schema, text) == typed(expected)


@pytest.mark.parametrize("text", READ_ONLY_WHEN_COMPLETE)
def test_a_bare_value_streamed_one_character_at_a_time_is_read_as_the_whole_is(text):
    tools = [tool("adjust", {"value": {}, "after": {"type": "string"}})]
    output = call("adjust", f'value:{text},after:{STRING}x{STRING}')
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
    got = read(tools, model_output(calls))
    assert [(name, typed(json.loads(arguments))) for name, arguments in got] == [
        (name, typed(arguments)) for name, arguments in calls
    ]
