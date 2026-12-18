"""Check that the arguments of a tool call keep the JSON types the model wrote them with."""

import json
from unittest.mock import MagicMock

import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest, ChatCompletionToolsParam
from vllm.parser.engine import parser_engine
from vllm.tokenizers import deepseek_v41_encoding as encoding
from vllm.tool_parsers import ToolParserManager

# The tool parser the DeepSeek V4.1 Flash configs name.
PARSER = "deepseek_v41"
# How much of the output the parser is fed at a time when it is streamed: less than any DSML tag.
STREAMED_CHARACTERS = 5
# Two lengths of one array, to compare how often the schema of its items is read.
FEW_VALUES = 5
MANY_VALUES = 50

DEFINITIONS = {
    "OrderId": {"type": "integer"},
    "Amount": {"type": "number"},
    "AutoRenew": {"type": "boolean"},
    "NoScheduledDate": {"type": "null"},
    "Label": {"type": "string"},
    "Window": {
        "type": "object",
        "properties": {"start": {}, "open": {"const": False}, "order": {"$ref": "#/$defs/OrderId"}},
    },
}

# A parameter's schema and a value of a type that schema admits.
ADMITTED = {
    "const integer": ({"const": -25}, -25),
    "const number": ({"const": 0.2}, 0.2),
    "const boolean": ({"const": True}, True),
    "const null": ({"const": None}, None),
    "no type, integer": ({"description": "Signed unit change to log."}, 37),
    "no type, number": ({}, -0.75),
    "no type, boolean": ({}, False),
    "no type, null": ({}, None),
    "reference to an integer": ({"$ref": "#/$defs/OrderId"}, 2074401997807193),
    "reference to a number": ({"$ref": "#/$defs/Amount"}, 149.99),
    "reference to a boolean": ({"$ref": "#/$defs/AutoRenew"}, False),
    "reference to null": ({"$ref": "#/$defs/NoScheduledDate"}, None),
    "reference with a default": ({"$ref": "#/$defs/OrderId", "default": 0}, -120),
    "reference into definitions": ({"$ref": "#/definitions/OrderId"}, 7),
    "reference to nothing": ({"$ref": "#/$defs/Missing"}, 7),
    "reference to an object": ({"$ref": "#/$defs/Window"}, {"start": 5, "open": False, "order": 7}),
    "nullable const, the const": ({"anyOf": [{"const": -1}, {"type": "null"}]}, -1),
    "nullable const, null": ({"anyOf": [{"const": -1}, {"type": "null"}]}, None),
    "nullable reference": ({"anyOf": [{"$ref": "#/$defs/Amount"}, {"type": "null"}]}, -12.5),
    "const one or a boolean": ({"anyOf": [{"const": 1}, {"type": "boolean"}]}, 1),
    "all of one const": ({"allOf": [{"const": True}]}, True),
    "all of nothing": ({"allOf": [{}]}, 124.35),
    "not a string": ({"not": {"type": "string"}}, -2500),
    "if, then, else": ({"if": {"type": "integer"}, "then": {"minimum": -100000000}, "else": {"type": "string"}}, -2500),
    "nested properties": (
        {
            "type": "object",
            "properties": {
                "offset": {"const": -25},
                "count": {},
                "order": {"$ref": "#/$defs/OrderId"},
                "scheduled": {"$ref": "#/$defs/NoScheduledDate"},
            },
        },
        {"offset": -25, "count": 37, "order": 7, "scheduled": None},
    ),
    "items by reference": ({"type": "array", "items": {"$ref": "#/$defs/OrderId"}}, [1, 2]),
    "items of no type": ({"type": "array", "items": {}}, [1, False, None, 0.5]),
    "items of a nullable reference": (
        {"type": "array", "items": {"anyOf": [{"$ref": "#/$defs/OrderId"}, {"type": "null"}]}},
        [1, None, 2],
    ),
}

# A parameter's schema and a string it admits, which reads as a value of another type.
ADMITTED_STRINGS = {
    "no type": ({}, "37"),
    "const": ({"const": "0042"}, "0042"),
    "reference": ({"$ref": "#/$defs/Label"}, "0042"),
    "nullable reference": ({"anyOf": [{"$ref": "#/$defs/Label"}, {"type": "null"}]}, "0042"),
    "string or a const": ({"anyOf": [{"type": "string"}, {"const": 7}]}, "7"),
    "string or a reference": ({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/OrderId"}]}, "7"),
    "string or a boolean": ({"type": ["string", "boolean"]}, "yes"),
}

# A parameter's schema, a value of a type it excludes, and the value the caller gets.
CORRECTED = {
    "number for a string": ({"type": "string"}, 12345, "12345"),
    "number for a string by reference": ({"$ref": "#/$defs/Label"}, 12345, "12345"),
    "string for an integer": ({"type": "integer"}, "42", 42),
    "string for a boolean": ({"type": "boolean"}, "true", True),
    "string for null": ({"type": ["string", "null"]}, "null", None),
}


def tool(name: str, properties: dict) -> ChatCompletionToolsParam:
    parameters = {"type": "object", "properties": properties, "$defs": DEFINITIONS, "definitions": DEFINITIONS}
    return ChatCompletionToolsParam(type="function", function={"name": name, "parameters": parameters})


def model_output(calls: list[tuple[str, dict]]) -> str:
    """The calls as DeepSeek V4.1 writes them, by the encoder that puts earlier calls in its prompt."""
    return encoding.tool_calls_template.format(
        dsml_token=encoding.dsml_token,
        tc_block_name=encoding.tool_calls_block_name,
        tool_calls="\n".join(
            encoding.tool_call_template.format(
                dsml_token=encoding.dsml_token,
                tool_call_tag_name=encoding.tool_call_tag_name,
                name=name,
                arguments=encoding.encode_arguments_to_dsml({"arguments": arguments}),
            )
            for name, arguments in calls
        ),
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
    return [(call.function.name, call.function.arguments) for call in result.tool_calls]


def streamed(tools: list[ChatCompletionToolsParam], output: str) -> list[tuple[str, str]]:
    """Each call's name and arguments, put together from the pieces a streamed response carries."""
    parser, request = new_parser(tools), request_with(tools)
    deltas, sent = [], ""
    for start in range(0, len(output), STREAMED_CHARACTERS):
        piece = output[start : start + STREAMED_CHARACTERS]
        deltas.append(parser.extract_tool_calls_streaming(sent, sent + piece, piece, [], [], [1], request))
        sent += piece
    deltas.append(parser.finish_streaming())
    names: dict[int, str] = {}
    arguments: dict[int, str] = {}
    for delta in deltas:
        for call in (delta.tool_calls if delta else None) or []:
            if call.function.name:
                names[call.index] = call.function.name
            arguments[call.index] = arguments.get(call.index, "") + (call.function.arguments or "")
    return [(names[index], arguments[index]) for index in sorted(names)]


def typed(value) -> str:
    """JSON text of a value, in which 1, 1.0, true and "1" all differ."""
    return json.dumps(value, sort_keys=True)


def returned(read, schema: dict, value) -> str:
    """What the caller gets for one parameter with that schema, when the model writes that value for it."""
    tools = [tool("adjust", {"value": schema})]
    [(name, arguments)] = read(tools, model_output([("adjust", {"value": value})]))
    assert name == "adjust"
    return typed(json.loads(arguments)["value"])


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, value", ADMITTED.values(), ids=ADMITTED.keys())
def test_a_value_of_a_type_its_schema_admits_is_returned_as_written(read, schema, value):
    assert returned(read, schema, value) == typed(value)


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, value", ADMITTED_STRINGS.values(), ids=ADMITTED_STRINGS.keys())
def test_a_string_its_schema_admits_stays_a_string(read, schema, value):
    assert returned(read, schema, value) == typed(value)


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("schema, value, corrected", CORRECTED.values(), ids=CORRECTED.keys())
def test_a_value_of_a_type_its_schema_excludes_is_still_corrected(read, schema, value, corrected):
    assert returned(read, schema, value) == typed(corrected)


@pytest.mark.parametrize("read", [whole, streamed])
def test_every_call_of_a_parallel_block_keeps_its_types(read):
    tools = [
        tool("calibrate_sensor", {"sensor_offset_tenths_c": {"const": -25}, "sensor": {"type": "string"}}),
        tool("log_stock_change", {"quantity_delta": {}, "order": {"$ref": "#/$defs/OrderId"}}),
        tool("clear_schedule", {"scheduled": {"$ref": "#/$defs/NoScheduledDate"}, "renew": {"anyOf": [{"const": False}, {"type": "null"}]}}),
    ]
    calls = [
        ("calibrate_sensor", {"sensor_offset_tenths_c": -25, "sensor": "0042"}),
        ("log_stock_change", {"quantity_delta": 37, "order": 2074401997807193}),
        ("clear_schedule", {"scheduled": None, "renew": False}),
        ("log_stock_change", {"quantity_delta": -0.75, "order": 7}),
    ]
    got = read(tools, model_output(calls))
    assert [(name, typed(json.loads(arguments))) for name, arguments in got] == [
        (name, typed(arguments)) for name, arguments in calls
    ]


def test_a_schema_is_read_no_more_often_for_many_values_than_for_few(monkeypatch):
    items = {"anyOf": [{"$ref": "#/$defs/OrderId"}, {"type": "null"}]}
    tools = [tool("adjust", {"value": {"type": "array", "items": items}})]
    find_types = parser_engine._schema_types
    read = []

    def counted(schema, root, refs):
        read.append(schema)
        return find_types(schema, root, refs)

    monkeypatch.setattr(parser_engine, "_schema_types", counted)
    times = {}
    for values in (FEW_VALUES, MANY_VALUES):
        read.clear()
        written = [*range(values), None]
        [(_, arguments)] = whole(tools, model_output([("adjust", {"value": written})]))
        assert json.loads(arguments) == {"value": written}
        times[values] = read.count(items)
    assert times[MANY_VALUES] == times[FEW_VALUES] > 0


@pytest.mark.parametrize("read", [whole, streamed])
@pytest.mark.parametrize("value, text", [(float("nan"), "NaN"), (float("inf"), "Infinity")])
def test_a_number_json_cannot_write_is_returned_as_its_text(read, value, text):
    tools = [tool("adjust", {"value": {}})]
    [(_, arguments)] = read(tools, model_output([("adjust", {"value": value})]))

    def refuse(constant: str):
        raise ValueError(f"{constant} is not JSON")

    assert json.loads(arguments, parse_constant=refuse) == {"value": text}
