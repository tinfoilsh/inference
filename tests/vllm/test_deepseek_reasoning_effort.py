"""Check the thinking budgets DeepSeek V4.1 Flash's effort levels stand for."""

from vllm.tokenizers import deepseek_v41_encoding as encoding

SERVED_LEVELS = {"low": 25, "high": 50, "xhigh": 75, "max": 100}


def test_the_levels_are_the_ones_the_model_is_served_with():
    assert encoding.REASONING_EFFORT_MAPPINGS == SERVED_LEVELS


def test_a_request_that_names_no_level_gets_the_default_one():
    assert SERVED_LEVELS[encoding.DEFAULT_REASONING_EFFORT] == 50
