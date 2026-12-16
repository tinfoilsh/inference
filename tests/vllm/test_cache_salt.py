"""Check that vLLM reads a body the sidecar salted as the sidecar meant it."""

import json
from pathlib import Path

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

VECTORS_FILE = "cache_salt_vectors.json"
SALT_FIELD = "cache_salt"
SECRET_FIELD = "user_cache_secret"
REQUEST_MODELS = {
    "/v1/chat/completions": ChatCompletionRequest,
    "/v1/responses": ResponsesRequest,
}

VECTORS = json.loads(Path(__file__).with_name(VECTORS_FILE).read_text())


@pytest.mark.parametrize("vector", VECTORS, ids=lambda vector: vector["name"])
def test_a_salted_body_is_the_original_with_the_derived_salt(vector):
    request_model = REQUEST_MODELS[vector["path"]]
    original = json.loads(vector["input"])
    forwarded = json.loads(vector["output"])
    original.pop(SECRET_FIELD, None)

    assert forwarded == {**original, SALT_FIELD: vector["salt"]}

    salted = request_model.model_validate(forwarded)
    unsalted = request_model.model_validate(original)
    assert salted.cache_salt == vector["salt"]
    assert salted.model_dump(
        exclude_unset=True, exclude={SALT_FIELD}
    ) == unsalted.model_dump(exclude_unset=True, exclude={SALT_FIELD})
