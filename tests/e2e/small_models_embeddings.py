#!/usr/bin/env python3
"""Sanity-check Qwen + Nomic through a debug small-models router (no lifecycle changes).

    tests/e2e/small_models_embeddings.py http://localhost:8080

Optional bearer credential: TINFOIL_API_KEY. Use --qwen-only for a standalone
Qwen backend. The URL must reach a sidecar, not vLLM's private engine port.
Qwen pin: Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
The full snapshot's modules.json and 1_Pooling/config.json select LAST pooling
and L2 normalization in the shared image; no Nomic overrides are required.
The initial profile uses 4096 context/batch tokens, 16 sequences, 5% GPU memory
and no prefix caching. Only the default 1024 dimensions are checked, not optional
Matryoshka output. These HTTP checks do not prove MPK verification or confinement.

Qwen retrieval queries carry `Instruct: <task>\\nQuery:<query>` in input itself;
retrieval documents carry no prefix. The API adds no instruction or template.
Upstream: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import urllib.error
import urllib.request

# A backend is one DNS label because the router selects it by subdomain.
QWEN = "qwen3-embedding-0-6b"
NOMIC = "nomic-embed-text"
TASK = "Given a web search query, retrieve relevant passages that answer the query"
QUERIES = ["What is the capital of China?", "Explain gravity"]
DOCUMENTS = [
    "The capital of China is Beijing.",
    "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects "
    "and is responsible for the movement of planets around the sun.",
]


def inputs_for(model):
    if model == QWEN:
        return [f"Instruct: {TASK}\nQuery:{query}" for query in QUERIES] + DOCUMENTS
    return [f"search_query: {query}" for query in QUERIES] + [f"search_document: {doc}" for doc in DOCUMENTS]


def request(base_url, model, inputs, extra=None, timeout=60):
    body = {"model": model, "input": inputs, "encoding_format": "float", **(extra or {})}
    headers = {"Content-Type": "application/json", "X-Tinfoil-Model": model}
    if token := os.environ.get("TINFOIL_API_KEY"):
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/embeddings", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        # Do not print a response body: a server error can echo request data.
        return error.code, None


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def vectors(response, model, count):
    assert response[0] == 200, f"{model}: HTTP {response[0]}"
    payload = response[1]
    assert payload["model"] == model, f"{model}: wrong response model"
    data = payload["data"]
    assert len(data) == count, f"{model}: wrong response count"
    assert [item["index"] for item in data] == list(range(count)), f"{model}: response indices out of order"
    result = [item["embedding"] for item in data]
    dimensions = 1024 if model == QWEN else 768
    for vector in result:
        assert len(vector) == dimensions, f"{model}: expected {dimensions} dimensions"
        assert all(isinstance(value, (float, int)) and math.isfinite(value) for value in vector), f"{model}: non-finite vector"
        assert abs(math.sqrt(dot(vector, vector)) - 1) < 0.02, f"{model}: vector is not L2-normalized"
    return result


def check(base_url, model, timeout):
    inputs = inputs_for(model)
    embedded = vectors(request(base_url, model, inputs, timeout=timeout), model, len(inputs))
    # Unequal input lengths exercise last-token pooling under batching, not
    # a performance benchmark. Compare a query alone with the same batched row.
    alone = vectors(request(base_url, model, inputs[0], timeout=timeout), model, 1)[0]
    assert dot(alone, embedded[0]) > 0.99, f"{model}: batch/single embedding differs"
    assert dot(embedded[0], embedded[2]) > dot(embedded[0], embedded[3]), f"{model}: China retrieval failed"
    assert dot(embedded[1], embedded[3]) > dot(embedded[1], embedded[2]), f"{model}: gravity retrieval failed"
    for extra in ({"normalize": False}, {"prompt_name": "query"}, {"pooling_type": "MEAN"}):
        status, _ = request(base_url, model, "hello", extra, timeout)
        assert status == 400, f"{model}: strict sidecar admitted {next(iter(extra))}: HTTP {status}"
    print(f"{model}: finite normalized vectors, retrieval, batch/single and strict-policy checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_url", help="debug router URL, e.g. http://localhost:8080")
    parser.add_argument("--qwen-only", action="store_true", help="skip Nomic (standalone Qwen sidecar)")
    parser.add_argument("--timeout", type=float, default=60, help="seconds per request (default: 60)")
    args = parser.parse_args()
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("--timeout must be finite and positive")
    models = [QWEN] if args.qwen_only else [QWEN, NOMIC]
    # Both backends must answer while the other is also receiving requests.
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = [pool.submit(check, args.base_url, model, args.timeout) for model in models]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
