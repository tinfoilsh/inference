# syntax=docker/dockerfile:1.6
#
# Build with `docker buildx bake` from the repository root: the sidecar and
# tests stages are named build contexts supplied by docker-bake.hcl.
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.35.0@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2
# The Kimi K3 model repository at the revision the config pins.
ARG KIMI_K3_FILES=https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/6d0a0202956796543364d666ab19c6ad1a494ee1
# The Voxtral Small model repository at the revision the config pins.
ARG VOXTRAL_SMALL_FILES=https://huggingface.co/mistralai/Voxtral-Small-24B-2507/resolve/da5b42409f279fdd92febee0511a6c32828569c1

FROM ${VLLM_BASE_IMAGE} AS patched

ARG VLLM_BASE_COMMIT=4cc0dd4cb95e7cbe783e2532778520cfda95b914
RUN test "$VLLM_BUILD_COMMIT" = "$VLLM_BASE_COMMIT"

# Audio models need vLLM's "audio" extra. Its other dependencies are already
# in the image, which the import check confirms.
COPY requirements-audio.txt /tmp/requirements-audio.txt
RUN env -u UV_OVERRIDE uv pip install --system --no-deps --require-hashes \
      -r /tmp/requirements-audio.txt && \
    rm -rf /tmp/requirements-audio.txt /opt/uv/cache && \
    python3 -c "import av, scipy, soundfile, soxr; from mistral_common.audio import Audio"

COPY patches/ /tmp/patches/
RUN --mount=type=bind,source=apply-patches.sh,target=/tmp/apply-patches.sh \
    /tmp/apply-patches.sh /tmp/patches vllm flashinfer examples && \
    rm -rf /tmp/patches

# Kimi K3's tokenizer and its license, from the model repository by checksum.
ARG KIMI_K3_FILES
ADD --checksum=sha256:204ee39fbf13a6d6608b0d3ca1b4b04a14ac5f0a062a7fdee02e61f5d936f9c6 \
    ${KIMI_K3_FILES}/tokenization_kimi.py /tmp/kimi_k3_tokenizer/tokenization_kimi.py
ADD --checksum=sha256:e52c0427af2c2f263b56b3a94683acae3a1f634f96e516e473370b563b175bf1 \
    ${KIMI_K3_FILES}/encoding_k3.py /tmp/kimi_k3_tokenizer/encoding_k3.py
ADD --checksum=sha256:da05c356f773d22a0e1c6de390f280304d7cee6eb56fa161aa789d30dedba63b \
    ${KIMI_K3_FILES}/LICENSE /tmp/kimi_k3_tokenizer/LICENSE
RUN package="$(python3 -c 'import importlib.util; print(next(iter(importlib.util.find_spec("vllm").submodule_search_locations)))')" && \
    install -m 644 /tmp/kimi_k3_tokenizer/* "$package/transformers_utils/kimi_k3_tokenizer/" && \
    rm -rf /tmp/kimi_k3_tokenizer

COPY launch.py /opt/tinfoil/launch.py
COPY models/ /opt/tinfoil/models/
COPY single_use/ /opt/tinfoil/single_use/

# Compiled files, and vLLM's model inspection results: without them in its
# cache vLLM inspects the served model's class in a second process at each start.
RUN python3 -m compileall -q --invalidation-mode unchecked-hash /opt/tinfoil && \
    VLLM_CACHE_ROOT=/opt/tinfoil/vllm-cache python3 -c \
        "from vllm.model_executor.models.registry import ModelRegistry; ModelRegistry.fill_model_info_cache()" && \
    chmod -R a+rX /opt/tinfoil/vllm-cache

FROM patched AS test
COPY --from=tests . /opt/tests/
COPY --from=policy launch_flags.txt single_use_arguments.txt handoff_fields.txt engine_limits.txt /opt/tests/
COPY --from=policy testdata/handoff/ /opt/tests/handoff/
ARG KIMI_K3_FILES
ADD --chmod=644 --checksum=sha256:9fc322181b8ec44236e148916aea4b6c2467b66ded7bfaff0efe623ad750b852 \
    ${KIMI_K3_FILES}/tokenizer_config.json /opt/tests/kimi_k3/tokenizer_config.json
ARG VOXTRAL_SMALL_FILES
ADD --chmod=644 --checksum=sha256:f273e5826fb17fa3c2aa939211c2bb2997caa40d0084c337e11adb2541629a95 \
    ${VOXTRAL_SMALL_FILES}/params.json /opt/tests/voxtral_small/params.json
ADD --chmod=644 --checksum=sha256:4aaf3836c2a5332f029ce85a7a62255c966f47b6797ef81dedd0ade9c862e4a8 \
    ${VOXTRAL_SMALL_FILES}/tekken.json /opt/tests/voxtral_small/tekken.json
RUN uv venv --system-site-packages --python /usr/bin/python3.14 /opt/tests/.venv && \
    env -u UV_OVERRIDE uv pip install --python /opt/tests/.venv/bin/python --require-hashes \
      -r /opt/tests/requirements.txt && \
    PYTHONPATH=/opt/tinfoil /opt/tests/.venv/bin/python -m pytest --noconftest -q /opt/tests

FROM patched

# The home directory is writable scratch at run time, so Python must not
# import packages from it.
ENV PYTHONNOUSERSITE=1

# vLLM reports usage statistics to its developers unless this is set.
ENV VLLM_NO_USAGE_STATS=1

COPY --from=sidecar /inference-sidecar /opt/tinfoil/inference-sidecar
ENTRYPOINT ["python3", "-I", "/opt/tinfoil/launch.py"]
