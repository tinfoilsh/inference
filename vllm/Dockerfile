# syntax=docker/dockerfile:1.6
#
# Build with `docker buildx bake` from the repository root: the sidecar and
# tests stages are named build contexts supplied by docker-bake.hcl.
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484
FROM ${VLLM_BASE_IMAGE} AS patched

ARG VLLM_BASE_COMMIT=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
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
RUN uv venv --system-site-packages --python /usr/bin/python3.12 /opt/tests/.venv && \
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
