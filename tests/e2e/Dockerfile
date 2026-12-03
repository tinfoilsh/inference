# syntax=docker/dockerfile:1.6
#
# The serving stack on vLLM's CPU image, for the end-to-end tests. It is
# built by `docker buildx bake e2e` and never published.
ARG VLLM_CPU_IMAGE=vllm/vllm-openai-cpu:v0.34.0@sha256:1640fdc27ae499572f611ffd4dc55e0b07ce97608f33566d5834c98671b115d4
FROM ${VLLM_CPU_IMAGE}

ARG VLLM_VERSION=0.34.0
RUN python3 -c "import vllm; assert vllm.__version__.split('+')[0] == '${VLLM_VERSION}', vllm.__version__"

RUN apt-get update && apt-get install --yes --no-install-recommends patch && rm -rf /var/lib/apt/lists/*

# The same patch queue as the served image, minus what the CPU image lacks.
COPY --from=vllm patches/ /tmp/patches/
RUN --mount=type=bind,from=vllm,source=apply-patches.sh,target=/tmp/apply-patches.sh \
    /tmp/apply-patches.sh /tmp/patches vllm examples && \
    rm -rf /tmp/patches

COPY --from=vllm launch.py /opt/tinfoil/launch.py
COPY --from=vllm models/ /opt/tinfoil/models/
COPY --from=vllm single_use/ /opt/tinfoil/single_use/
COPY --from=sidecar /inference-sidecar /opt/tinfoil/inference-sidecar
COPY hostile_worker.py realtime_session.py /opt/tests/e2e/
COPY --from=checks confinement_probe.py /opt/tests/e2e/confinement_probe.py

ENV PYTHONNOUSERSITE=1
ENV VLLM_NO_USAGE_STATS=1

# The CPU image sets LD_PRELOAD, which the launch rules refuse.
ENTRYPOINT ["env", "--unset=LD_PRELOAD", "python3", "-I", "/opt/tinfoil/launch.py"]
