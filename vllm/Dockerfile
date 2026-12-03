# syntax=docker/dockerfile:1.6
#
# Build with `docker buildx bake` from the repository root: the sidecar and
# tests stages are named build contexts supplied by docker-bake.hcl.
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:nightly-f2f9edcac30d128bc090a3c032e4ba125716a641@sha256:48469cd1afd6cd86d3f2108bdc1524c7ed16d1fcca85ac4863f87bbae00629b1
ARG VLLM_BASE_COMMIT=f2f9edcac30d128bc090a3c032e4ba125716a641
# The Kimi K3 model repository at the revision the config pins.
ARG KIMI_K3_FILES=https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/6d0a0202956796543364d666ab19c6ad1a494ee1

FROM ${VLLM_BASE_IMAGE} AS base

ARG VLLM_BASE_COMMIT
RUN test "$VLLM_BUILD_COMMIT" = "$VLLM_BASE_COMMIT"

# Kimi K3's native AttnRes kernel, built from upstream's source at the base
# commit with patch 0064 and upstream's build flags, as a library of its own.
# It is stripped: its symbol table names a temporary file after the compiler's
# process ID. The checksum is of the stripped build that was tested on a B300.
FROM base AS kernel
ARG VLLM_BASE_COMMIT
ADD --checksum=sha256:ff42d7d0e7e6eefdf9250630aed1bd298f107a02fd82c2fb12380e12ed9a1e56 \
    https://raw.githubusercontent.com/vllm-project/vllm/${VLLM_BASE_COMMIT}/csrc/kimi_k3/attn_res_kernel.cu \
    /vllm-workspace/csrc/kimi_k3/attn_res_kernel.cu
ADD --checksum=sha256:f619e1943039a67a3254f7e0679e1f3e0faa9d8fccae795f3b20df9e91a8a429 \
    https://raw.githubusercontent.com/vllm-project/vllm/${VLLM_BASE_COMMIT}/csrc/torch_utils.h \
    /vllm-workspace/csrc/torch_utils.h
COPY patches/ /tmp/patches/
COPY kernels/kimi_k3_attn_res.cpp /vllm-workspace/csrc/tinfoil_kimi_k3_attn_res.cpp
RUN --mount=type=bind,source=apply-patches.sh,target=/tmp/apply-patches.sh \
    set -eu; \
    /tmp/apply-patches.sh /tmp/patches csrc; \
    torch="$(python3 -c 'import importlib.util; print(next(iter(importlib.util.find_spec("torch").submodule_search_locations)))')"; \
    nvcc --version; g++ --version; \
    flags="-std=c++20 -O3 -DNDEBUG -Xcompiler=-fPIC -Xcompiler=-fvisibility=hidden \
      -DUSE_CUDA -DENABLE_FP8 -DTORCH_TARGET_VERSION=0x020B000000000000ULL \
      -I$torch/include -I$torch/include/torch/csrc/api/include"; \
    mkdir /build /out; \
    nvcc $flags -gencode arch=compute_100f,code=sm_100f \
      --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math --compress-mode=size \
      -Dkimi_k3_attn_res=tinfoil_kimi_k3_attn_res \
      -c /vllm-workspace/csrc/kimi_k3/attn_res_kernel.cu -o /build/attn_res_kernel.o; \
    nvcc $flags -c /vllm-workspace/csrc/tinfoil_kimi_k3_attn_res.cpp -o /build/registration.o; \
    g++ -shared -o /out/kimi_k3_attn_res.so /build/attn_res_kernel.o /build/registration.o \
      -Wl,--no-undefined -Wl,--as-needed \
      -L"$torch/lib" -ltorch -ltorch_cpu -ltorch_cuda -lc10 \
      -L/usr/local/cuda/lib64 -l:libcudart.so.13; \
    strip --strip-all /out/kimi_k3_attn_res.so; \
    sha256sum /out/kimi_k3_attn_res.so; \
    echo "3fb2e5753ccc0510e511fc6531f9190567bc82b15385f33e7b4f2489cc778d29  /out/kimi_k3_attn_res.so" | sha256sum --check

FROM base AS patched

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

COPY --from=kernel /out/kimi_k3_attn_res.so /opt/tinfoil/kernels/kimi_k3_attn_res.so
COPY launch.py /opt/tinfoil/launch.py
COPY models/ /opt/tinfoil/models/
COPY single_use/ /opt/tinfoil/single_use/

FROM patched AS test
COPY --from=tests . /opt/tests/
COPY --from=policy launch_flags.txt single_use_arguments.txt handoff_fields.txt engine_limits.txt /opt/tests/
COPY --from=policy testdata/handoff/ /opt/tests/handoff/
ARG KIMI_K3_FILES
ADD --chmod=644 --checksum=sha256:9fc322181b8ec44236e148916aea4b6c2467b66ded7bfaff0efe623ad750b852 \
    ${KIMI_K3_FILES}/tokenizer_config.json /opt/tests/kimi_k3/tokenizer_config.json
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
