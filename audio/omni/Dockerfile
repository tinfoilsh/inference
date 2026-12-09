# syntax=docker/dockerfile:1.6
#
# The text-to-speech image: the shared vLLM image with vllm-omni added. Build
# with `docker buildx bake omni` from the repository root; docker-bake.hcl
# supplies the vllm image as a named build context.
FROM vllm

ARG OMNI_VERSION=0.34.0

# antlr4-python3-runtime ships as source only and builds with the image's
# setuptools.
COPY requirements.txt /tmp/requirements-omni.txt
RUN env -u UV_OVERRIDE uv pip install --system --no-deps --no-build-isolation --require-hashes \
      -r /tmp/requirements-omni.txt && \
    rm -rf /tmp/requirements-omni.txt /opt/uv/cache && \
    test "$(python3 -I -c 'import vllm_omni; print(vllm_omni.__version__)')" = "$OMNI_VERSION"

# Each patch is rooted at the upstream vllm-omni repository.
COPY patches/ /tmp/patches/
RUN set -eu; \
    package="$(python3 -I -c 'import importlib.util; print(next(iter(importlib.util.find_spec("vllm_omni").submodule_search_locations)))')"; \
    for patch in /tmp/patches/*.patch; do \
        roots="$(sed -n 's|^+++ b/\([^/]*\)/.*|\1|p' "$patch" | sort -u)"; \
        if [ "$roots" != vllm_omni ]; then \
            echo "$patch must touch only vllm_omni/" >&2; exit 1; \
        fi; \
        patch --directory="$(dirname "$package")" --strip=1 --batch --forward --fuzz=0 --no-backup-if-mismatch < "$patch"; \
    done; \
    find "$package" -name __pycache__ -type d -exec rm -rf {} +; \
    python3 -m compileall -q --invalidation-mode unchecked-hash "$package"; \
    rm -rf /tmp/patches

# The server must import, each deploy config must resolve against the one
# upstream ships, and the launch flags must still be vllm-omni options.
COPY deploy/ /opt/tinfoil/omni/deploy/
COPY check.py /tmp/check.py
RUN python3 -I /tmp/check.py /opt/tinfoil/omni/deploy && rm /tmp/check.py
