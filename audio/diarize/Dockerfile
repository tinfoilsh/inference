# syntax=docker/dockerfile:1.6
#
# The speaker diarization image: the shared vLLM image, for its PyTorch, with a
# server for Nemotron 3 Diarization. Build with `docker buildx bake diarize`
# from the repository root; docker-bake.hcl supplies the vllm image as a named
# build context.
FROM vllm

# The model needs a newer Transformers than vLLM runs with. It goes in a
# directory of its own, with all it imports but PyTorch and NumPy, and the
# server puts that directory first on its path. vLLM's packages stay as they are.
COPY requirements.txt /tmp/requirements-diarize.txt
RUN env -u UV_OVERRIDE uv pip install --python /usr/bin/python3 --target /opt/tinfoil/diarize/packages \
      --no-deps --require-hashes -r /tmp/requirements-diarize.txt && \
    rm -rf /tmp/requirements-diarize.txt /opt/uv/cache

COPY nemotron.py server.py /opt/tinfoil/diarize/
RUN python3 -I /opt/tinfoil/diarize/server.py --check

ENTRYPOINT ["python3", "-I", "/opt/tinfoil/diarize/server.py"]
