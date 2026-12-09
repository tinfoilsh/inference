variable "REGISTRY" {
  default = "ghcr.io/tinfoilsh/inference"
}

variable "TAG" {
  default = "dev"
}

variable "REVISION" {
  default = ""
}

# The text-to-speech image is left out: vllm-omni 0.34.0, the newest release,
# does not import against vLLM v0.35.0.
group "default" {
  targets = ["sidecar", "vllm", "diarize"]
}

target "_labels" {
  labels = {
    "org.opencontainers.image.source"   = "https://github.com/tinfoilsh/inference"
    "org.opencontainers.image.revision" = REVISION
  }
}

target "sidecar" {
  inherits = ["_labels"]
  context  = "sidecar"
  tags     = ["${REGISTRY}/sidecar:${TAG}"]
}

target "vllm" {
  inherits = ["_labels"]
  context  = "vllm"
  contexts = {
    sidecar = "target:sidecar"
  }
  tags = ["${REGISTRY}/vllm:${TAG}"]
}

target "omni" {
  inherits = ["_labels"]
  context  = "audio/omni"
  contexts = {
    vllm = "target:vllm"
  }
  tags = ["${REGISTRY}/omni:${TAG}"]
}

target "diarize" {
  inherits = ["_labels"]
  context  = "audio/diarize"
  contexts = {
    vllm = "target:vllm"
  }
  tags = ["${REGISTRY}/diarize:${TAG}"]
}

target "vllm-test" {
  context = "vllm"
  target  = "test"
  contexts = {
    tests  = "tests/vllm"
    policy = "sidecar/policy"
  }
  output = ["type=cacheonly"]
}

target "e2e" {
  context = "tests/e2e"
  contexts = {
    vllm    = "vllm"
    sidecar = "target:sidecar"
    checks  = "tests/vllm"
  }
  tags = ["inference-e2e:local"]
}
