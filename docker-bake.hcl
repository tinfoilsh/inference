variable "REGISTRY" {
  default = "ghcr.io/tinfoilsh/inference"
}

variable "TAG" {
  default = "dev"
}

variable "REVISION" {
  default = ""
}

# The text-to-speech image is built on main only: the vllm-omni release it
# adds does not import against this branch's vLLM base.
group "default" {
  targets = ["sidecar", "vllm"]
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
  context  = "omni"
  contexts = {
    vllm = "target:vllm"
  }
  tags = ["${REGISTRY}/omni:${TAG}"]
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
