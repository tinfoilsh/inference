#!/usr/bin/env bash
# Point the model configs at the images published under one tag.
#
# usage: .github/scripts/pin-images.sh <tag>
#
# The tag is one the Containers workflow pushed; gh must be able to read the organization's packages.
# A tag of a base/<base> branch (<version>-<base>) pins that branch's configs, any other tag the rest.
set -euo pipefail

readonly OWNER="tinfoilsh"
readonly REPOSITORY="inference"
readonly REGISTRY="ghcr.io/${OWNER}/${REPOSITORY}"
readonly IMAGES=(sidecar vllm omni)
readonly DIGEST_PATTERN='sha256:[0-9a-f]{64}'
# The base branch with configs of its own, and those configs.
readonly BRANCH_BASE="v0.34.1rc0"
readonly BRANCH_CONFIGS=" inkling-2-small.json kimi-k3-1-pro.json "
readonly BRANCH_TAG='^v[0-9]+\.[0-9]+\.[0-9]+-(v.+)$'

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <tag>" >&2
  exit 2
fi
readonly TAG="$1"

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

of_branch="no"
if [[ "${TAG}" =~ ${BRANCH_TAG} ]]; then
  if [[ "${BASH_REMATCH[1]}" != "${BRANCH_BASE}" ]]; then
    echo "no configs are listed for base/${BASH_REMATCH[1]}" >&2
    exit 1
  fi
  of_branch="yes"
fi
configs=()
for config in model-configs/*.json; do
  listed="no"
  if [[ "${BRANCH_CONFIGS}" == *" ${config##*/} "* ]]; then
    listed="yes"
  fi
  if [[ "${listed}" == "${of_branch}" ]]; then
    configs+=("${config}")
  fi
done

# Resolve every image first, so a missing one leaves the configs untouched.
resolved=()
for image in "${IMAGES[@]}"; do
  if ! grep -q "${REGISTRY}/${image}@" "${configs[@]}"; then
    continue
  fi
  digest="$(
    gh api --paginate "/orgs/${OWNER}/packages/container/${REPOSITORY}%2F${image}/versions" \
      --jq ".[] | select(.metadata.container.tags | index(\"${TAG}\")) | .name"
  )"
  if [[ ! "${digest}" =~ ^${DIGEST_PATTERN}$ ]]; then
    echo "expected one ${image} image tagged ${TAG}, found: ${digest:-none}" >&2
    exit 1
  fi
  resolved+=("${image}@${digest}")
done

for pin in "${resolved[@]}"; do
  image="${pin%%@*}"
  digest="${pin#*@}"
  sed -E -i.bak "s|(${REGISTRY}/${image})@${DIGEST_PATTERN}|\\1@${digest}|g" "${configs[@]}"
  rm -f "${configs[@]/%/.bak}"
  echo "${REGISTRY}/${image}@${digest}"
done
