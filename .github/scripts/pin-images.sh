#!/usr/bin/env bash
# Point the model configs at the images published under one tag.
#
# usage: .github/scripts/pin-images.sh <tag> [config file name ...]
#
# The tag is one the Containers workflow pushed; gh must be able to read the organization's packages.
# A tag of a base/<base> branch (<version>-<base>) pins that branch's configs, any other tag the rest.
# A release's images are attested: their containers get the build as `provenance`. Other tags remove it.
# With config file names, only those configs are pinned.
set -euo pipefail

readonly OWNER="tinfoilsh"
readonly REPOSITORY="inference"
readonly REGISTRY="ghcr.io/${OWNER}/${REPOSITORY}"
# The images a release builds. omni is not built on this vLLM base: its pins and provenance stay.
readonly IMAGES=(sidecar vllm diarize)
readonly DIGEST_PATTERN='sha256:[0-9a-f]{64}'
# The base branch with configs of its own, and those configs.
readonly BRANCH_BASE="v0.34.1rc0"
readonly BRANCH_CONFIGS=" "
readonly BRANCH_TAG='^v[0-9]+\.[0-9]+\.[0-9]+-(v.+)$'
readonly RELEASE_TAG='^v[0-9]+\.[0-9]+\.[0-9]+(-v.+)?$'
# The build an attestation's certificate names, as a config states it.
readonly BUILD_OF_ATTESTATION='.[0].verificationResult.signature.certificate | {
  repository: (.sourceRepositoryURI | ltrimstr("https://github.com/")),
  repository_id: .sourceRepositoryIdentifier,
  workflow: (.buildSignerURI | capture("/\\.github/workflows/(?<file>[^@]+)@").file),
  ref: .sourceRepositoryRef,
  commit: .sourceRepositoryDigest
}'

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <tag> [config file name ...]" >&2
  exit 2
fi
readonly TAG="$1"
shift
readonly ONLY=" $* "

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

for name in "$@"; do
  if [[ ! -f "model-configs/${name}" ]]; then
    echo "no such config: model-configs/${name}" >&2
    exit 2
  fi
done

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
  if [[ "${listed}" == "${of_branch}" ]] && [[ "${ONLY}" == "  " || "${ONLY}" == *" ${config##*/} "* ]]; then
    configs+=("${config}")
  fi
done

if [[ ${#configs[@]} -eq 0 ]]; then
  echo "no config to pin for ${TAG}" >&2
  exit 1
fi
if [[ $# -gt 0 && ${#configs[@]} -ne $# ]]; then
  echo "${TAG} does not release every named config; it would pin only: ${configs[*]}" >&2
  exit 1
fi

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

# Every image of a release must be attested by one build.
build="null"
if [[ "${TAG}" =~ ${RELEASE_TAG} ]]; then
  for pin in "${resolved[@]}"; do
    attested="$(
      gh attestation verify "oci://${REGISTRY}/${pin}" --repo "${OWNER}/${REPOSITORY}" \
        --source-ref "refs/tags/${TAG}" --deny-self-hosted-runners --format json --jq "${BUILD_OF_ATTESTATION}"
    )"
    if [[ "${build}" != "null" && "${attested}" != "${build}" ]]; then
      echo "the images tagged ${TAG} are attested by different builds" >&2
      exit 1
    fi
    build="${attested}"
  done
fi

for pin in "${resolved[@]}"; do
  image="${pin%%@*}"
  digest="${pin#*@}"
  sed -E -i.bak "s|(${REGISTRY}/${image})@${DIGEST_PATTERN}|\\1@${digest}|g" "${configs[@]}"
  rm -f "${configs[@]/%/.bak}"
  echo "${REGISTRY}/${image}@${digest}"
done

for config in "${configs[@]}"; do
  jq --indent 2 --arg registry "${REGISTRY}/" --argjson build "${build}" '
    ($ARGS.positional | map($registry + .)) as $pinned
    | .containers |= map(
      if (.image // "") as $image | $pinned | index($image) then
        if $build == null then del(.provenance)
        else .provenance = {github: ($build | {repository, repository_id, workflow, ref, commit})} end
      else . end
    )
    | if $build == null then . else .security."include-config-in-attestation" = true end
  ' "${config}" --args "${resolved[@]}" > "${config}.new"
  mv "${config}.new" "${config}"
done
if [[ "${build}" != "null" ]]; then
  echo "provenance: ${build}"
fi
