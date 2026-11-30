#!/usr/bin/env bash
# Check that a release tag is on the branch it releases, and print that branch.
#
# usage: .github/scripts/release-branch.sh <tag>
#
# vMAJOR.MINOR.PATCH releases main; vMAJOR.MINOR.PATCH-<base> releases base/<base>.
# The tag's commit is HEAD, and the branches are fetched as origin/<branch>.
set -euo pipefail

readonly VERSION='v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)'

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <tag>" >&2
  exit 2
fi
readonly TAG="$1"

if [[ "${TAG}" =~ ^${VERSION}$ ]]; then
  branch="main"
elif [[ "${TAG}" =~ ^${VERSION}-(v[0-9a-z.]+)$ ]]; then
  branch="base/${BASH_REMATCH[4]}"
else
  echo "::error::Tag must be vMAJOR.MINOR.PATCH, or vMAJOR.MINOR.PATCH-<base> for a base/<base> branch" >&2
  exit 1
fi

for ref in "origin/${branch}" origin/main; do
  if ! git rev-parse --verify --quiet "${ref}^{commit}" > /dev/null; then
    echo "::error::Tag ${TAG} needs ${ref}, which is not fetched" >&2
    exit 1
  fi
done
if ! git merge-base --is-ancestor HEAD "origin/${branch}"; then
  echo "::error::Tag ${TAG} is not on ${branch}" >&2
  exit 1
fi
if [[ "${branch}" != "main" ]] && git merge-base --is-ancestor HEAD origin/main; then
  echo "::error::Tag ${TAG} is on main, not on ${branch}" >&2
  exit 1
fi
echo "${branch}"
