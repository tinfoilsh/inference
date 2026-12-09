#!/bin/sh
# Apply the patch queue to an installed vLLM. Patches for a root that is not
# named are skipped.
#
#   apply-patches.sh <patch directory> <root>...
set -eu

patches="$1"
shift
package="$(python3 -c 'import importlib.util; print(next(iter(importlib.util.find_spec("vllm").submodule_search_locations)))')"

for patch in "$patches"/*.patch; do
    # A patch that only deletes files names them on its "---" lines.
    roots="$(sed -n 's|^+++ b/\([^/]*\)/.*|\1|p; s|^--- a/\([^/]*\)/.*|\1|p' "$patch" | sort -u)"
    case "$roots" in
        vllm | flashinfer) directory="$(dirname "$package")" ;;
        examples) directory=/vllm-workspace ;;
        *)
            echo "$patch must touch only one of vllm/, flashinfer/ or examples/" >&2
            exit 1
            ;;
    esac
    case " $* " in
        *" $roots "*) ;;
        *)
            echo "skipping $(basename "$patch"): no $roots in this image"
            continue
            ;;
    esac
    patch --directory="$directory" --strip=1 --batch --forward --fuzz=0 --no-backup-if-mismatch < "$patch"
done
find "$package" -name __pycache__ -type d -exec rm -rf {} +
# The image is read-only at run time, so sources left without compiled files are compiled again by every process.
find "$(dirname "$package")" -maxdepth 1 \( -name vllm -o -name flashinfer \) \
    -exec python3 -m compileall -q --invalidation-mode unchecked-hash {} +
