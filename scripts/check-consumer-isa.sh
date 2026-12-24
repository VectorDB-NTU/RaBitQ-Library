#!/usr/bin/env bash

# Check that installed headers and library sources give consumers no ISA-divergent weak
# functions (the allowlist must stay empty), and that no public non-detail header
# includes Eigen.
# Usage: check-consumer-isa.sh [--update] [--compiler gcc|clang]
#        [--allow-toolchain-mismatch] [--jobs N] [WORK_DIR]
#        check-consumer-isa.sh --update-from DIR [--update-from DIR]...
# Configures portable (NATIVE=OFF) GCC 14 and Clang 23 builds in WORK_DIR (a temporary
# directory by default), installs the GCC build there and compares the result with
# scripts/consumer_isa/*_allowlist.txt; --update rewrites them. --compiler runs one
# compiler's half (the Eigen check belongs to GCC's), as each CI job does.
# --update-from only rewrites the allowlists, from the lists an earlier run left in
# DIR, such as a downloaded CI artifact. Requires GCC 14, Clang 23 with OpenMP,
# llvm-objdump-23 and llvm-cxxfilt-23 (LLVM 23 tools), CMake and GNU objdump; one
# half needs only its own compiler besides the tools.
# See docs/development/consumer-isa.md#consumer-isa-probe.

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
readonly repo_root

options=()
work_dir=""
update_from=false
while (($# > 0)); do
    case "$1" in
        --update | --allow-toolchain-mismatch) options+=("$1") ;;
        --jobs | --compiler | --update-from)
            if (($# < 2)); then
                echo "error: $1 needs a value" >&2
                exit 2
            fi
            if [[ "$1" == --update-from ]]; then
                update_from=true
            fi
            options+=("$1" "$2")
            shift
            ;;
        -*)
            echo "usage: $0 [--update] [--compiler gcc|clang] [--allow-toolchain-mismatch] [--jobs N] [WORK_DIR]" >&2
            echo "       $0 --update-from DIR [--update-from DIR]..." >&2
            exit 2
            ;;
        *) work_dir="$1" ;;
    esac
    shift
done

if [[ "$update_from" == true ]]; then
    # Nothing is built: no tools and no work directory. check.py rejects a stray
    # argument, such as a second directory without its own --update-from.
    exec "${PYTHON:-python3}" -I "$repo_root/scripts/consumer_isa/check.py" "${options[@]}" \
        ${work_dir:+"$work_dir"}
fi

for tool in cmake objdump; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: $tool was not found" >&2
        exit 1
    fi
done

temporary=false
if [[ -z "$work_dir" ]]; then
    work_dir="$(mktemp -d)"
    temporary=true
fi
mkdir -p "$work_dir/tmp"
export TMPDIR="$work_dir/tmp"

status=0
"${PYTHON:-python3}" -I "$repo_root/scripts/consumer_isa/check.py" "${options[@]}" "$work_dir" ||
    status=$?
if [[ "$temporary" == true ]]; then
    if ((status == 0)); then
        rm -rf -- "$work_dir"
    else
        # Keep the lists this run found and its report for inspection.
        echo "kept $work_dir" >&2
    fi
fi
exit "$status"
