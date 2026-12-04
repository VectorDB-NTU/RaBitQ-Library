#!/usr/bin/env bash

# Check that installed headers give consumers no ISA-divergent weak functions beyond
# the recorded baseline, and that no further public header includes Eigen.
# Usage: check-consumer-isa.sh [--update] [--allow-toolchain-mismatch] [--jobs N]
#        [WORK_DIR]
# Configures portable (NATIVE=OFF) GCC 14 and Clang 23 builds in WORK_DIR (a temporary
# directory by default), installs the GCC build there and compares the result with
# scripts/consumer_isa/*_allowlist.txt; --update rewrites them. Requires GCC 14,
# Clang 23 with OpenMP, llvm-objdump-23 and llvm-cxxfilt-23 (LLVM 23 tools), CMake
# and GNU objdump.
# See docs/development.md#consumer-isa-probe.

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
readonly repo_root

for tool in cmake objdump; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: $tool was not found" >&2
        exit 1
    fi
done

options=()
work_dir=""
while (($# > 0)); do
    case "$1" in
        --update | --allow-toolchain-mismatch) options+=("$1") ;;
        --jobs)
            if (($# < 2)); then
                echo "error: --jobs needs a value" >&2
                exit 2
            fi
            options+=("$1" "$2")
            shift
            ;;
        -*)
            echo "usage: $0 [--update] [--allow-toolchain-mismatch] [--jobs N] [WORK_DIR]" >&2
            exit 2
            ;;
        *) work_dir="$1" ;;
    esac
    shift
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
