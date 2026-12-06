#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/native/build}"
OUT_DIR="${OUT_DIR:-${BUILD_DIR}/roofline}"
STRICT=0
ARCHES="${CMAKE_CUDA_ARCHITECTURES:-}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --arches) ARCHES="$2"; shift 2 ;;
    --strict) STRICT=1; EXTRA_ARGS+=("--strict"); shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "${OUT_DIR}"

CMAKE_ARGS=(-S "${ROOT_DIR}/native" -B "${BUILD_DIR}" -G Ninja -DCMAKE_BUILD_TYPE=Release -DH3_TESTS=ON)
if [[ -n "${ARCHES}" ]]; then
  CMAKE_ARGS+=("-DCMAKE_CUDA_ARCHITECTURES=${ARCHES}")
fi

cmake "${CMAKE_ARGS[@]}"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
cmake --build "${BUILD_DIR}" --target test_kernels_roofline -j"$(( JOBS > 2 ? JOBS / 2 : 1 ))"

SPILL_RC=0
if [[ "${STRICT}" -eq 1 ]]; then
  python3 "${ROOT_DIR}/scripts/check_spills.py" "${BUILD_DIR}" --strict-hot --json "${OUT_DIR}/spills.json" || SPILL_RC=$?
else
  python3 "${ROOT_DIR}/scripts/check_spills.py" "${BUILD_DIR}" --json "${OUT_DIR}/spills.json"
fi

ROOFLINE_RC=0
"${BUILD_DIR}/test_kernels_roofline" --json "${OUT_DIR}/roofline.json" "${EXTRA_ARGS[@]}" || ROOFLINE_RC=$?

if [[ "${STRICT}" -eq 1 ]]; then
  [[ "${SPILL_RC}" -eq 0 && "${ROOFLINE_RC}" -eq 0 ]]
fi
