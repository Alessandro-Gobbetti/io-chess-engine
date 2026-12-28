#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

UNAME_S="$(uname -s)"
if [[ "$UNAME_S" == "Darwin" ]]; then
  OUT_LIB="${SCRIPT_DIR}/libbinpack_loader.dylib"
  SHARED_FLAGS=(-dynamiclib)
  ARCH_FLAG="-mcpu=native"
  MACOS_SDK="$(xcrun --show-sdk-path)"
  PLATFORM_FLAGS=(-isystem "${MACOS_SDK}/usr/include/c++/v1")
else
  OUT_LIB="${SCRIPT_DIR}/libbinpack_loader.so"
  SHARED_FLAGS=(-shared)
  ARCH_FLAG="-march=native"
  PLATFORM_FLAGS=()
fi

CXX="${CXX:-c++}"
"$CXX" -O3 -std=c++20 -fPIC -pthread "$ARCH_FLAG" \
  "${PLATFORM_FLAGS[@]+"${PLATFORM_FLAGS[@]}"}" \
  "${SHARED_FLAGS[@]}" \
  -I"${SCRIPT_DIR}" \
  -isystem "${SCRIPT_DIR}/vendor/binpack" \
  -I"${REPO_ROOT}/preprocessing/include" \
  -isystem "${REPO_ROOT}/preprocessing/lib/chess" \
  -I"${REPO_ROOT}/engine/src/eval" \
  "${SCRIPT_DIR}/binpack_loader.cpp" \
  "${SCRIPT_DIR}/sf_binpack_shim.cpp" \
  "${REPO_ROOT}/preprocessing/src/FactorizedFeatureExtractor.cpp" \
  -o "$OUT_LIB"

echo "[build_loader] Built: ${OUT_LIB}"
