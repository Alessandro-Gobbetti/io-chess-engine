#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${ENGINE_DIR}/.." && pwd)"

MODEL_DIR="${1:-${REPO_DIR}/training/latest/exported}"
BUILD_GEN="${ENGINE_DIR}/build-pgo-gen"
BUILD_USE="${ENGINE_DIR}/build-pgo"
PROF_DIR="${BUILD_GEN}/pgo_profiles"
MERGED_PROF="${BUILD_USE}/default.profdata"

if [[ ! -f "${MODEL_DIR}/native_weights.bin" ]]; then
  echo "Error: native_weights.bin not found in ${MODEL_DIR}" >&2
  exit 1
fi

JOBS="${JOBS:-8}"
if command -v sysctl >/dev/null 2>&1; then
  JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo "${JOBS}")"
elif command -v nproc >/dev/null 2>&1; then
  JOBS="$(nproc)"
fi

rm -rf "${BUILD_GEN}"
mkdir -p "${PROF_DIR}"

echo "[1/3] Configuring & building instrumented binary (${BUILD_GEN})..."
cmake -S "${ENGINE_DIR}" -B "${BUILD_GEN}" -DCMAKE_BUILD_TYPE=Release \
  -DIO_PGO_MODE=GENERATE -DIO_PGO_PROFILE="${PROF_DIR}"
cmake --build "${BUILD_GEN}" --target io-chess -j "${JOBS}"

IS_GNU=0
if grep -q "^IO_PGO_COMPILER_ID:INTERNAL=GNU$" "${BUILD_GEN}/CMakeCache.txt" 2>/dev/null || \
   grep -Rq 'CMAKE_CXX_COMPILER_ID "GNU"' "${BUILD_GEN}/CMakeFiles/" 2>/dev/null; then
  IS_GNU=1
fi

echo "[2/3] Collecting representative 4-thread search profile (~16s)..."
LLVM_PROFILE_FILE="${PROF_DIR}/pgo-%p.profraw" python3 - "${BUILD_GEN}/io-chess" "${MODEL_DIR}" <<'PYEOF'
import subprocess, sys

bin_path, model_dir = sys.argv[1], sys.argv[2]
fens = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pppn1ppp/4pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 8",
    "r2q1rk1/1p1nbppp/p2pb3/4p3/4P3/1NN1BP2/PPPQ2PP/2KR1B1R w - - 0 11",
    "2r2rk1/pp2bppp/1qn1pn2/3p4/3P4/2NBPN2/PP1B1PPP/R2Q1RK1 w - - 0 12",
    "1r1q1r1k/Q4bpp/3b4/8/5p2/2NP1P1P/PPP2PK1/R1B2R2 b - - 2 23",
    "2kr3r/p1p3p1/2p3b1/qp2P2p/2P1P1p1/1R2Q2P/P2N1P2/R5K1 w - - 1 24",
    "8/8/p1p5/1p5p/1P5p/8/PPP2K1p/4R1rk w - - 0 1",
    "4k3/3ppp2/8/8/8/8/3PPP2/4K3 w - - 0 1",
]

p = subprocess.Popen(
    [bin_path, "--model", model_dir],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    text=True, bufsize=1
)
p.stdin.write("uci\nsetoption name OwnBook value false\nsetoption name Hash value 256\nsetoption name Threads value 4\nisready\n")
p.stdin.flush()
while True:
    line = p.stdout.readline()
    if not line or line.strip() == "readyok":
        break

for fen in fens:
    p.stdin.write("ucinewgame\nisready\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line or line.strip() == "readyok":
            break
    p.stdin.write(f"position fen {fen}\ngo movetime 2000\n")
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line or line.strip().startswith("bestmove"):
            break

p.stdin.write("quit\n")
p.stdin.flush()
p.wait(timeout=15)
if p.returncode != 0:
    sys.exit(p.returncode)
PYEOF

if [[ "${IS_GNU}" -eq 1 ]]; then
  GCDA_COUNT="$(find "${PROF_DIR}" "${BUILD_GEN}" -name '*.gcda' 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "${GCDA_COUNT}" -eq 0 ]]; then
    echo "Error: No .gcda profile files were generated in ${PROF_DIR}." >&2
    exit 1
  fi
  echo "[3/3] Rebuilding PGO-optimized binary with GCC (${BUILD_USE}/io-chess)..."
  cmake -S "${ENGINE_DIR}" -B "${BUILD_GEN}" -DCMAKE_BUILD_TYPE=Release \
    -DIO_PGO_MODE=USE -DIO_PGO_PROFILE="${PROF_DIR}"
  cmake --build "${BUILD_GEN}" --target io-chess -j "${JOBS}"
  rm -rf "${BUILD_USE}"
  mkdir -p "${BUILD_USE}"
  cp "${BUILD_GEN}/io-chess" "${BUILD_USE}/io-chess"
else
  if ! compgen -G "${PROF_DIR}/*.profraw" >/dev/null; then
    echo "Error: No .profraw profile files were generated in ${PROF_DIR}." >&2
    exit 1
  fi
  rm -rf "${BUILD_USE}"
  mkdir -p "${BUILD_USE}"
  if command -v xcrun >/dev/null 2>&1 && xcrun -f llvm-profdata >/dev/null 2>&1; then
    xcrun llvm-profdata merge -output="${MERGED_PROF}" "${PROF_DIR}"/*.profraw
  elif command -v llvm-profdata >/dev/null 2>&1; then
    llvm-profdata merge -output="${MERGED_PROF}" "${PROF_DIR}"/*.profraw
  else
    echo "Error: llvm-profdata not found to merge Clang .profraw profiles." >&2
    exit 1
  fi

  echo "[3/3] Configuring & building PGO-optimized binary (${BUILD_USE})..."
  cmake -S "${ENGINE_DIR}" -B "${BUILD_USE}" -DCMAKE_BUILD_TYPE=Release \
    -DIO_PGO_MODE=USE -DIO_PGO_PROFILE="${MERGED_PROF}"
  cmake --build "${BUILD_USE}" --target io-chess -j "${JOBS}"
fi

rm -rf "${BUILD_GEN}"
echo "Done! PGO binary: ${BUILD_USE}/io-chess"
