#!/usr/bin/env bash
# Build the bonus kernels and tools.   kernels/build.sh [path/to/llama.cpp]
#   test_step / bench_step       : -march=native (AVX2+FMA on the laptop; AVX-512 where available)
#   test_step_avx2 / bench_avx2  : -march=haswell, the laptop code path, also on AVX-512 machines (x86-64 only)
#   ggml_op_test, ggml_ssm_scan_cmp : need a llama.cpp checkout with ggml built (scripts/00_build_llamacpp.py,
#                                  or the cmake line in run_bonus.sh); skipped if not found
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
LLAMA="${1:-${LLAMA_CPP_DIR:-$HERE/../../third_party/llama.cpp}}"
CXX="${CXX:-g++}"
ARCH="-march=native"; [ "$(uname -m)" = "aarch64" ] || [ "$(uname -m)" = "arm64" ] && ARCH="-mcpu=native"
FLAGS="-O3 -std=c++17 -Wall -Wno-unknown-pragmas -fopenmp"
mkdir -p build
set -x
$CXX $FLAGS $ARCH test_step.cpp  -o build/test_step
$CXX $FLAGS $ARCH bench_step.cpp -o build/bench_step
if [ "$(uname -m)" = "x86_64" ]; then
  $CXX $FLAGS -march=haswell test_step.cpp  -o build/test_step_avx2
  $CXX $FLAGS -march=haswell bench_step.cpp -o build/bench_step_avx2
fi
set +x
BIN=""
for d in "$LLAMA/build/bin" "$LLAMA/build/ggml/src" "$LLAMA/build"; do ls "$d"/libggml-cpu.* >/dev/null 2>&1 && BIN="$d" && break; done
if [ -d "$LLAMA/ggml/include" ] && [ -n "$BIN" ]; then
  set -x
  $CXX $FLAGS $ARCH ggml_op_test.cpp -I"$LLAMA/ggml/include" -L"$BIN" -lggml -lggml-base -lggml-cpu \
      -Wl,-rpath,"$BIN" -o build/ggml_op_test
  $CXX $FLAGS $ARCH ggml_ssm_scan_cmp.cpp -I"$LLAMA/ggml/include" -L"$BIN" -lggml -lggml-base -lggml-cpu \
      -Wl,-rpath,"$BIN" -o build/ggml_ssm_scan_cmp
else
  echo "!! ggml not found under $LLAMA: skipped ggml_op_test"
fi
