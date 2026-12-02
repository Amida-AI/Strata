#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$ROOT/build/strata-ink2"
mkdir -p "$BUILD"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
ARCH="${CUDA_ARCH:-sm_121a}"

echo "Compiling inkling2_tq_cuda.cu ($ARCH)..."
"$NVCC" -O3 -arch="$ARCH" --use_fast_math -std=c++20 \
  -I"$ROOT/engine/include" \
  -c "$ROOT/engine/src/kernels/cuda/inkling2_tq_cuda.cu" -o "$BUILD/inkling2_tq_cuda.o"

if [ ! -f "$BUILD/native_mmvq.o" ] || [ "$ROOT/engine/src/kernels/cuda/native_mmvq.cu" -nt "$BUILD/native_mmvq.o" ]; then
  echo "Compiling Strata v0.2.24 native_mmvq.cu ($ARCH)..."
  "$NVCC" -O3 -arch="$ARCH" --use_fast_math -std=c++20 \
    -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_MMQ_KQUANTS=1 -DSTRATA_VERIFY_MAX_T=8 \
    -I"$ROOT/engine/include" -I"$ROOT/engine/src/kernels/cuda" \
    -c "$ROOT/engine/src/kernels/cuda/native_mmvq.cu" -o "$BUILD/native_mmvq.o"
fi

echo "Compiling strata_ink2_stubs.cpp & strata_ink2_main.cpp..."
g++ -O3 -std=c++20 -I"$ROOT/engine/include" -I/usr/local/cuda/include \
  -c "$ROOT/engine/src/core/strata_ink2_stubs.cpp" -o "$BUILD/strata_ink2_stubs.o"
g++ -O3 -std=c++20 -I"$ROOT/engine/include" -I/usr/local/cuda/include \
  -c "$ROOT/engine/src/core/strata_ink2_main.cpp" -o "$BUILD/strata_ink2_main.o"

echo "Linking strata-ink2..."
"$NVCC" -O3 -arch="$ARCH" \
  "$BUILD/strata_ink2_main.o" "$BUILD/strata_ink2_stubs.o" "$BUILD/inkling2_tq_cuda.o" "$BUILD/native_mmvq.o" \
  -o "$BUILD/strata-ink2"
ls -lh "$BUILD/strata-ink2"
echo "BUILD_STRATA_INK2_OK"
