#!/bin/bash
# build.sh — build the Bantam engine: upstream llama.cpp at a pinned commit + the patches in patches/.
# usage: ./build.sh [-j N]      needs git, cmake >= 3.18, a C++17 compiler and the CUDA toolkit (12.x tested)
# Output: llama.cpp/build/bin (run.sh looks there by default).
set -e
cd "$(dirname "$0")"
COMMIT=7a7142b20f012d06e9a351e3ab0bc9b6553b9475
JOBS=$(nproc); [ "$1" = -j ] && [ -n "$2" ] && JOBS=$2
if [ ! -d llama.cpp ]; then
  git clone https://github.com/ggml-org/llama.cpp llama.cpp
fi
cd llama.cpp
[ "$(git rev-parse HEAD)" = $COMMIT ] || git checkout -q $COMMIT
if [ -z "$(git status --porcelain)" ]; then
  for p in ../patches/*.patch; do echo "applying $(basename "$p")"; git apply "$p"; done
else
  echo "llama.cpp has local changes: assuming the patches are already applied"
fi
# PTX for sm_61 and sm_80 (JIT-compiled once for Pascal/Turing/Ampere+ on first start) and the MMQ kernels:
# +46% prefill on Turing compared with the cuBLAS path (docs/lab-notebook.md).
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FORCE_MMQ=ON -DCMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$JOBS" --target llama-server llama-cli llama-fit-params
echo "built: $(pwd)/build/bin — now: scripts/setup_models.sh UD-IQ2_XXS && ./run.sh"
