#!/bin/bash
# Build the twins for the RTX 5070. The explicit -gencode keeps the
# architecture-specific sm_120a features (plain -arch=sm_120a produced sm_120
# PTX here). The -D/-U flags work around a math-header conflict between CUDA
# 13.1 and newer glibc and libstdc++.
set -eu
cd "$(dirname "$0")"
CUDA=${CUDA:-/usr/local/cuda-13.1}
"$CUDA/bin/nvcc" -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a \
  -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_XOPEN_SOURCE=700 \
  twins.cu -o twins -lcublas -L"$CUDA/lib64/stubs" -lcuda
