#!/bin/bash
# Build each VK_NV_cooperative_matrix2 GEMM variant, create its pipeline on the
# RTX 5070 with a private NVIDIA shader cache, time it, and disassemble the
# cached machine code.
# usage: run.sh M N K  (outputs in out/<M>x<N>x<K>/<variant>/)
# Needs: cargo build --release; glslangValidator with GL_NV_cooperative_matrix2
# (set GLSLANG); nvdisasm from CUDA (set CUDA); Python 3.14 for compression.zstd.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
glslang=${GLSLANG:-glslangValidator}
export PATH=${CUDA:-/usr/local/cuda-13.1}/bin:$PATH
M=$1 N=$2 K=$3
# name BM BN BK WG SCOPE TENSOR CLAMP
variants=(
  "wg256-tensor-clamp 128 128 32 256 gl_ScopeWorkgroup 1 1"
  "wg256-tensor 128 128 32 256 gl_ScopeWorkgroup 1 0"
  "wg256-strided 128 128 32 256 gl_ScopeWorkgroup 0 0"
  "wg256-tensor-256x128 256 128 32 256 gl_ScopeWorkgroup 1 0"
  "wg128-tensor 64 128 32 128 gl_ScopeWorkgroup 1 0"
  "sg-tensor-64x64 64 64 32 32 gl_ScopeSubgroup 1 0"
  "sg-strided-64x64 64 64 32 32 gl_ScopeSubgroup 0 0"
)
for v in "${variants[@]}"; do
  read -r name bm bn bk wg scope tensor clamp <<<"$v"
  [ -n "${ONLY:-}" ] && [[ "$name" != $ONLY ]] && continue
  out=$here/out/${M}x${N}x${K}/$name
  rm -rf "$out"; mkdir -p "$out/cache"
  if ! $glslang -V --target-env vulkan1.3 -S comp -DBM=$bm -DBN=$bn -DBK=$bk -DWG=$wg -DSCOPE=$scope \
      -DTENSOR=$tensor -DCLAMP=$clamp "$here/shaders/gemm.comp" -o "$out/gemm.spv" >"$out/glslang.log" 2>&1; then
    echo "$name: glslang failed: $(grep -m1 ERROR "$out/glslang.log")"; continue
  fi
  if ! __GL_SHADER_DISK_CACHE_PATH=$out/cache __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1 \
      MEGANEURA_DEVICE_ID=${MEGANEURA_DEVICE_ID:-12036} \
      "$here/target/release/cm2probe" run "$out/gemm.spv" $bm $bn $M $N $K >"$out/run.log" 2>&1; then
    echo "$name: run failed: $(tail -1 "$out/run.log")"; continue
  fi
  python3 -I "$here/sass.py" "$out/cache" "$out/sass" >/dev/null
  printf '%-22s %s | %s\n' "$name" "$(grep -oE 'median [0-9.]+ us per GEMM \([0-9.]+ TFLOP/s\)' "$out/run.log")" \
    "$(grep -oE 'worst.*' "$out/run.log" | grep -oE '[0-9.]+e-?[0-9]+$')"
  grep -h '^stats' "$out/run.log" | sed 's/^stats: /    stats: /'
  echo "    sass: $(cat "$out/sass/counts.txt")"
done
