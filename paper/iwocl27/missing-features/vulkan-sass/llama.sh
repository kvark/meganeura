#!/bin/bash
# Compile llama.cpp's F16 VK_NV_cooperative_matrix2 matmul shader, create its
# pipeline in four tile configurations with a private NVIDIA shader cache, and
# disassemble the cached machine code. Outputs in out/llama/<config>/.
# The shader is fetched from the commit whose files we used (Nov 30 2026).
# Needs the same tools as run.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
glslang=${GLSLANG:-glslangValidator}
export PATH=${CUDA:-/usr/local/cuda-13.1}/bin:$PATH
commit=779b413a673d8c05b3be7c7108bf5d5e45841f9b
src=$here/out/llama/src
mkdir -p "$src"
for f in mul_mm_cm2.comp types.glsl utils.glsl dequant_funcs_cm2.glsl ggml_type_ids.glsl iq_shmem_init.glsl; do
  [ -f "$src/$f" ] || curl -sfL --max-time 30 -o "$src/$f" \
    "https://raw.githubusercontent.com/ggml-org/llama.cpp/$commit/ggml/src/ggml-vulkan/vulkan-shaders/$f"
done
# The shader is normally compiled by vulkan-shaders-gen, which enables includes.
{ echo '#version 450'; echo '#extension GL_GOOGLE_include_directive : require'; tail -n +2 "$src/mul_mm_cm2.comp"; } \
  >"$src/mul_mm_cm2_inc.comp"
$glslang -V --target-env vulkan1.3 -S comp -DFLOAT16=1 -DACC_TYPE=float -DACC_TYPEV2=vec2 -DACC_TYPE_VEC4=vec4 \
  -DFLOAT_TYPE=float16_t -DFLOAT_TYPEV2=f16vec2 -DFLOAT_TYPEV4=f16vec4 -DFLOAT_TYPEV8=f16mat2x4 -DDATA_A_F16=1 \
  -DLOAD_VEC_A=1 -DLOAD_VEC_B=1 -DB_TYPE=float16_t -DB_TYPE_SCALAR=float16_t -DB_TYPEV4=f16vec4 -DD_TYPE=float \
  "$src/mul_mm_cm2_inc.comp" -o "$src/matmul_f16_cm2.spv" >/dev/null
# Specialization constants: 0 workgroup size, 1 BM, 2 BN, 3 BK, 4 enable
# smaller tiles at the edges, 5 aligned loads, 6 subgroup size. Four storage
# buffers and 112 bytes of push constants.
for v in "large-aligned 0=256 1=128 2=256 3=64 4=1 5=1 6=32" "large-unaligned 0=256 1=128 2=256 3=64 4=1 5=0 6=32" \
         "medium-aligned 0=256 1=128 2=128 3=64 4=0 5=1 6=32" "small-aligned 0=128 1=64 2=64 3=64 4=0 5=1 6=32"; do
  read -r name spec <<<"$v"
  o=$here/out/llama/$name
  rm -rf "$o"; mkdir -p "$o/cache"
  __GL_SHADER_DISK_CACHE_PATH=$o/cache __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1 \
    MEGANEURA_DEVICE_ID=${MEGANEURA_DEVICE_ID:-12036} \
    "$here/target/release/cm2probe" compile "$src/matmul_f16_cm2.spv" 4 112 $spec >"$o/run.log" 2>&1 \
    || { echo "$name failed: $(tail -2 "$o/run.log")"; continue; }
  python3 -I "$here/sass.py" "$o/cache" "$o/sass" >/dev/null
  printf '%-16s %s\n    %s\n' "$name" "$(grep -oE 'Register Count=[0-9]+|Shared Memory Size=[0-9]+' "$o/run.log" | tr '\n' ' ')" \
    "$(cat "$o/sass/counts.txt")"
done
