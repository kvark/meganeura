#!/bin/bash
# Time the cooperative matrix GEMM variants of gemm.comp on the RTX 5070 with
# operand buffers declared as float16_t or as uvec4, and disassemble each.
# usage: [REP=n] [ONLY=glob] run.sh M N K   (results in out/[<REP>/]<M>x<K>x<N>/<variant>/)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
probe=$HOME/studies/coopmat2-tma-20261130
glslang=/x/Code/inferena-results/matrix-loads-20261116/mesa-deps/usr/bin/glslangValidator
export PATH=/usr/local/cuda-13.1/bin:$PATH
M=$1 N=$2 K=$3
# name BM BN BK WG SCOPE TENSOR CLAMP V4 STATIC
variants=(
  "wg-tensor-f16 128 128 32 256 gl_ScopeWorkgroup 1 0 0 0"
  "wg-tensor-v4 128 128 32 256 gl_ScopeWorkgroup 1 0 1 0"
  "wg-tensor-v4-static 128 128 32 256 gl_ScopeWorkgroup 1 0 1 1"
  "wg-tensor-f16-static 128 128 32 256 gl_ScopeWorkgroup 1 0 0 1"
  "wg-tensor-v4-k16 128 128 16 256 gl_ScopeWorkgroup 1 0 1 1"
  "wg-tensor-clamp-f16 128 128 32 256 gl_ScopeWorkgroup 1 1 0 0"
  "wg-tensor-clamp-v4 128 128 32 256 gl_ScopeWorkgroup 1 1 1 0"
  "wg-strided-f16 128 128 32 256 gl_ScopeWorkgroup 0 0 0 0"
  "wg-strided-v4 128 128 32 256 gl_ScopeWorkgroup 0 0 1 0"
  "wg-strided-v4-static 128 128 32 256 gl_ScopeWorkgroup 0 0 1 1"
  "wg-strided-f16-static 128 128 32 256 gl_ScopeWorkgroup 0 0 0 1"
  "wg-strided-v4-static-k16 128 128 16 256 gl_ScopeWorkgroup 0 0 1 1"
  "wg-strided-f16-static-k16 128 128 16 256 gl_ScopeWorkgroup 0 0 0 1"
  "wg64-strided-f16-static 128 64 32 128 gl_ScopeWorkgroup 0 0 0 1"
  "wg-tensor-clamp-f16-static 128 128 32 256 gl_ScopeWorkgroup 1 1 0 1"
  "sg-strided-f16-static 64 64 32 32 gl_ScopeSubgroup 0 0 0 1"
  "sg16-strided-f16-static 16 16 16 32 gl_ScopeSubgroup 0 0 0 1"
  "wg-strided-f16-stride-const 128 128 32 256 gl_ScopeWorkgroup 0 0 0 2"
  "wg-strided-f16-loop-const 128 128 32 256 gl_ScopeWorkgroup 0 0 0 3"
  "wg-tensor-f16-dims-const 128 128 32 256 gl_ScopeWorkgroup 1 0 0 2"
  "wg-tensor-f16-loop-const 128 128 32 256 gl_ScopeWorkgroup 1 0 0 3"
  "sg-strided-f16 64 64 32 32 gl_ScopeSubgroup 0 0 0 0"
  "sg-strided-v4 64 64 32 32 gl_ScopeSubgroup 0 0 1 0"
  "sg-strided-v4-static 64 64 32 32 gl_ScopeSubgroup 0 0 1 1"
  "sg16-strided-f16 16 16 16 32 gl_ScopeSubgroup 0 0 0 0"
  "sg16-strided-v4-static 16 16 16 32 gl_ScopeSubgroup 0 0 1 1"
)
for v in "${variants[@]}"; do
  read -r name bm bn bk wg scope tensor clamp v4 static <<<"$v"
  [ -n "${ONLY:-}" ] && [[ "$name" != $ONLY ]] && continue
  out=$here/out/${REP:+$REP/}${M}x${K}x${N}/$name
  mkdir -p "$out/cache"
  if ! $glslang -V --target-env vulkan1.3 -S comp -DBM=$bm -DBN=$bn -DBK=$bk -DWG=$wg -DSCOPE=$scope \
      -DTENSOR=$tensor -DCLAMP=$clamp -DV4=$v4 -DSTATIC=$static -DDM=$M -DDN=$N -DDK=$K \
      "$here/gemm.comp" -o "$out/gemm.spv" >"$out/glslang.log" 2>&1; then
    echo "$name: glslang failed: $(grep -m1 ERROR "$out/glslang.log")"; continue
  fi
  if ! __GL_SHADER_DISK_CACHE_PATH=$out/cache __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1 MEGANEURA_DEVICE_ID=12036 \
      "$probe/target/release/cm2probe" run "$out/gemm.spv" $bm $bn $M $N $K >"$out/run.log" 2>&1; then
    echo "$name: run failed: $(tail -1 "$out/run.log" | cut -c1-200)"; continue
  fi
  python3 -I "$probe/sass.py" "$out/cache" "$out/sass" >/dev/null
  printf '%-24s %s | %s\n' "$name" "$(grep -oE 'median [0-9.]+ us per GEMM \([0-9.]+ TFLOP/s\)' "$out/run.log")" \
    "$(grep -oE 'worst.*' "$out/run.log" | grep -oE '[0-9.]+e-?[0-9]+$')"
  echo "    $(cat "$out"/sass/*.sass | grep -o -E '\b(LDG|STS|LDS|LDSM|HMMA|BAR|LDGSTS|UTMALDG)(\.[A-Z0-9_]+)*' | sort | uniq -c | sort -rn | head -8 | tr -s ' ' | tr '\n' ';')"
done
