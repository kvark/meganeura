#!/bin/bash
# git bisect run predicate: does BRW load the A cooperative operand of the
# square F16 kernel with 32-bit messages (good, as in 26.0.3) or with 16-bit
# d16u32 messages (bad, as in 26.3.1)? Exit 125 skips unbuildable commits.
S=$(cd "$(dirname "$0")" && pwd)
M=/x/Code/mesa-26.3
E="python3 -I /x/Code/inferena-results/matrix-loads-20261116/mesa_env.py"
rev=$(git -C $M rev-parse --short HEAD)
mkdir -p $S/bisect
if ! $E ninja -C $M/build src/intel/vulkan/libvulkan_intel.so > $S/bisect/build-$rev.log 2>&1; then
  (cd $M && $E meson setup --reconfigure build) >> $S/bisect/build-$rev.log 2>&1
  $E ninja -C $M/build src/intel/vulkan/libvulkan_intel.so >> $S/bisect/build-$rev.log 2>&1 || { echo "$rev build failed"; exit 125; }
fi
cp $M/build/src/intel/vulkan/libvulkan_intel.so $S/bisect/lib.so
printf '{"file_format_version": "1.0.0", "ICD": {"library_path": "%s", "api_version": "1.4.0"}}\n' "$S/bisect/lib.so" > $S/bisect/icd.json
VK_DRIVER_FILES=$S/bisect/icd.json MEGANEURA_DEVICE_ID=57868 MEGANEURA_GPU_TIMING=1 MEGANEURA_COOP_F16=1 \
  MESA_SHADER_CACHE_DISABLE=1 GAP_CHECK_ONLY=1 INTEL_DEBUG=cs,no-jay \
  /x/Code/inferena-results/matrix-loads-20261116/optional-loads/optional-probe square-1024 f16 \
  /x/Code/inferena-results/matrix-loads-20261116/extra-shapes.txt > $S/bisect/isa-$rev.txt 2>&1
python3 -I - $S/bisect/isa-$rev.txt $rev <<'EOF'
import re, sys
text = open(sys.argv[1], errors="replace").read().lower()
blocks = [b for b in re.split(r"\n(?=native code for )", text) if len(re.findall(r"\bdpas", b)) == 4 and "simd32 shader" in b]
if not blocks:
    print(sys.argv[2], "no DPAS kernel found"); sys.exit(125)
b = blocks[0]
d32, d16 = b.count("0x64200500"), b.count("0x64200b00")
print(sys.argv[2], "d32 loads", d32, "d16u32 loads", d16)
# B always takes 16 d16u32 loads; A takes 8 d32 loads when good and 16 d16u32 when bad.
sys.exit(0 if d32 >= 8 else 1 if d32 == 0 and d16 >= 32 else 125)
EOF
