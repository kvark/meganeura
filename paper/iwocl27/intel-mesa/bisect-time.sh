#!/bin/bash
# git bisect run predicate on time: the generic square F16 product takes about
# 111 us on 26.0.3 BRW, 132 at 5134104c9cf and 148 on 26.3.1 BRW. LOW and HIGH
# (default 120 and 125) bound the step being searched: good below LOW, bad above HIGH,
# skip otherwise or when the build or the probe fails.
S=$(cd "$(dirname "$0")" && pwd)
M=/x/Code/mesa-26.3
E="python3 -I /x/Code/inferena-results/matrix-loads-20261116/mesa_env.py"
rev=$(git -C $M rev-parse --short HEAD)
mkdir -p $S/bisect-time
if ! $E ninja -C $M/build src/intel/vulkan/libvulkan_intel.so > $S/bisect-time/build-$rev.log 2>&1; then
  (cd $M && $E meson setup --reconfigure build) >> $S/bisect-time/build-$rev.log 2>&1
  $E ninja -C $M/build src/intel/vulkan/libvulkan_intel.so >> $S/bisect-time/build-$rev.log 2>&1 || { echo "$rev build failed"; exit 125; }
fi
cp $M/build/src/intel/vulkan/libvulkan_intel.so $S/bisect-time/lib.so
printf '{"file_format_version": "1.0.0", "ICD": {"library_path": "%s", "api_version": "1.4.0"}}\n' "$S/bisect-time/lib.so" > $S/bisect-time/icd.json
VK_DRIVER_FILES=$S/bisect-time/icd.json MEGANEURA_DEVICE_ID=57868 MEGANEURA_GPU_TIMING=1 MEGANEURA_COOP_F16=1 \
  MESA_SHADER_CACHE_DISABLE=1 INTEL_DEBUG=no-jay \
  /x/Code/inferena-results/matrix-loads-20261116/optional-loads/optional-probe square-1024 f16 \
  /x/Code/inferena-results/matrix-loads-20261116/extra-shapes.txt > $S/bisect-time/out-$rev.json 2> $S/bisect-time/err-$rev.txt \
  || { echo "$rev probe failed"; exit 125; }
python3 -I - $S/bisect-time/out-$rev.json $rev <<'PY'
import json, sys
us = json.loads(open(sys.argv[1]).read().splitlines()[-1])["gpu_ms"] * 1000
print(sys.argv[2], "square generic us", round(us, 2))
import os
low, high = float(os.environ.get("LOW", 120)), float(os.environ.get("HIGH", 125))
sys.exit(0 if us < low else 1 if us > high else 125)
PY
