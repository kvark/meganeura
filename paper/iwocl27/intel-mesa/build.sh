#!/bin/bash
# Build Mesa 26.3.1's Intel Vulkan driver stock, then with the cooperative
# block-read patch, copying each libvulkan_intel.so into lib/.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
E="python3 -I /x/Code/inferena-results/matrix-loads-20261116/mesa_env.py"
M=/x/Code/mesa-26.3
cd $M
git checkout -q --detach mesa-26.3.1
git log --oneline -1
[ -d build ] || $E meson setup build -Dbuildtype=release '-Dplatforms=[]' '-Dgallium-drivers=[]' \
  -Dvulkan-drivers=intel -Dopengl=false -Degl=disabled -Dgbm=disabled -Dglx=disabled -Dllvm=enabled \
  -Dshared-llvm=enabled -Dmesa-clc=enabled -Dprecomp-compiler=enabled -Db_lto=false -Db_ndebug=false
$E ninja -C build src/intel/vulkan/libvulkan_intel.so
cp build/src/intel/vulkan/libvulkan_intel.so $S/lib/libvulkan_intel-26.3.1-stock.so
git checkout -q perf/cmat-block-loads-26.3
git log --oneline -1
$E ninja -C build src/intel/vulkan/libvulkan_intel.so
cp build/src/intel/vulkan/libvulkan_intel.so $S/lib/libvulkan_intel-26.3.1-block2d.so
for v in stock block2d; do
  printf '{"file_format_version": "1.0.0", "ICD": {"library_path": "%s", "api_version": "1.4.0"}}\n' "$S/lib/libvulkan_intel-26.3.1-$v.so" > $S/icd-26.3.1-$v.json
done
echo built
