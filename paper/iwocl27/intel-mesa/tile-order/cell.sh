#!/bin/bash
# cell.sh KERNEL SHAPE REP: one fresh process on the Arc B570 (DEVICE=12036 for the RTX 5070); prints "us<TAB>grid kernel".
here=$(cd "$(dirname "$0")" && pwd); W=$HOME/studies/coop-stride-20261208; kernel=$1; shape=$2; rep=$3
o=$here/out/$shape/$kernel${TAG:+-$TAG}-$rep; mkdir -p $o
if [ $kernel = onednn ]; then
  EXTRA_SHAPES=$here/shapes.txt timeout 300 /x/Code/inferena/.venv-intel/bin/python $here/torch_probe.py --device xpu --shape $shape --dtype f16 --mode baseline > $o/result.json 2> $o/stderr.txt
  python3 -I -c 'import json,sys
try:
    r=json.loads(open(sys.argv[1]).read().splitlines()[-1]); print("%.2f\toneDNN err=%.1e" % (r["gpu_ms"]*1000, r["relative_rms"]))
except Exception as e: print("FAIL\t" + open(sys.argv[2]).read()[-150:].replace(chr(10)," "))' $o/result.json $o/stderr.txt; exit
fi
extra=()
case $kernel in
  typed) extra+=(GAP_STATIC_DIMENSIONS=1);;
  typed-generic) ;;
  wg-*) extra+=(GAP_WORKGROUP_TILE=${kernel#wg-});;
  *) exit 2;;
esac
env "${extra[@]}" ${PROBE_ENV:-} MEGANEURA_DEVICE_ID=${DEVICE:-57868} MEGANEURA_GPU_TIMING=1 MEGANEURA_COOP_F16=1 GAP_OUTPUT=$o/output.f32 \
  MESA_SHADER_CACHE_DIR=$W/cache/b570-new timeout 300 ${PROBE_BIN:-$W/work/target/release/examples/iwocl_probe} $shape f16 $here/shapes.txt > $o/result.json 2> $o/stderr.txt
python3 -I - $o <<'PY'
import json, sys, re
o = sys.argv[1]
try:
    r = json.loads(open(o + '/result.json').read().splitlines()[-1])
except Exception:
    print('FAIL\t' + open(o + '/stderr.txt').read()[-200:].replace('\n', ' ')); sys.exit()
d = str(r.get('dispatches'))
g = re.search(r'\[(\d+), (\d+), (\d+)\]', d)
kern = re.search(r'(CooperativeWorkgroup|CooperativeTyped|CooperativeTiled|Cooperative|Default)', d)
s = re.search(r'rows: (\d+), columns: (\d+), k_stage: (\d+), threads: (\d+), stage_operands: (\w+), subgroup_rows: (\d+)', d)
t = re.search(r'specialize: (\w+)', d)
name = kern.group(1) if kern else '?'
if s: name = 'wg %sx%s k%s t%s st=%s sg%s' % s.groups()
elif t: name += ' specialize=' + t.group(1)
print('%.2f\t%s %s' % (r['gpu_ms'] * 1000, g.group(0) if g else '?', name))
PY
