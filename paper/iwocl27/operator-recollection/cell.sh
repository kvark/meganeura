#!/bin/bash
# cell.sh GPU ARM MODE SHAPE REP: one fresh process; prints "us<TAB>kernel". GPU: 5070 or b570.
# MODE: untuned | tuned | direct | staged (forced 128x64, K 32 workgroup tile) | cublas | cublas-f32out | onednn
W=${W:?directory holding dev/, work/, cache/ and recollect/}; here=$(cd "$(dirname "$0")" && pwd); gpu=$1; arm=$2; mode=$3; shape=$4; rep=$5
case $gpu in 5070) id=12036;; b570) id=57868;; *) exit 2;; esac
o=$W/recollect/out/$gpu/$shape/$arm-$mode-$rep; mkdir -p $o $W/cache/$gpu-$arm
case $mode in
  cublas|cublas-f32out|onednn)
    py=${TORCH_CUDA_PYTHON:?python with PyTorch CUDA}; dev=cuda; [ $gpu = b570 ] && { py=${TORCH_XPU_PYTHON:?python with PyTorch XPU}; dev=xpu; }
    m=baseline; [ $mode = cublas-f32out ] && m=f32-output
    timeout 300 $py $here/torch_probe.py --device $dev --shape $shape --dtype f16 --mode $m > $o/result.json 2> $o/stderr.txt
    python3 -I -c 'import json,sys
try:
    r=json.loads(open(sys.argv[1]).read().splitlines()[-1]); print("%.2f\t%s err=%.1e" % (r["gpu_ms"]*1000, r["gpu"], r["relative_rms"]))
except Exception as e: print("FAIL\t" + open(sys.argv[2]).read()[-150:].replace(chr(10)," "))' $o/result.json $o/stderr.txt; exit;;
esac
case $arm in base) bin=$W/dev/target/release/examples/iwocl_probe;; new) bin=$W/work/target/release/examples/iwocl_probe;; *) exit 2;; esac
extra=()
case $mode in
  untuned) ;;
  tuned) extra+=(GAP_TUNE_SECONDS=15 GAP_TUNE_REPORT=$o/report.json); [ $shape = square-4096 ] && extra+=(GAP_TUNE_SCRATCH_MB=1024);;
  direct) extra+=(GAP_WORKGROUP_TILE=128,64,32,128,0);;
  staged) extra+=(GAP_WORKGROUP_TILE=128,64,32,128,1);;
  *) exit 2;;
esac
env "${extra[@]}" MEGANEURA_DEVICE_ID=$id MEGANEURA_GPU_TIMING=1 MEGANEURA_COOP_F16=1 GAP_OUTPUT=$o/output.f32 \
  __GL_SHADER_DISK_CACHE_PATH=$W/cache/$gpu-$arm __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1 MESA_SHADER_CACHE_DIR=$W/cache/$gpu-$arm \
  timeout 300 $bin $shape f16 $here/extra-shapes.txt > $o/result.json 2> $o/stderr.txt
python3 -I - $o <<'PY'
import json, sys, re
o = sys.argv[1]
try:
    r = json.loads(open(o + '/result.json').read().splitlines()[-1])
except Exception:
    print('FAIL\t' + open(o + '/stderr.txt').read()[-150:].replace('\n', ' ')); sys.exit()
d = str(r.get('dispatches'))
kern = re.search(r'(CooperativeWorkgroup|CooperativeTyped|CooperativeTiled|Cooperative|Default)', d)
s = re.search(r'rows: (\d+), columns: (\d+), k_stage: (\d+), threads: (\d+), stage_operands: (\w+), subgroup_rows: (\d+), prefetch: (\w+)', d)
t = re.search(r'specialize: (\w+)', d)
name = kern.group(1) if kern else '?'
if s:
    rows, cols, k, th, st, sg, pf = s.groups()
    name = 'wg %sx%s k%s t%s %s%s' % (rows, cols, k, th, ('sg' + sg) if sg != '0' else ('staged' if st == 'true' else 'direct'), ' pf' if pf == 'true' else '')
elif t:
    name += ' specialize=' + t.group(1)
sp = re.search(r'splits: (\d+)', d)
print('%.2f\t%s x%s' % (r['gpu_ms'] * 1000, name, sp.group(1) if sp else '?'))
PY
