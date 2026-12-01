#!/bin/bash
# Main comparison: three fresh processes per shape, alternating variant order;
# JSON lines to results/. Build first with build.sh.
set -u
cd "$(dirname "$0")"; mkdir -p results
base="cublas sync sync-d2 sync-d2-256 cpasync tma tma-s2 tma-256 tma-256-s2 ws ws-realloc tma-192 ws192 ws192-realloc"
for shape in "1024 1024 1024" "1536 1536 1536" "4096 4096 4096" "3072 4096 4096"; do
  set -- $shape; tag=${1}x${2}x${3}
  list="$base"; [ "$1" -le 1536 ] && list="$list tma-mc"
  for rep in 0 1 2; do
    order=$list; [ $((rep % 2)) -eq 1 ] && order=$(echo $list | tr ' ' '\n' | tac | tr '\n' ' ')
    ./twins $shape $order > results/$tag-$rep.jsonl 2> results/$tag-$rep.err || echo "$tag rep $rep failed"
  done
done
echo done
