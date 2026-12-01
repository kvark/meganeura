#!/bin/bash
# Equal-tile and equal-stage controls: 128x256 with ordinary loads, cp.async and
# 2-stage TMA, plus 2-stage TMA at 128x128. Same protocol as run.sh; results2/.
set -u
cd "$(dirname "$0")"; mkdir -p results2
list="sync-256 sync-d2-256 cpasync-256 tma-256 tma-256-s2 ws sync sync-d2 tma tma-s2"
for shape in "1024 1024 1024" "1536 1536 1536" "4096 4096 4096" "3072 4096 4096"; do
  set -- $shape; tag=${1}x${2}x${3}
  for rep in 0 1 2; do
    order=$list; [ $((rep % 2)) -eq 1 ] && order=$(echo $list | tr ' ' '\n' | tac | tr '\n' ' ')
    ./twins $shape $order > results2/$tag-$rep.jsonl 2> results2/$tag-$rep.err || echo "$tag rep $rep failed"
  done
done
echo done
