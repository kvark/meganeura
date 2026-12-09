#!/bin/bash
# Row-major grid against a blocked grid, three fresh processes per cell, order alternating.
cd $(dirname "$0")
cells="sq1024:8,4,32:4,32,8 sq2048:16,4,32:4,32,32 sq3072:24,4,32:4,32,72 sq4096:64,2,32:2,32,256 n1024:32,4,32:4,32,32 m1024:8,4,32:4,32,32 k1024:32,4,32:4,32,128"
for rep in 11 12 13; do
  order=$cells; [ $((rep % 2)) = 0 ] && order=$(echo $cells | tr ' ' '\n' | tac | tr '\n' ' ')
  for c in $order; do
    IFS=: read shape spec grid <<< "$c"
    arms="none blocked"; [ $((rep % 2)) = 0 ] && arms="blocked none"
    for arm in $arms; do
      if [ $arm = none ]; then r=$(TAG=o-none ./cell.sh typed $shape $rep); else r=$(TAG=z-$spec PROBE_ENV="ARCGAP_ORDER=z,$spec GAP_GRID=$grid" ./cell.sh typed $shape $rep); fi
      printf '%s\t%s\t%s\t%s\n' $shape $arm $rep "$r" | tee -a order2.tsv
    done
  done
done
