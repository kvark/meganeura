#!/bin/bash
# Three fresh processes per cell on the Arc B570, shape order alternating.
cd $(dirname "$0"); shapes="sq1024 sq2048 sq3072 sq4096 n1024 m1024 k1024 n512 m512"
for rep in 1 2 3; do
  order=$shapes; [ $((rep % 2)) = 0 ] && order=$(echo $shapes | tr ' ' '\n' | tac | tr '\n' ' ')
  for s in $order; do
    for k in typed wg-32,64,32,128,0,2 onednn; do
      printf '%s\t%s\t%s\t%s\n' $s $k $rep "$(./cell.sh $k $s $rep)" | tee -a sweep1.tsv
    done
  done
done
