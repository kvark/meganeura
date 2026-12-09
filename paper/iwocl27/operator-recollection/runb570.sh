#!/bin/bash
# Three fresh processes per cell on the Arc B570 (stock Mesa), product order alternating; two more tuned rounds.
W=${W:?directory holding dev/, work/, cache/ and recollect/}; R=$W/recollect
here=$(cd "$(dirname "$0")" && pwd); mkdir -p $R && cd $R
products="square-1024 llm-ff-up whisper-ff-up unet-ff-up square-2048 square-4096"
for rep in 1 2 3 4 5; do
  order=$products; [ $((rep % 2)) = 0 ] && order=$(echo $products | tr ' ' '\n' | tac | tr '\n' ' ')
  cells="new:untuned new:tuned lib:onednn"; [ $rep -gt 3 ] && cells="new:tuned"
  for s in $order; do
    for c in $cells; do
      printf 'b570\t%s\t%s\t%s\t%s\n' $s $c $rep "$($here/cell.sh b570 ${c%%:*} ${c##*:} $s $rep)" | tee -a cells-b570.tsv
    done
  done
done
echo RUNB570DONE
