#!/bin/bash
# Three fresh processes per cell on the RTX 5070, product order alternating; then the load-variant shaders.
W=${W:?directory holding dev/, work/, cache/ and recollect/}; R=$W/recollect
here=$(cd "$(dirname "$0")" && pwd); mkdir -p $R && cd $R
products="square-1024 llm-ff-up whisper-ff-up unet-ff-up square-2048 square-4096"
cells="new:untuned new:tuned base:tuned new:direct base:direct new:staged lib:cublas lib:cublas-f32out"
for rep in 1 2 3; do
  order=$products; [ $((rep % 2)) = 0 ] && order=$(echo $products | tr ' ' '\n' | tac | tr '\n' ' ')
  for s in $order; do
    for c in $cells; do
      printf '5070\t%s\t%s\t%s\t%s\n' $s $c $rep "$($here/cell.sh 5070 ${c%%:*} ${c##*:} $s $rep)" | tee -a cells-5070.tsv
    done
  done
done
echo "== variants"
for rep in 1 2 3; do
  REP=$rep ONLY='@(wg-tensor-f16|wg-tensor-f16-static|wg-strided-f16|wg-strided-f16-loop-const|wg-strided-f16-stride-const|wg-strided-f16-static|wg64-strided-f16-static|sg-strided-f16|sg-strided-f16-static)' bash -O extglob $here/../external-anchor/run.sh 1024 1024 1024 | sed "s/^/1024 $rep /"
  REP=$rep ONLY='@(wg-tensor-f16|wg-tensor-f16-static|wg-strided-f16-static|wg64-strided-f16-static)' bash -O extglob $here/../external-anchor/run.sh 4096 4096 4096 | sed "s/^/4096 $rep /"
done
echo RUN5070DONE
