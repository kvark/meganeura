#!/bin/bash
# A/B of the TMA destination form: twins.cu as is (.shared::cta) against the
# same source with .shared::cluster, three fresh processes each in alternating
# order; JSON lines with a "form" field to results-form.jsonl.
set -eu
cd "$(dirname "$0")"
CUDA=${CUDA:-/usr/local/cuda-13.1}
sed 's/bulk\.tensor\.2d\.shared::cta\.global/bulk.tensor.2d.shared::cluster.global/' twins.cu > twins_cluster.cu
grep -q 'bulk.tensor.2d.shared::cta' twins_cluster.cu && { echo "substitution incomplete"; exit 1; }
"$CUDA/bin/nvcc" -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a \
  -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_XOPEN_SOURCE=700 \
  twins_cluster.cu -o twins_cluster -lcublas -L"$CUDA/lib64/stubs" -lcuda 2>&1 | grep -E 'error|C7506' || true
: > results-form.jsonl
for shape in "1024 1024 1024" "4096 4096 4096"; do
  for rep in 0 1 2; do
    order="twins_cluster:cluster twins:cta"; [ $((rep % 2)) -eq 1 ] && order="twins:cta twins_cluster:cluster"
    for entry in $order; do
      ./${entry%%:*} $shape tma tma-s2 tma-256 ws 2>/dev/null | sed "s/^{/{\"form\":\"${entry##*:}\",/" >> results-form.jsonl
    done
  done
done
python3 -I - results-form.jsonl <<'EOF'
import collections, json, statistics, sys
d = collections.defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    d[(r["M"], r["variant"], r["form"])].append(r["us"])
for m, v in sorted({k[:2] for k in d}):
    a, b = statistics.median(d[(m, v, "cluster")]), statistics.median(d[(m, v, "cta")])
    print(f"{m} {v:8} cluster {a:9.2f}  cta {b:9.2f}  {100 * (b / a - 1):+.1f}%")
EOF
