"""Median over fresh processes of each variant's per-process median, per shape,
with the min..max across processes, registers, local memory, and the worst
error relative to cuBLAS with the number of processes whose output differed.

usage: python3 summarize.py [results|results2]
"""
import collections, json, pathlib, statistics, sys

here = pathlib.Path(__file__).resolve().parent
rows = collections.defaultdict(list)
errs = collections.defaultdict(list)
meta = {}
for f in sorted((here / (sys.argv[1] if len(sys.argv) > 1 else "results")).glob("*.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if "us" not in r:
            continue
        key = (f"{r['M']}x{r['N']}x{r['K']}", r["variant"])
        rows[key].append(r["us"])
        errs[key].append(r["max_abs_err_rel"])
        meta[key] = r
for shape in dict.fromkeys(k[0] for k in rows):
    print(f"\n{shape}")
    for (s, v), us in rows.items():
        if s != shape:
            continue
        m, e = meta[(s, v)], errs[(s, v)]
        bad = sum(x != 0 for x in e)
        print(f"  {v:14} {statistics.median(us):10.2f} us [{min(us):.2f}..{max(us):.2f}] n={len(us)}  "
              f"{m['tflops']:5.1f} TF  regs {m['regs']:3} local {m['local_bytes']:5}  "
              f"err {max(e):.1e} ({bad}/{len(e)} differ)")
