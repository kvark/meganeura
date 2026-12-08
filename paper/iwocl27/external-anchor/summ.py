"""Summarize vk_cooperative_matrix_perf logs: best tile per shader and shape.

usage: summ.py LOG [LOG...]   (prints TFLOP/s and the equivalent time per product)
"""
import re, sys, collections, statistics
rows = collections.defaultdict(list)
for path in sys.argv[1:]:
    shader = props = dim = None
    best = {}
    for l in open(path):
        if l.startswith('dim='): dim = int(l.split()[0][4:])
        elif l.startswith('shader:'): shader = l.strip().split('/')[-1][:-4]
        elif l.startswith('cooperativeMatrixProps'): props = l.split('=')[1].split()[0]
        elif l.startswith('TILE_M'):
            m = re.search(r'([0-9.]+) TFlops', l)
            if not m: continue
            v = float(m.group(1)); cfg = ' '.join(l.split()[:5])
            k = (dim, shader, props)
            if k not in best or v > best[k][0]: best[k] = (v, cfg)
    for k, v in best.items(): rows[k].append(v)
for (dim, shader, props), vs in rows.items():
    med = statistics.median(v for v, _ in vs)
    us = 2 * dim**3 / med / 1e6
    cfgs = collections.Counter(c for _, c in vs).most_common(1)[0][0]
    print(f'{dim:5d} {shader:20s} {props:9s} {med:7.1f} TFLOP/s {us:9.1f} us  n={len(vs)} [{min(v for v,_ in vs):.1f}-{max(v for v,_ in vs):.1f}]  {cfgs}')
