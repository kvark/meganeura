"""Print the medians quoted in Section 5 from sweep1.tsv and order2.tsv.
usage: python3 summarize.py   (in this directory)"""
import collections, statistics

dims = {}
for line in open('shapes.txt'):
    f = line.split()
    if f and f[0] == 'gemm':
        dims[f[1]] = tuple(int(x) for x in f[2:5])  # M K N

sweep = collections.defaultdict(list)
for line in open('sweep1.tsv'):
    shape, kernel, rep, us, _ = line.rstrip('\n').split('\t')
    sweep[(shape, kernel)].append(float(us))
order = collections.defaultdict(list)
for line in open('order2.tsv'):
    shape, arm, rep, us, _ = line.rstrip('\n').split('\t')
    order[(shape, arm)].append(float(us))

med = statistics.median
print('Row-major grids, three fresh processes each (us, TFLOP/s); A and B in MiB')
for shape, (m, k, n) in dims.items():
    flops = 2.0 * m * k * n
    typed, wg, one = (med(sweep[(shape, key)]) for key in ('typed', 'wg-32,64,32,128,0,2', 'onednn'))
    print('  %-7s %4dx%4dx%4d  A %4.0f  B %4.0f   typed %8.1f (%4.1f)   workgroup %8.1f (%4.1f)   oneDNN %7.1f (%4.1f)   best/oneDNN %.2f'
          % (shape, m, k, n, m * k * 2 / 2**20, k * n * 2 / 2**20, typed, flops / typed / 1e6, wg, flops / wg / 1e6,
             one, flops / one / 1e6, min(typed, wg) / one))
print('Typed kernel, row-major against blocked grid, three fresh processes each')
for shape, (m, k, n) in dims.items():
    if (shape, 'none') not in order:
        continue
    flops = 2.0 * m * k * n
    a, b, one = med(order[(shape, 'none')]), med(order[(shape, 'blocked')]), med(sweep[(shape, 'onednn')])
    print('  %-7s row-major %8.1f (%4.1f, %.2fx oneDNN)   blocked %8.1f (%4.1f, %.2fx)   blocked/row-major %.3f'
          % (shape, a, flops / a / 1e6, a / one, b, flops / b / 1e6, b / one, b / a))
