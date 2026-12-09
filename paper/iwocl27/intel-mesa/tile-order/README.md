# Arc B570: tile order of large products

Evidence for the paragraph in Section 5 that explains why the distance to
oneDNN grows with the product's size. Collected on 2026-12-09 on the Arc B570
with the distribution's Mesa 26.0.3, F16 operands and F32 output, at the
Meganeura revision the paper pins (`c6b236c0`).

## What was measured

`sweep1.tsv` times nine shapes (`shapes.txt`, columns M K N) with three kernels
on their ordinary row-major dispatch grids: the specialized typed kernel
(`typed`), the workgroup kernel the tuner selects at 4096³
(`wg-32,64,32,128,0,2`), and oneDNN through PyTorch XPU (`onednn`). Three fresh
processes per cell, shape order alternating (`sweep1.sh`).

`order1.tsv` is the exploration at 4096³, one process per cell. Its third
column is the `ARCGAP_ORDER` setting: `gx,bx,by` computes a blocked order with
division and remainder on the two-dimensional grid, `z,blocks_x,bx,by` takes
the block index from the grid's third coordinate, `none` is the unchanged
kernel. `128,128,16` and `z,1,128,128` are identity mappings, which price the
index arithmetic alone.

`order2.tsv` is the confirmation: the typed kernel on its row-major grid
(`none`) against one blocked grid per shape (`blocked`), three fresh processes
each in alternating order (`order2.sh`). The blocks are four tile rows by 32
tile columns, and two by 32 at 4096³.

`order-5070.tsv` repeats the question on the RTX 5070 (driver 595.112) with the
kernel its tuner selects at 4096³ (`wg-64,64,32,64,0,0`), one process per
cell, using the two-dimensional form. The last column confirms that the
generator applied the switch.

`python3 summarize.py` prints every median the paper quotes.

## The experiment's code

The blocked grids are an experiment and are not part of any Meganeura
revision. `engine-experiment.patch` applies to `c6b236c0` and adds the
`ARCGAP_ORDER` switch to the typed kernel (`src/codegen/cooperative.rs`) and
the two-dimensional form to the workgroup-scope and subgroup-tiled kernels
(`src/codegen/workgroup.rs`). `probe-experiment.patch` applies to
`../../operator-recollection/iwocl_probe.rs` and adds `GAP_GRID=x,y,z`, which
replaces the typed dispatch's grid by one of equal size. `cell.sh` runs one
process; `PROBE_BIN` selects the patched probe and `PROBE_ENV` passes the two
switches.

With the `z` form the kernel computes

    row = ((group.z % blocks_x) * bx + group.x) * 32
    col = ((group.z / blocks_x) * by + group.y) * 32

and every other use of `group.z` becomes zero, so the product must not be
split along K.

## Findings

- On a row-major grid the first coordinate is the tile row and the GPU
  advances it fastest, so each column of tiles reads all of A. The four shapes
  with A of 18 or 32 MiB run at about 7 TFLOP/s with the typed kernel whatever
  the size of B. The five with A of at most 8 MiB run at 14–23 TFLOP/s. oneDNN
  holds 50–55 TFLOP/s on all nine.
- The blocked grid produces the same output bits: `cmp` of the probe's
  `GAP_OUTPUT` files against the row-major run found no difference in any
  blocked cell of `order1.tsv`, `order2.tsv` (all seven shapes) or
  `order-5070.tsv`.
- At 4096³ the typed kernel takes 18.9 ms row-major and 7.6 ms blocked; the
  tuner's selection takes 14.6 ms and oneDNN 2.56 ms. At 3072³ the blocked
  grid takes 3.3 ms against 8.1. At 2048³, where A is 8 MiB, it is 7% slower
  and at 1024³ it changes nothing.
- Blocks of one to four tile rows by 32 tile columns were the fastest at
  4096³. Blocks of 64 tile columns, which span 16 MiB of B, lose most of the
  gain.
- Computing the block order with division and remainder on a two-dimensional
  grid costs 20% by itself under Mesa (identity mapping 22.4 ms against 18.7).
  The third-coordinate form has no such cost (19.0 ms).
- On the RTX 5070 the order matters little at 4096³: the row-major grid takes
  2.09–2.11 ms, the identity mapping the same, and five blocked orders
  2.14–2.16 ms, 1–2% slower.

## oneDNN

oneDNN's GEMM driver (`src/gpu/intel/gemm/jit.cpp`, `gen_t::execute`, read on
2026-12-09 at the `main` branch) launches its kernel once per block of the
k, m and n dimensions with block sizes from the selected kernel's catalogue
entry, and `src/gpu/intel/gemm/jit/walk_orders.hpp` implements Hilbert-like
and boustrophedon walks of the output. We did not determine which of these
the B570's F16 kernel uses at these sizes.
