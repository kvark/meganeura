# RTX 5070 unused shared-memory reservation

The same compiled small-memory winner ran twice per shape and process. Only the requested bytes per block changed. Both launches set the same maximum shared-memory carveout preference. Six fresh processes alternated condition order, each validating the full result against a float64 CPU reference. Times are medians over process medians. Resident blocks per SM are CUDA occupancy limits. Buffers are reused and timing uses CUDA graph replay.

| M × K × N | Reservation (KiB) | Blocks/SM | Original µs | Padded µs | Paired time ratio |
|---|---|---|---:|---:|---:|
| 1024x1024x1024 | 12 → 72 | 7 → 1 | 36.59 | 56.77 | 1.55× |
| 1500x384x1536 | 16 → 64 | 5 → 1 | 28.98 | 38.99 | 1.35× |
| 512x576x1536 | 32 → 96 | 3 → 1 | 15.71 | 19.92 | 1.27× |
| 64x256x1024 | 18 → 64 | 5 → 1 | 2.04 | 2.04 | 1.00× |

The unused allocation constrains block residency and can affect the cache partition. This measures the combined effect of that reservation. A kernel that puts those bytes to use can recover performance through more reuse or a deeper pipeline.
