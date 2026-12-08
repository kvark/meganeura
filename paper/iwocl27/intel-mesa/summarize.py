"""Median of three fresh-process timings per product, driver arm and kernel form.

Reads the compact result files next to this script (one JSON line per process:
label, per-process median `gpu_us`, its 30 samples and the dispatched kernel, or
`failed` with the error). Usage: python3 summarize.py [results|results-align|results-revert]
"""
import collections
import json
import pathlib
import statistics
import sys

SHAPES = ["square-1024", "llm-ff-up", "unet-ff-up", "whisper-ff-up"]
ARMS = {
    "results": ["26.0.3-brw", "26.0.3-brw-block2d", "26.3.1-brw", "26.3.1-brw-block2d", "26.3.1-jay"],
    "results-align": ["26.0.3-brw-block2d", "26.3.1-brw", "26.3.1-brw-align", "26.3.1-brw-block2d",
                      "26.3.1-brw-block2d-align"],
    "results-revert": None,
}

name = sys.argv[1] if len(sys.argv) > 1 else "results"
here = pathlib.Path(__file__).resolve().parent
times = collections.defaultdict(list)
for line in (here / f"{name}.jsonl").read_text().splitlines():
    row = json.loads(line)
    _, rest = row["label"].split("-", 1)
    shape = next(s for s in SHAPES if rest.startswith(s + "-"))
    arm, mode = rest[len(shape) + 1:].rsplit("-", 1)
    if "gpu_us" in row:
        times[shape, arm, mode].append(row["gpu_us"])
arms = ARMS[name] or sorted({arm for _, arm, _ in times})
for shape in SHAPES:
    print(shape)
    for mode in ["generic", "specialized"]:
        cells = []
        for arm in arms:
            v = times.get((shape, arm, mode))
            cells.append(f"{statistics.median(v):7.2f} [{min(v):.1f}..{max(v):.1f}]" if v else f"{'failed':>20}")
        print(f"  {mode:12}" + " | ".join(cells))
print("columns:", " | ".join(arms))
