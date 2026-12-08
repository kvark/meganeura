"""Time F16 GEMMs on the B570 under Mesa 26.0.3 and 26.3.1, BRW and Jay, with and
without the cooperative block-read patch, generic and shape-specialized.

Uses the Nov 17 probe binary (Meganeura at PR #350's head), so results line up
with the IWOCL abstract's numbers. One fresh process per measurement, three
repeats with alternating order; results in results/<label>.json, failures in
results/<label>.stderr.
"""
import json, os, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
old = Path("/x/Code/inferena-results/matrix-loads-20261116")
probe = old / "optional-loads" / "optional-probe"
shapes_file = old / "extra-shapes.txt"
out = here / "results-align"
out.mkdir(exist_ok=True)

ARMS = {  # name: (icd, INTEL_DEBUG)
    "26.0.3-brw-block2d": ("icd-26.0.3-block2d.json", None),
    "26.3.1-brw": ("icd-26.3.1-stock.json", "no-jay"),
    "26.3.1-brw-align": ("icd-26.3.1-align.json", "no-jay"),
    "26.3.1-brw-block2d": ("icd-26.3.1-block2d.json", "no-jay"),
    "26.3.1-brw-block2d-align": ("icd-26.3.1-block2d-align.json", "no-jay"),
}
SHAPES = ["square-1024", "llm-ff-up", "unet-ff-up", "whisper-ff-up"]
MODES = ["generic", "specialized"]

runs = [(a, m) for a in ARMS for m in MODES]
for repeat in range(3):
    for shape in SHAPES:
        order = runs if repeat % 2 == 0 else list(reversed(runs))
        for arm, mode in order:
            label = f"{repeat}-{shape}-{arm}-{mode}"
            if (out / f"{label}.json").exists():
                continue
            icd, debug = ARMS[arm]
            env = dict(os.environ, VK_DRIVER_FILES=str(here / icd), MEGANEURA_DEVICE_ID="57868",
                       MEGANEURA_GPU_TIMING="1", MEGANEURA_COOP_F16="1", MESA_SHADER_CACHE_DISABLE="1",
                       GAP_OUTPUT=str(out / f"{label}.f32"))
            if debug:
                env["INTEL_DEBUG"] = debug
            if mode == "specialized":
                env["GAP_STATIC_DIMENSIONS"] = "1"
            p = subprocess.run([str(probe), shape, "f16", str(shapes_file)], env=env, capture_output=True, text=True,
                               timeout=180)
            (out / f"{label}.stderr").write_text(p.stderr)
            if p.returncode:
                print(label, "FAILED", p.returncode, p.stderr.strip().splitlines()[-1:] if p.stderr else "", flush=True)
                continue
            r = json.loads(p.stdout.splitlines()[-1])
            (out / f"{label}.json").write_text(json.dumps(r, indent=2))
            print(label, round(r["gpu_ms"] * 1000, 2), r["dispatches"], flush=True)
