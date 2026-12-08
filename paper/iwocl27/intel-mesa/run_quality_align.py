"""Float64 quality matrix from the Nov 17 study (NN/AT/BT, full/tail, fused add,
half outputs), forced specialized, on the 26.3.1 drivers with the alignment fix."""
import os, subprocess, json
from pathlib import Path
here = Path(__file__).resolve().parent
o = here / "quality-align"
probe = Path("/x/Code/inferena-results/matrix-loads-20261116/optional-loads/optional-clean-probe")
shapes = "/x/Code/inferena-results/matrix-loads-20261116/extra-shapes.txt"
for driver, icd in [("align", "icd-26.3.1-align.json"), ("block2d-align", "icd-26.3.1-block2d-align.json")]:
    cases = [(dt, lay, sh, add, "f32") for dt in ["f16", "bf16"] for lay in ["nn", "at", "bt"] for sh in ["full", "tail"] for add in [False, True]]
    cases += [(dt, lay, "full", True, dt) for dt in ["f16", "bf16"] for lay in ["nn", "at"]]
    for specialize in ["1", None]:
        for dt, lay, sh, add, storage in cases:
            pfx = o / f"quality-{driver}-{'spec' if specialize else 'gen'}-{dt}-{lay}-{sh}-add{add}-{storage}"
            env = dict(os.environ, MEGANEURA_DEVICE_ID="57868", MEGANEURA_GPU_TIMING="1", MEGANEURA_COOP_F16="1",
                       GAP_RANDOM="1", GAP_CHECK_ONLY="1", GAP_LAYOUT=lay, GAP_OUTPUT_STORAGE=storage,
                       GAP_OUTPUT=str(pfx.with_suffix(".f32")), VK_DRIVER_FILES=str(here / icd), INTEL_DEBUG="no-jay",
                       MESA_SHADER_CACHE_DISABLE="1")
            if specialize: env["GAP_STATIC_DIMENSIONS"] = "1"
            if add: env["GAP_ADDEND"] = "1"
            p = subprocess.run([str(probe), sh, dt, shapes], env=env, capture_output=True, text=True, timeout=120)
            pfx.with_suffix(".log").write_text(p.stdout + p.stderr)
            if p.returncode:
                print(pfx.name, "FAILED", p.stderr.strip().splitlines()[-1:], flush=True); continue
            pfx.with_suffix(".json").write_text(json.dumps(json.loads(p.stdout.splitlines()[-1])))
print("ran")
