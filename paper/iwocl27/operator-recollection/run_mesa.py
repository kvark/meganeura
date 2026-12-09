"""Time F16 products on the Arc B570 under self-built Mesa 26.0.3 and 26.3.1 with and
without the block-read (+B) and alignment (+A) patches: generic, specialized and tuned
kernels of one Meganeura revision. One fresh process per measurement, three repeats in
alternating order. usage: run_mesa.py PROBE ICD_DIR SHAPES_FILE OUT_DIR
"""
import json, os, re, subprocess, sys
from pathlib import Path

probe, icds, shapes_file, out = (Path(a) for a in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
ARMS = {  # name: (icd, INTEL_DEBUG)
    "26.0.3": ("icd-26.0.3-stock.json", None),
    "26.0.3+B": ("icd-26.0.3-block2d.json", None),
    "26.3.1": ("icd-26.3.1-stock.json", "no-jay"),
    "26.3.1+A": ("icd-26.3.1-align.json", "no-jay"),
    "26.3.1+B": ("icd-26.3.1-block2d.json", "no-jay"),
    "26.3.1+A+B": ("icd-26.3.1-block2d-align.json", "no-jay"),
    "26.3.1-jay": ("icd-26.3.1-stock.json", None),
}
SHAPES = ["square-1024", "llm-ff-up", "unet-ff-up", "whisper-ff-up"]
MODES = ["generic", "specialized", "tuned"]


def kernel(dispatches):
    d = str(dispatches)
    s = re.search(r"rows: (\d+), columns: (\d+), k_stage: (\d+), threads: (\d+), stage_operands: (\w+), "
                  r"subgroup_rows: (\d+), prefetch: (\w+)", d)
    if s:
        rows, cols, k, th, st, sg, pf = s.groups()
        return "wg %sx%s k%s t%s %s%s" % (rows, cols, k, th, ("sg" + sg) if sg != "0" else
                                           ("staged" if st == "true" else "direct"), " pf" if pf == "true" else "")
    name = re.search(r"(CooperativeWorkgroup|CooperativeTyped|CooperativeTiled|Cooperative|Default)", d)
    t = re.search(r"specialize: (\w+)", d)
    return (name.group(1) if name else "?") + ((" specialize=" + t.group(1)) if t else "")


runs = [(a, m) for a in ARMS for m in MODES if a != "26.3.1-jay" or m == "generic"]
tsv = open(out / "mesa.tsv", "a")
for repeat in range(3):
    for shape in SHAPES:
        order = runs if repeat % 2 == 0 else list(reversed(runs))
        for arm, mode in order:
            if arm == "26.3.1-jay" and repeat:
                continue
            label = f"{repeat}-{shape}-{arm}-{mode}"
            if (out / f"{label}.json").exists():
                continue
            icd, debug = ARMS[arm]
            env = dict(os.environ, VK_DRIVER_FILES=str(icds / icd), MEGANEURA_DEVICE_ID="57868",
                       MEGANEURA_GPU_TIMING="1", MEGANEURA_COOP_F16="1", MESA_SHADER_CACHE_DISABLE="1",
                       GAP_OUTPUT=str(out / f"{label}.f32"))
            if debug:
                env["INTEL_DEBUG"] = debug
            if mode == "specialized":
                env["GAP_STATIC_DIMENSIONS"] = "1"
            if mode == "tuned":
                env["GAP_TUNE_SECONDS"] = "15"
                env["GAP_TUNE_REPORT"] = str(out / f"{label}.report.json")
            try:
                p = subprocess.run([str(probe), shape, "f16", str(shapes_file)], env=env, capture_output=True,
                                   text=True, timeout=240)
            except subprocess.TimeoutExpired:
                print(label, "TIMEOUT", flush=True)
                tsv.write("\t".join([shape, arm, mode, str(repeat), "TIMEOUT", ""]) + "\n"); tsv.flush()
                continue
            (out / f"{label}.stderr").write_text(p.stderr)
            (out / f"{label}.f32").unlink(missing_ok=True)
            if p.returncode:
                last = (p.stderr.strip().splitlines() or [""])[-1][:160]
                print(label, "FAILED", p.returncode, last, flush=True)
                tsv.write("\t".join([shape, arm, mode, str(repeat), "FAILED", last]) + "\n"); tsv.flush()
                continue
            r = json.loads(p.stdout.splitlines()[-1])
            (out / f"{label}.json").write_text(json.dumps(r, indent=2))
            us = "%.2f" % (r["gpu_ms"] * 1000)
            print(label, us, kernel(r.get("dispatches")), flush=True)
            tsv.write("\t".join([shape, arm, mode, str(repeat), us, kernel(r.get("dispatches"))]) + "\n"); tsv.flush()
print("MESADONE", flush=True)
