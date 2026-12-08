"""Collect the study's logs into three tab-separated tables.

usage: collect.py STUDY_DIR OUT_DIR
"""
import json, pathlib, re, sys
study, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])

# 1. The public benchmark: every half-precision and bfloat16 tile of every run.
rows = ["gpu\trun\tdim\trepeat\tc_operand\tshader\tcoop_shape\ttile_m\ttile_n\ttile_k\tb_col_major\tworkgroup\ttflops"]
runs = [("rtx5070", f"nv-shmem-{d}-noc-{i}", "off") for d in (1024, 4096) for i in (1, 2, 3)]
runs += [("rtx5070", f"nv-perf-{d}", "on") for d in (1024, 4096)] + [("b570", "b570-perf-1024", "off")]
for gpu, run, c in runs:
    shader = shape = dim = repeat = None
    for l in (study / "out" / run / "log.txt").read_text().splitlines():
        if l.startswith("dim="):
            dim, repeat = (int(x.split("=")[1]) for x in l.split()[:2])
        elif l.startswith("shader:"):
            shader = l.split("/")[-1][:-4]
        elif l.startswith("cooperativeMatrixProps"):
            shape = l.split("=")[1].split()[0]
        elif l.startswith("TILE_M") and ("fp16" in shader or "bf16" in shader) and "e4m3" not in shader and "e5m2" not in shader:
            m = re.match(r"TILE_M=(\d+) TILE_N=(\d+), TILE_K=(\d+) BColMajor=(\d) workgroupSize=(\d+).*?([0-9.]+) TFlops", l)
            if m:
                rows.append("\t".join([gpu, run, str(dim), str(repeat), c, shader, shape, *m.groups()[:5], f"{float(m.group(6)):.3f}"]))
(out / "benchmark.tsv").write_text("\n".join(rows) + "\n")

# 2. The load variants: time, error and the instructions of interest.
rows = ["product\tvariant\tus\ttflops\tworst_rel_error\tinstructions"]
pat = re.compile(r"\b(LDGSTS|LDSM|LDG|STG|STS|LDS|HMMA|BAR|UTMALDG|UBLKCP|USETMAXREG)\b(\.[A-Z0-9_]+)*")
for d in sorted((study / "typed-loads/out").glob("*/*")):
    log = (d / "run.log").read_text()
    m = re.search(r"median ([0-9.]+) us per GEMM \(([0-9.]+) TFLOP/s\)", log)
    if not m:
        continue
    err = re.findall(r"worst.*?([0-9.]+e-?[0-9]+)\s*$", log, re.M)
    counts = {}
    for f in sorted((d / "sass").glob("*.sass")):
        for x in pat.finditer(f.read_text()):
            counts[x.group(0)] = counts.get(x.group(0), 0) + 1
    ins = "; ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    rows.append("\t".join([d.parent.name, d.name, m.group(1), m.group(2), err[-1] if err else "", ins]))
(out / "load-variants.tsv").write_text("\n".join(rows) + "\n")

# 3. Our own kernel through the operator probe.
rows = ["run\tus\ttflops\tdispatch"]
for d in sorted((study / "out/ours").glob("*")):
    try:
        r = json.loads((d / "result.json").read_text().splitlines()[-1])
    except Exception:
        continue
    n = 4096 if "4096" in d.name else 2048 if "2048" in d.name else 1024
    us = r["gpu_ms"] * 1000
    rows.append("\t".join([d.name, f"{us:.2f}", f"{2 * n**3 / us / 1e6:.1f}", str(r.get("dispatches"))[2:-2]]))
(out / "ours.tsv").write_text("\n".join(rows) + "\n")
