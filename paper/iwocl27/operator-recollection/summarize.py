#!/usr/bin/env python3
"""Medians behind Tables 1, 6 and 7 and Section 6, from the TSV files next to this script."""
import collections
import csv
import pathlib
import statistics

here = pathlib.Path(__file__).resolve().parent
PRODUCTS = ["square-1024", "llm-ff-up", "whisper-ff-up", "unet-ff-up", "square-2048", "square-4096"]


def read(name):
    with open(here / name, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def cells():
    times = collections.defaultdict(list)
    kernels = collections.defaultdict(collections.Counter)
    for row in read("cells.tsv"):
        key = (row["gpu"], row["product"], row["arm"] + ":" + row["cell"])
        times[key].append(float(row["us"]))
        kernels[key][row["kernel"]] += 1
    for gpu, columns in [
        ("5070", ["new:untuned", "base:direct", "new:staged", "new:direct", "base:tuned", "new:tuned",
                  "lib:cublas", "lib:cublas-f32out"]),
        ("b570", ["new:untuned", "new:tuned", "lib:onednn"]),
    ]:
        print(f"\n{gpu}: median us (processes)")
        print("product".ljust(15) + "".join(c.ljust(20) for c in columns))
        for product in PRODUCTS:
            line = product.ljust(15)
            for column in columns:
                values = times[(gpu, product, column)]
                line += f"{statistics.median(values):.2f} ({len(values)})".ljust(20)
            print(line)
        print(f"\n{gpu}: kernel selected by tuning")
        for product in PRODUCTS:
            for column in columns:
                if column.endswith(":tuned"):
                    print(f"  {product:15s}{column:12s}{dict(kernels[(gpu, product, column)])}")


def variants():
    times = collections.defaultdict(list)
    for row in read("variants.tsv"):
        times[(row["size"], row["variant"])].append(float(row["us"]))
    print("\nload-variant shaders on the RTX 5070: median us (processes)")
    for (size, variant), values in sorted(times.items(), key=lambda kv: (kv[0][0], statistics.median(kv[1]))):
        print(f"  {size:5s}{variant:32s}{statistics.median(values):9.1f} ({len(values)})")


def models():
    times = collections.defaultdict(list)
    for row in read("models.tsv"):
        if row["measured"] == "yes":
            for mode in ("inference", "latency", "training"):
                times[(row["model"], mode, row["arm"])].append(float(row[mode + "_ms"]))
    print("\nsearched models on the RTX 5070: main median ms, spread, constant-stride / main")
    for model in ("ResNet-50", "SmolLM2-135M", "Whisper-tiny", "SmolVLA"):
        for mode in ("inference", "latency", "training"):
            main = times[(model, mode, "main")]
            new = times[(model, mode, "constant-stride")]
            median = statistics.median(main)
            print(f"  {model:14s}{mode:11s}{median:8.3f}{(max(main) - min(main)) / median:8.1%}"
                  f"{statistics.median(new) / median:8.3f}")


def mesa():
    times = collections.defaultdict(list)
    picks = collections.defaultdict(collections.Counter)
    for row in read("mesa.tsv"):
        if row["us"] in ("FAILED", "TIMEOUT"):
            continue
        key = (row["product"], row["kernel_form"], row["mesa"])
        times[key].append(float(row["us"]))
        picks[key][row["kernel"]] += 1
    drivers = ["26.0.3", "26.0.3+B", "26.3.1", "26.3.1+A", "26.3.1+B", "26.3.1+A+B"]
    print("\nArc B570 under self-built Mesa: median us")
    print("product".ljust(15) + "kernel".ljust(13) + "".join(d.ljust(12) for d in drivers))
    for product in ("square-1024", "llm-ff-up", "unet-ff-up", "whisper-ff-up"):
        for form in ("generic", "specialized", "tuned"):
            print(product.ljust(15) + form.ljust(13)
                  + "".join(f"{statistics.median(times[(product, form, d)]):.1f}".ljust(12) for d in drivers))
    print("\nArc B570 under self-built Mesa: kernel selected by tuning")
    for product in ("square-1024", "llm-ff-up", "unet-ff-up", "whisper-ff-up"):
        for d in drivers:
            print(f"  {product:15s}{d:12s}{dict(picks[(product, 'tuned', d)])}")


if __name__ == "__main__":
    cells()
    variants()
    models()
    mesa()
