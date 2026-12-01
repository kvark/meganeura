"""Disassemble the machine code in a private NVIDIA shader cache.

usage: sass.py CACHE_DIR OUT_DIR

Cache entries (.bin) hold zstd frames; each decompressed frame holding code
is aligned on the first sm_120 NOP and disassembled raw with nvdisasm. Writes
one .sass per frame and counts.txt with the instructions of interest.
"""
import collections, pathlib, re, subprocess, sys
from compression import zstd

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
nop = (0x7918).to_bytes(8, "little") + (0x000FC00000000000).to_bytes(8, "little")
interest = re.compile(r"\b(UTMALDG|UTMASTG|UTMAPF|UTMACCTL|UTMACMDFLUSH|UBLKCP|UBLKRED|UBLKPF|USETMAXREG|LDGSTS|LDGDEPBAR|SYNCS|HMMA|LDSM|STSM|LDG|STG|LDS|STS|BAR|CALL)(\.[A-Z0-9_.]+)?")
counts = collections.Counter()
n = 0
for f in sorted(src.rglob("*.bin")):
    data, i = f.read_bytes(), 0
    while (i := data.find(b"\x28\xb5\x2f\xfd", i)) >= 0:
        try:
            dec = zstd.ZstdDecompressor()
            frame = dec.decompress(data[i:])
            i += len(data) - i - len(dec.unused_data)
        except Exception:
            i += 4
            continue
        p = frame.find(nop)
        if p < 0:
            continue
        # Code ends with NOP padding. Skip leading bytes that do not decode,
        # restarting after each reported failure address.
        start, end = p % 16, frame.rfind(nop) + 16
        raw = out / f"frame{n}.bin"
        while start < end:
            raw.write_bytes(frame[start:end])
            r = subprocess.run(["nvdisasm", "-b", "SM120", str(raw)], capture_output=True, text=True)
            if r.returncode == 0 and "error" not in r.stderr:
                break
            m = re.search(r"address 0x([0-9a-f]+)", r.stderr)
            start += (int(m.group(1), 16) if m else 0) + 16
        text = r.stdout
        (out / f"frame{n}.sass").write_text(f"// code bytes {start}..{end} of the frame\n" + text)
        raw.unlink()
        for line in text.splitlines():
            if m := re.match(r"\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P[0-9T]\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_.]+)?)", line):
                if k := interest.match(m.group(1)):
                    counts[k.group(1) + ("" if k.group(1) in ("LDG", "STG", "LDS", "STS", "BAR", "CALL") else (k.group(2) or ""))] += 1
        n += 1
(out / "counts.txt").write_text(" ".join(f"{k}:{v}" for k, v in counts.most_common()) + f" (frames {n})\n")
print(n, "frames")
