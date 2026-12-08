#!/usr/bin/env bash
# Build main.pdf. The ACM class and its fonts are not in the system TeX Live
# here; point TEXMFHOME at a tlmgr user tree that has acmart (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
for pass in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log || { tail -30 build.log; exit 1; }
  if [ "$pass" = 1 ]; then bibtex main > bibtex.log || { cat bibtex.log; exit 1; }; fi
done
grep -E 'Warning: (Citation|Reference)|Overfull \\hbox \(([2-9][0-9]|[0-9]{3,})' build.log || true
pdfinfo main.pdf | grep Pages
