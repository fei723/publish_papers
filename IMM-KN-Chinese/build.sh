#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/Library/TeX/texbin:"$PATH"
mkdir -p compilation
latexmk -xelatex -outdir=compilation main.tex
cp compilation/main.pdf IMM-KN-Chinese.pdf
