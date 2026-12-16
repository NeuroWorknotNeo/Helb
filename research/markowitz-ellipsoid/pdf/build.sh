#!/usr/bin/env bash
# Builds pdf/theory.pdf and pdf/report.pdf from the Markdown sources (pandoc + XeLaTeX).
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
for f in theory report; do
  # the text font has no glyph for ℓ: typeset ℓ1/ℓ2/ℓ∞ outside formulas as math
  sed -e 's/ℓ1/$\\ell_1$/g; s/ℓ2/$\\ell_2$/g; s/ℓ∞/$\\ell_\\infty$/g; s/ℓ/$\\ell$/g' "$f.md" > "$tmp/$f.md"
  pandoc -f markdown+lists_without_preceding_blankline "$tmp/$f.md" -o "pdf/$f.pdf" --pdf-engine=xelatex --resource-path=. \
    -V lang=ru -V mainfont="DejaVu Serif" -V sansfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" \
    -V geometry:margin=1.8cm -V fontsize=10pt -V colorlinks=true --columns=50 \
    -V header-includes='\usepackage{float}\floatplacement{figure}{H}\usepackage{etoolbox}\AtBeginEnvironment{longtable}{\small}'
done
rm -rf "$tmp"
