#!/usr/bin/env bash
# theory.md / report.md -> pdf/theory.tex, pdf/report.tex (pandoc) -> pdf/*.pdf (XeLaTeX).
# The .tex files are standalone and can be edited and compiled on their own: xelatex report.tex (twice).
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
for f in theory report; do
  # the text font has no glyph for ℓ: typeset ℓ1/ℓ2/ℓ∞ outside formulas as math;
  # figure paths become relative to pdf/
  sed -e 's/ℓ1/$\\ell_1$/g; s/ℓ2/$\\ell_2$/g; s/ℓ∞/$\\ell_\\infty$/g; s/ℓ/$\\ell$/g' \
      -e 's#](results/figures/#](../results/figures/#g' "$f.md" > "$tmp/$f.md"
  pandoc -s -f markdown+lists_without_preceding_blankline "$tmp/$f.md" -o "pdf/$f.tex" \
    -V lang=ru -V mainfont="DejaVu Serif" -V sansfont="DejaVu Sans" -V monofont="DejaVu Sans Mono" \
    -V geometry:margin=1.8cm -V fontsize=10pt -V colorlinks=true --columns=50 \
    -V header-includes='\usepackage{float}\floatplacement{figure}{H}\usepackage{etoolbox}\AtBeginEnvironment{longtable}{\small}'
  (cd pdf && xelatex -interaction=nonstopmode -halt-on-error "$f.tex" >/dev/null && \
             xelatex -interaction=nonstopmode -halt-on-error "$f.tex" >/dev/null)
done
rm -rf "$tmp" pdf/*.aux pdf/*.log pdf/*.out pdf/*.toc
