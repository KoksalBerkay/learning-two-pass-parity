#!/bin/sh
set -eu
cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH=1798502400 FORCE_SOURCE_DATE=1
compile() { pdflatex -interaction=nonstopmode -halt-on-error main.tex; }
compile
bibtex main
compile
compile
if grep -q 'Rerun to get' main.log; then compile; fi
if grep -E 'undefined references|undefined citations|Overfull|Rerun to get' main.log; then exit 1; fi
