#!/bin/sh
# (a) Regenerate the generated tables and all figures of the paper from the frozen results in this archive.
#     No simulation is run. Usage: sh regenerate.sh
set -e
cd "$(dirname "$0")"
python3 -m pytest -q tests
python3 analysis_r2.py > /dev/null
python3 r3_sensitivity.py analyze > /dev/null
python3 analysis_r4.py > /dev/null
python3 r4_analyze.py > /dev/null
python3 r5_analyze.py > /dev/null
python3 make_tables.py > /dev/null
python3 make_figures.py > /dev/null
echo "results/tables and results/figures rebuilt from frozen results"
