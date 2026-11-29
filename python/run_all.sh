#!/bin/zsh
# Run the whole Python pipeline in order, at low CPU priority, stopping at the first error.
# Usage (from this python/ folder):  nohup caffeinate -i zsh run_all.sh > output/run_all.log 2>&1 &
# Progress:                           tail -f output/run_all.log

cd "$(dirname "$0")"
source .venv/bin/activate
export PYTHONUNBUFFERED=1

steps=(
  "01_download_merge.py"
  "01b_impute.py"
  "02_descriptives.py"
  "03_linear_and_penalized.py"
  "04_gam.py"
  "05_classification.py"
  "06_survey_weighted.py"
  "07_tree_ensembles.py"
  "08_mixtures.py"
  "08b_bkmr.py pilot"
  "08b_bkmr.py"
)

t_all=$SECONDS
for s in "${steps[@]}"; do
  echo ""
  echo "=========== $(date '+%H:%M:%S')  START  $s ==========="
  t0=$SECONDS
  if ! nice -n 19 python ${=s}; then
    echo "=========== FAILED  $s  (see the error above) ==========="
    exit 1
  fi
  echo "=========== DONE  $s  in $(( (SECONDS - t0) / 60 )) min $(( (SECONDS - t0) % 60 )) s ==========="
done
echo ""
echo "ALL DONE in $(( (SECONDS - t_all) / 60 )) min"
