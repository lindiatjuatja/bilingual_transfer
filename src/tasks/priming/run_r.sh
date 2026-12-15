#!/bin/bash
# Run fit_lmer.R (next to this script) with Rscript; needs R with the lme4 and
# lmerTest packages on PATH.
#
# Usage: run_r.sh <manifest.csv> <output_dir>
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: run_r.sh <manifest.csv> <output_dir>" >&2
  exit 1
fi
manifest="$1"
output_dir="$2"

fit_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fit_lmer.R"

if ! command -v Rscript >/dev/null 2>&1; then
  echo "run_r.sh: no Rscript on PATH; install R with the lme4 and lmerTest packages." >&2
  exit 1
fi
exec Rscript "$fit_script" "$manifest" "$output_dir"
