#!/bin/sh
# Every model on every item, one at a time (8 GB of RAM). Logs in results/run.log.
cd "$(dirname "$0")"
export HF_HUB_DISABLE_XET=1
V=/home/claude/venvs
for m in chronos-bolt-small; do python3 -u forecast_main.py $m; done
$V/moirai/bin/python -u forecast_venv.py moirai2
for m in chronos-2 chronos-3-small timesfm-3; do python3 -u forecast_main.py $m; done
$V/stats/bin/python -u forecast_venv.py stats
$V/granite/bin/python -u forecast_venv.py flowstate
for m in timesfm-2.5 tirex; do python3 -u forecast_main.py $m; done
$V/toto/bin/python -u forecast_venv.py toto
$V/sundial/bin/python -u forecast_venv.py sundial
$V/toto/bin/python -u forecast_venv.py toto - 1
$V/sundial/bin/python -u forecast_venv.py sundial - 1
echo ALLDONE
