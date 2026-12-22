#!/bin/sh
# Same chain as run_all.sh and run_supervised.sh, skipping outputs that already exist (for restarts).
cd "$(dirname "$0")"
F=../results/forecasts
V=/home/claude/venvs
export HF_HUB_DISABLE_XET=1
have() { [ -f "$F/$1.npz" ]; }
have chronos-bolt-small || python3 -u forecast_main.py chronos-bolt-small
have moirai-2 || $V/moirai/bin/python -u forecast_venv.py moirai2
for m in chronos-2 chronos-3-small timesfm-3; do have $m || python3 -u forecast_main.py $m; done
have auto-ces || $V/stats/bin/python -u forecast_venv.py stats
have flowstate || $V/granite/bin/python -u forecast_venv.py flowstate
for m in timesfm-2.5 tirex; do have $m || python3 -u forecast_main.py $m; done
have toto || $V/toto/bin/python -u forecast_venv.py toto
have sundial || $V/sundial/bin/python -u forecast_venv.py sundial
have toto-seed1 || $V/toto/bin/python -u forecast_venv.py toto - 1
have sundial-seed1 || $V/sundial/bin/python -u forecast_venv.py sundial - 1
echo ALLDONE
for m in nhits patchtst; do have $m || $V/deep/bin/python -u forecast_supervised.py $m; done
echo SUPERVISED_DONE
