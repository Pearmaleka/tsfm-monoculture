#!/bin/sh
# Rationality pilot (PLAN.md): forecasts at origin T-1 for seven models, then at a no-news origin T.
cd "$(dirname "$0")/../../experiments"
R=/home/claude/monoculture/results
V=/home/claude/venvs
export HF_HUB_DISABLE_XET=1
run() {  # run MODEL with items file $1 and output prefix $2
  case $3 in
    moirai-2) MONO_ITEMS=$1 MONO_PREFIX=$2 $V/moirai/bin/python -u forecast_venv.py moirai2 ;;
    flowstate) MONO_ITEMS=$1 MONO_PREFIX=$2 $V/granite/bin/python -u forecast_venv.py flowstate ;;
    *) MONO_ITEMS=$1 MONO_PREFIX=$2 python3 -u forecast_main.py $3 ;;
  esac
}
MODELS="chronos-bolt-small moirai-2 tirex timesfm-3 chronos-2 flowstate chronos-3-small"
python3 ../pilots/rationality/build_items.py prev
for m in $MODELS; do run $R/prev_items.pkl prev- $m; done
echo PREV_DONE
for m in $MODELS; do
  python3 ../pilots/rationality/build_items.py nonews $m
  run $R/nonews_items_$m.pkl nonews- $m
done
echo NONEWS_DONE
