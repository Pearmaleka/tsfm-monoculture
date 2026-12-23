#!/bin/sh
# Backtest forecasts for the router: the default (Chronos-3-small) and both fallbacks (TimesFM-3; AutoCES, which the
# classical runner fits together with the other three classical models).
cd "$(dirname "$0")"
export MONO_ITEMS=../results/backtest_items.pkl MONO_PREFIX=bt- HF_HUB_DISABLE_XET=1
python3 -u forecast_main.py chronos-3-small
python3 -u forecast_main.py timesfm-3
/home/claude/venvs/stats/bin/python -u forecast_venv.py stats
echo ROUTER_BACKTESTS_DONE
