#!/bin/sh
cd "$(dirname "$0")"
while pgrep -f run_all.sh > /dev/null; do sleep 30; done
for m in nhits patchtst; do /home/claude/venvs/deep/bin/python -u forecast_supervised.py $m; done
echo SUPERVISED_DONE
