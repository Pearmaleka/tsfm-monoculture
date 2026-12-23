#!/bin/sh
# Waits for the run_all.sh process given as $1, then fills in whatever is missing (FlowState after its first run
# failed) and the supervised comparators.
cd "$(dirname "$0")"
while kill -0 "$1" 2>/dev/null; do sleep 30; done
./run_resume.sh
