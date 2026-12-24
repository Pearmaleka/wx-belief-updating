#!/bin/sh
# TSFM belief-updating pilot (tsfm/PLAN.md): forecasts for the rolling-origin items, prefix "ar-".
cd /home/claude/monoculture/experiments
export HF_HUB_DISABLE_XET=1 MONO_ITEMS=/home/claude/wxbelief/data/tsfm_items.pkl MONO_PREFIX=ar-
V=/home/claude/venvs
for m in chronos-bolt-small chronos-2 tirex timesfm-2.5; do python3 -u forecast_main.py $m; done
$V/moirai/bin/python -u forecast_venv.py moirai2
$V/stats/bin/python -u /home/claude/wxbelief/tsfm/ets.py
echo TSFM_DONE
