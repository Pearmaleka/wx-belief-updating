#!/bin/sh
cd /home/claude/monoculture/experiments
export HF_HUB_DISABLE_XET=1 MONO_ITEMS=/home/claude/wxbelief/data/tsfm_items.pkl MONO_PREFIX=ar-
V=/home/claude/venvs
$V/stats/bin/python -u /home/claude/wxbelief/tsfm/ets.py
$V/moirai/bin/python -u forecast_venv.py moirai2
echo REST_DONE
