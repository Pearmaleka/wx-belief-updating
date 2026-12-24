#!/bin/bash
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false OMP_NUM_THREADS=1
cd /home/claude/wxbelief
/home/claude/venvs/wx/bin/python -u experiments/extract.py --systems gencast ifs_ens ngcm_ens --var temperature --level 850 --year 2020 2>&1 | grep --line-buffered -v -i warning
