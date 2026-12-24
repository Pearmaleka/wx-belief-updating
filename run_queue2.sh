#!/bin/bash
# robustness: store every member for T850 2020 (alternative splits, other thresholds)
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false OMP_NUM_THREADS=1
cd /home/claude/wxbelief
while pgrep -f run_queue.sh > /dev/null; do sleep 20; done
/home/claude/venvs/wx/bin/python -u experiments/extract.py --members --systems ngcm_ens gencast ifs_ens --var temperature --level 850 --year 2020 2>&1 | grep --line-buffered -v -i warning
