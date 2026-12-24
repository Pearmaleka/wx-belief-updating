#!/bin/bash
# IFS ENS T850 for 2018, 2019, 2021 (year-to-year stability of the physics benchmark)
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false OMP_NUM_THREADS=1
cd /home/claude/wxbelief
while pgrep -f run_queue3.sh > /dev/null; do sleep 20; done
for y in 2018 2019 2021; do
  /home/claude/venvs/wx/bin/python -u experiments/extract.py --systems ifs_ens --var temperature --level 850 --year $y 2>&1 | grep --line-buffered -v -i warning
done
