#!/bin/bash
# after the T850 2020 extraction: Z500 for 2020 and T850 for 2022 (FGN, IFS ENS)
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false OMP_NUM_THREADS=1
cd /home/claude/wxbelief
while pgrep -f "extract.py --systems gencast ifs_ens ngcm_ens --var temperature" > /dev/null; do sleep 20; done
P=/home/claude/venvs/wx/bin/python
$P -u experiments/extract.py --systems gencast ifs_ens ngcm_ens --var geopotential --level 500 --year 2020 2>&1 | grep --line-buffered -v -i warning
$P -u experiments/extract.py --systems fgn ifs_ens --var temperature --level 850 --year 2022 2>&1 | grep --line-buffered -v -i warning
