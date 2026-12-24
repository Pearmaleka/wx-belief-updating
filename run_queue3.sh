#!/bin/bash
# more variables: wind speed 850, specific humidity 700 (all 2020 systems); 2 m temperature (GenCast, IFS 2020; FGN, IFS 2022)
export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false OMP_NUM_THREADS=1
cd /home/claude/wxbelief
P=/home/claude/venvs/wx/bin/python
$P -u experiments/extract.py --systems gencast ifs_ens ngcm_ens --var wind_speed --level 850 --year 2020 2>&1 | grep --line-buffered -v -i warning
$P -u experiments/extract.py --systems gencast ifs_ens --var 2m_temperature --level 0 --year 2020 2>&1 | grep --line-buffered -v -i warning
$P -u experiments/extract.py --systems fgn ifs_ens --var 2m_temperature --level 0 --year 2022 2>&1 | grep --line-buffered -v -i warning
$P -u experiments/extract.py --systems gencast ifs_ens ngcm_ens --var specific_humidity --level 700 --year 2020 2>&1 | grep --line-buffered -v -i warning
