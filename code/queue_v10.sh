#!/bin/zsh
export OMP_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=8
P=../.venv/bin/python
$P -W ignore r5_reboot.py op 200
$P -W ignore r5_hazard_null.py 199

for s in nyse20 nyse p5 vw opsub net net0.5 jkp:world_ex_us; do $P -W ignore r7_models.py $s fit FD,FT,FTA,FTC,FDC,SD,S,ST,FDM,FTM 0; done
for s in nyse20 nyse p5 net opsub; do $P -W ignore r7_models.py $s test FT FD 199; done
$P -W ignore r5_reboot.py vw 200
echo done
