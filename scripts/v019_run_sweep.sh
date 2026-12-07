#!/bin/zsh
# v019: hyperparameter sweep of the unrolled network on the 300 kb chr21 tensor, 5 cell folds each,
# plus ADMM-stopped-early scores on the same protocol. Log: $E/v019_300kb/sweep.log; writes SWEEPDONE at the end.
cd "$(dirname "$0")/.."
E="${TFL_EXT:-data}"; P=${PYTHON:-python}
O="$E/v019_300kb"
typeset -A C
C=(base "" no_mlp "--no_mlp" h4 "--hidden 4" h64 "--hidden 64" lr003 "--lr 0.003" lr01 "--lr 0.01" lr1 "--lr 0.1"
   steps20 "--steps 20" steps150 "--steps 150" fixed_dual "--no_dual_fit"
   K5 "--targets 2,10,25,50,149" K7 "--targets 2,5,10,18,30,50,149"
   K15 "--targets 1,2,3,5,7,10,14,19,25,32,40,50,75,100,149" sched_linear "--targets 5,10,15,20,25,30,35,40,45,149")
for f in 0 1 2 3 4; do
  [[ -f "$O/admm/fold$f.json" ]] || nice -n 10 $P scripts/v019_unrolled_300kb.py admm --fold $f --out_dir "$O"
  for n in base no_mlp h4 h64 lr003 lr01 lr1 steps20 steps150 fixed_dual K5 K7 K15 sched_linear; do
    [[ -f "$O/$n/fold$f.json" ]] && continue
    nice -n 10 $P scripts/v019_unrolled_300kb.py train --fold $f --name $n --out_dir "$O" ${=C[$n]} | tail -1
  done
done
echo "$(date) SWEEPDONE"
