#!/bin/bash
# Restart dead shards of the start-up ablation runs (gt mode, 3 shards each) until all 80 episodes exist.
# A shard dies on infrastructure errors (Gradle cache lock timeout at Minecraft launch); --skip-done resumes.
cd /scratch/jl16678/mp5_runs/creative16
while :; do
  all=1
  for spec in "gt_lookaround lookaround" "gt_noturn noturn"; do
    set -- $spec; out=$1; st=$2
    n=$(ls $out/*/*.json 2>/dev/null | wc -l)
    [ "$n" -ge 80 ] && continue
    all=0
    for i in 0 1 2; do
      if ! pgrep -f "out $out --shard $i/3 " >/dev/null; then
        echo "$(date -u +%FT%T) restart $out shard $i ($n/80 done)"
        [ -f $out/worker_$i.log ] && mv $out/worker_$i.log $out/old_worker_logs_1/worker_$i.$(date +%s).log
        SHARD_IDS="$i" setsid nohup bash run.sh gt $out 3 --startup $st > /dev/null 2>&1 < /dev/null &
        sleep 90
      fi
    done
  done
  [ $all = 1 ] && { echo "$(date -u +%FT%T) all done"; break; }
  sleep 120
done
