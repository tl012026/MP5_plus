#!/bin/bash
# Start the remaining oracle_llm shards as MineDojo slots free up (4 at most at once).
cd /scratch/jl16678/mp5_runs/creative16
until ! pgrep -f "out probe_seed9" >/dev/null; do sleep 60; done
SHARD_IDS="1" nohup bash run.sh llm oracle_llm 4 --max-steps 3000 --answer-model oracle --answer-method active > oracle_llm.launch1.log 2>&1 &
until ! pgrep -f "out gt_stop" >/dev/null; do sleep 60; done
SHARD_IDS="2 3" nohup bash run.sh llm oracle_llm 4 --max-steps 3000 --answer-model oracle --answer-method active > oracle_llm.launch23.log 2>&1 &
wait
