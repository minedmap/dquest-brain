#!/bin/bash
cd ~/dquest-brain
for k in $(seq 0 9); do
  [ -f results/adu_t$k.parquet ] && continue
  .venv/bin/python persist_sim.py adu_t$k 0 1 200 500 1000 720575940624963786,720575940630233916,720575940637568838,720575940638202345,720575940617000768,720575940630797113,720575940632889389,720575940621754367,720575940621502051,720575940640649691,720575940639332736,720575940616885538,720575940639198653,720575940620900446,720575940617937543,720575940632425919,720575940633143833,720575940612670570,720575940628853239,720575940629176663,720575940611875570 1 unsigned >/dev/null 2>&1
  echo "$(date +%H:%M) trial $k rc=$?" >> results/adu_progress.log
done
.venv/bin/python -c "
import pandas as pd
d=pd.concat([pd.read_parquet(f'results/adu_t{k}.parquet').assign(trial=k) for k in range(10)])
d.assign(exp_name='persist_adult_u').to_parquet('results/persist_adult_u_local.parquet');print(len(d))" >> results/adu_progress.log 2>&1
