#!/bin/bash
# usage: colab_dispatch.sh <acct> <exp_name> <n_run> <r1> <ids1> [r2 ids2]
# runs worker on fresh Colab CPU VM for account, downloads parquet to results/, stops VM
set -u
A=$1; EXP=$2; shift 2
S="dq-$EXP"; S=${S//_/-}
LOG=~/dquest-brain/results/colab_$EXP.log
cd ~/dquest-brain
echo "$(date) start acct$A $EXP" > $LOG
colab-acct $A run --keep -s "$S" --timeout 7200 colab_worker.py "$EXP" "$@" </dev/null >> $LOG 2>&1
echo "$(date) run rc=$?" >> $LOG
colab-acct $A download -s "$S" "/content/out/$EXP.parquet" "results/$EXP.parquet" </dev/null >> $LOG 2>&1
echo "$(date) download rc=$?" >> $LOG
colab-acct $A stop -s "$S" </dev/null >> $LOG 2>&1 || colab-acct $A stop "$S" </dev/null >> $LOG 2>&1
echo "$(date) stopped" >> $LOG
ls -la "results/$EXP.parquet" >> $LOG 2>&1
