#!/bin/bash
# usage: colab_batch_dispatch.sh <acct> <tag> <jobs_json> <ids1> <ids2>
set -u
A=$1; TAG=$2; JOBS=$3; I1=$4; I2=$5
S="dq-$TAG"; S=${S//_/-}
LOG=~/dquest-brain/results/colab_$TAG.log
cd ~/dquest-brain
echo "$(date) start acct$A $TAG" > $LOG
colab-acct $A run --keep -s "$S" --timeout 14400 colab_batch_worker.py "$JOBS" "$I1" "$I2" </dev/null >> $LOG 2>&1
echo "$(date) run rc=$?" >> $LOG
mkdir -p results/$TAG
colab-acct $A download -s "$S" /content/out.tgz results/$TAG/out.tgz </dev/null >> $LOG 2>&1
tar xzf results/$TAG/out.tgz -C results/$TAG --strip-components=1 >> $LOG 2>&1
colab-acct $A stop -s "$S" </dev/null >> $LOG 2>&1 || colab-acct $A stop "$S" </dev/null >> $LOG 2>&1
echo "$(date) stopped" >> $LOG
ls results/$TAG/*.parquet 2>/dev/null | wc -l >> $LOG
