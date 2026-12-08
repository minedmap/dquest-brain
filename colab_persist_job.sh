#!/bin/bash
# usage: colab_persist_job.sh <acct> <tag> <args for persist_sim.py...>
A=$1; TAG=$2; shift 2
S="dq-$TAG"; S=${S//_/-}
C=~/.local/bin/colab-acct
cd ~/dquest-brain; LOG=results/colab_$TAG.log; mkdir -p results/$TAG
echo "$(date) start acct$A $TAG" > $LOG
echo "$@" > /tmp/args_$TAG.txt
$C $A new -s "$S" </dev/null >> $LOG 2>&1
$C $A upload -s "$S" persist_sim.py /content/persist_sim.py </dev/null >> $LOG 2>&1
$C $A upload -s "$S" /tmp/args_$TAG.txt /content/args.txt </dev/null >> $LOG 2>&1
$C $A exec -s "$S" -f colab_persist_driver.py --timeout 10800 </dev/null >> $LOG 2>&1
echo "$(date) exec rc=$?" >> $LOG
$C $A download -s "$S" /content/out.tgz results/$TAG/out.tgz </dev/null >> $LOG 2>&1
tar xzf results/$TAG/out.tgz -C results/$TAG --strip-components=1 >> $LOG 2>&1
$C $A stop -s "$S" </dev/null >> $LOG 2>&1
echo "$(date) stopped; parquet=$(ls results/$TAG/*.parquet 2>/dev/null | wc -l)" >> $LOG
