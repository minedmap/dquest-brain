#!/bin/bash
# Re-attach to a running Colab batch session (survives gateway restart when launched via systemd-run).
# usage: colab_collect.sh <acct> <tag> [maxmin]
# polls /content/out.tgz on the session; when present -> download, extract, stop VM.
A=$1; TAG=$2; MAX=${3:-180}
S="dq-$TAG"; S=${S//_/-}
cd ~/dquest-brain; LOG=results/colab_$TAG.log; mkdir -p results/$TAG
echo "$(date) collect attach acct$A $S" >> $LOG
start=$(date +%s)
while true; do
  if timeout 60 ~/.local/bin/colab-acct $A ls -s "$S" /content </dev/null 2>/dev/null | grep -q "out.tgz"; then
    sleep 20   # let tar finish
    ~/.local/bin/colab-acct $A download -s "$S" /content/out.tgz results/$TAG/out.tgz </dev/null >> $LOG 2>&1
    tar xzf results/$TAG/out.tgz -C results/$TAG --strip-components=1 >> $LOG 2>&1 && echo "DONE collected $(ls results/$TAG/*.parquet | wc -l) parquet" >> $LOG
    break
  fi
  if [ $(( ($(date +%s)-start)/60 )) -ge $MAX ]; then echo "$(date) TIMEOUT collect" >> $LOG; break; fi
  sleep 60
done
~/.local/bin/colab-acct $A stop -s "$S" </dev/null >> $LOG 2>&1
echo "$(date) stopped" >> $LOG
