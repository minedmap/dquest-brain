#!/bin/bash
# Colab job watchdog: watches results/colab_<exp>.log for given exps.
# - prints status changes
# - if a job has no DONE/FAIL after MAXMIN minutes -> stop its Colab session (avoid quota burn), mark TIMEOUT
# - exits when all jobs finished (DONE/FAIL/TIMEOUT)
# usage: colab_watch.sh <maxmin> <acct:exp> [acct:exp ...]
MAXMIN=$1; shift
R=~/dquest-brain/results
declare -A st
start=$(date +%s)
while true; do
  left=0
  for j in "$@"; do
    a=${j%%:*}; e=${j#*:}; L=$R/colab_$e.log; s=RUNNING
    if grep -q "^DONE" $L 2>/dev/null; then s=DONE
    elif grep -qE "^FAIL|Traceback" $L 2>/dev/null && grep -q "stopped" $L; then s=FAIL
    elif grep -q "stopped" $L 2>/dev/null; then s=ENDED
    elif [ $(( ($(date +%s)-start)/60 )) -ge $MAXMIN ]; then
      S="dq-$e"; S=${S//_/-}
      colab-acct $a stop -s "$S" </dev/null >/dev/null 2>&1
      echo "$(date) TIMEOUT stop $S" >> $L; s=TIMEOUT
    fi
    [ "${st[$j]}" != "$s" ] && echo "$(date +%H:%M) $j -> $s" && st[$j]=$s
    case $s in RUNNING) left=$((left+1));; esac
  done
  [ $left -eq 0 ] && break
  sleep 60
done
echo "ALL FINISHED"; ls -la $R/*.parquet 2>/dev/null | grep -v example
