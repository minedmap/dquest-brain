#!/bin/bash
# kill dquest sims if MemAvailable < 2048MB; exits when sims end
LOG=$HOME/dquest-brain/results/memguard.log
echo "$(date) guard start" >> $LOG
while pgrep -f "exp0[0-9].*\.py" >/dev/null; do
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$a" -lt 2048 ]; then
    pkill -9 -f "exp0[0-9].*\.py"
    echo "$(date) KILLED avail=${a}MB" >> $LOG
    exit 0
  fi
  sleep 2
done
echo "$(date) sims ended, guard exit" >> $LOG
