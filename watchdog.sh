#!/bin/bash
# Persistent watchdog: kill dquest sims (python under ~/dquest-brain) if MemAvailable < 2048MB
LOG=$HOME/dquest-brain/results/memguard.log
PAT="dquest-brain.*python|python.*exp[0-9]+"
echo "$(date) watchdog start" >> $LOG
while true; do
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$a" -lt 2048 ] && pgrep -f "$PAT" >/dev/null; then
    pkill -9 -f "$PAT"
    echo "$(date) KILLED dquest sims avail=${a}MB" >> $LOG
  fi
  sleep 2
done
