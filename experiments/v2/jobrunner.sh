#!/bin/bash
# Sequential runner for the timed v2 experiments.
# Executes the lines of experiments/v2/jobs.txt one at a time, in file order, never while another timed
# experiment (run2.py / run_flink.py / run_enum.py) is running, and only on AC power (run2.py also checks the
# power source before and after every measurement and exits when it is on battery).  A line starting with
# "quiet " waits until experiments/v2/.agents_busy is absent (the flag is set while agents do local work:
# compiles, tests, LaTeX), because cores (12 threads, efficiency cores included) and lat (latency tails) are
# sensitive to any other load; while the flag is present, the first pending non-quiet line runs instead.
# A line is recorded in results/v2/jobs.done (exact text) when its command succeeds, or when it fails on AC
# power (a genuine error, logged as such); a command that stopped because the machine went on battery is
# retried once AC power is back (experiments resume per record).  Output goes to results/v2/queue.log.
# Usage: bash experiments/v2/jobrunner.sh   (runs until killed; safe to restart at any time)
cd "$(dirname "$0")/../.." || exit 1
JOBS=experiments/v2/jobs.txt
DONE=results/v2/jobs.done
FLAG=experiments/v2/.agents_busy
LOG=results/v2/queue.log
on_ac() { pmset -g batt | grep -q "AC Power"; }
touch "$DONE"
while true; do
  while pgrep -f "experiments/v2/run2.py|experiments/v2/run_flink.py|experiments/v2/run_enum.py" > /dev/null; do sleep 60; done
  if ! on_ac; then
    echo "=== jobrunner $(date '+%F %T'): on battery, waiting for AC power ===" >> "$LOG"
    while ! on_ac; do sleep 60; done
    echo "=== jobrunner $(date '+%F %T'): AC power back ===" >> "$LOG"
  fi
  next=""
  while IFS= read -r line || [ -n "$line" ]; do
    [ -z "$line" ] && continue
    case "$line" in \#*) continue ;; esac
    grep -qxF -- "$line" "$DONE" && continue
    if [[ "$line" == quiet\ * ]] && [ -e "$FLAG" ]; then continue; fi
    next="$line"
    break
  done < "$JOBS"
  if [ -z "$next" ]; then sleep 120; continue; fi
  cmd="${next#quiet }"
  echo "=== jobrunner $(date '+%F %T'): $cmd ===" >> "$LOG"
  caffeinate -is bash -c "$cmd" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "=== jobrunner $(date '+%F %T'): done ===" >> "$LOG"
    echo "$next" >> "$DONE"
  elif ! on_ac; then
    echo "=== jobrunner $(date '+%F %T'): exit $rc on battery, will retry on AC ===" >> "$LOG"
  else
    echo "=== jobrunner $(date '+%F %T'): FAILED exit $rc on AC (see traceback above); moving on ===" >> "$LOG"
    echo "$next" >> "$DONE"
  fi
done
