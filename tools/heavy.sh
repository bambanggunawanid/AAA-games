#!/usr/bin/env bash
# Runs a CPU-heavy command (Cycles bake, cloth sim, big numpy job, browser screenshot) in one of a few shared
# slots, so parallel work does not swamp a small machine.  Usage: tools/heavy.sh <command> [args...]
# DK_SLOTS = number of slots (default 3), DK_THREADS = threads offered to the job (default 2).
set -u
dir="${DK_LOCKS:-${TMPDIR:-/tmp}/dk-locks}"; mkdir -p "$dir"
slots="${DK_SLOTS:-3}"; export DK_THREADS="${DK_THREADS:-2}"
export OMP_NUM_THREADS="$DK_THREADS" OPENBLAS_NUM_THREADS="$DK_THREADS" NUMBA_NUM_THREADS="$DK_THREADS" MKL_NUM_THREADS="$DK_THREADS"
while :; do
  for i in $(seq 1 "$slots"); do
    exec 9>"$dir/slot$i"
    if flock -n 9; then nice -n 5 "$@"; exit $?; fi
    exec 9>&-
  done
  sleep 1
done
