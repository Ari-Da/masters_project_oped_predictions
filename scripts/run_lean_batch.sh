#!/bin/bash
# Run lean harness jobs in parallel. Each line of the jobs file: <token> <model> <harness_subdir>
#   bash run_lean_batch.sh <jobs_file> [parallel=4]
# Skips jobs whose out file already exists. Logs to <jobs_file>.log
BASE="/Users/arianadaka/Documents/projects/perspectives/perspectives-backend/output/research/insight_gap"
JOBS=$1; P=${2:-4}
while read -r TOK MODEL SUB; do
  [ -z "$TOK" ] && continue
  [ -f "$BASE/harness/$SUB/out_$TOK.json" ] && continue
  echo "$TOK $MODEL $SUB"
done < "$JOBS" | xargs -P "$P" -L 1 bash "$BASE/scripts/run_lean.sh" >> "$JOBS.log" 2>&1
echo "batch finished" >> "$JOBS.log"
