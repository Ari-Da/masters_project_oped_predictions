#!/bin/bash
# Resume a lean run that finished without writing out.json, and ask it to write the file.
#   bash resume_lean.sh <token> <harness_subdir>
set -euo pipefail
TOK=$1; SUB=$2
BASE="/Users/arianadaka/Documents/projects/perspectives/perspectives-backend/output/research/insight_gap"
RUN=$HOME/.cache/insight_gap_lean/$TOK
cd "$RUN"
SID=$(python3 -c "import json; print(json.load(open('usage.json'))['session_id'])")
cp usage.json usage_first.json
env -u CLAUDECODE claude -p "out.json does not exist in the current directory. Write it now with the Write tool, exactly as specified, from the references you already resolved. Do not search again." \
  --resume "$SID" --tools "Bash,Read,Write" --strict-mcp-config \
  --allowedTools "Read" "Write" "Bash(ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py:*)" \
  --output-format json > usage_resume.json
cp out.json "$BASE/harness/$SUB/out_$TOK.json"
cp usage_first.json "$BASE/harness/$SUB/usage_$TOK.json"
cp usage_resume.json "$BASE/harness/$SUB/usage_resume_$TOK.json"
echo "resumed $TOK"
