#!/bin/bash
# One op-ed through the harness as a lean headless Claude process (subscription auth, no MCP,
# no Claude Code system prompt, no CLAUDE.md/memory: runs from a neutral scratch dir).
#   bash run_lean.sh <token> <model> <harness_subdir>
# Writes <harness_subdir>/out_<token>.json and <harness_subdir>/usage_<token>.json (the CLI's JSON result).
set -euo pipefail
TOK=$1; MODEL=$2; SUB=$3
BASE="/Users/arianadaka/Documents/projects/perspectives/perspectives-backend/output/research/insight_gap"
RUN=$HOME/.cache/insight_gap_lean/$TOK
mkdir -p "$RUN"
cp "$BASE/harness/$SUB/op_$TOK.json" "$RUN/op.json"
sed -e "s|{TOKEN}|$TOK|g" -e "s|{IN}|op.json|g" -e "s|{OUT}|out.json|g" "$BASE/harness/HARNESS_PROMPT.md" > "$RUN/system.md"
cd "$RUN"
env -u CLAUDECODE claude -p "Begin. The op-ed is in op.json in the current directory; write out.json here." \
  --model "$MODEL" \
  --system-prompt-file system.md \
  --tools "Bash,Read,Write" \
  --strict-mcp-config \
  --allowedTools "Read" "Write" "Bash(ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py:*)" \
  --output-format json > usage.json
if [ ! -f out.json ]; then   # the model sometimes reports counts without writing the file: resume once
  SID=$(python3 -c "import json; print(json.load(open('usage.json'))['session_id'])")
  env -u CLAUDECODE claude -p "out.json does not exist in the current directory. Write it now with the Write tool, exactly as specified, from the references you already resolved. Do not search again." \
    --resume "$SID" --tools "Bash,Read,Write" --strict-mcp-config \
    --allowedTools "Read" "Write" "Bash(ssh thinkpattern python3 /home/ariana/insight_gap/research/scripts/tool.py:*)" \
    --output-format json > usage_resume.json
  cp usage_resume.json "$BASE/harness/$SUB/usage_resume_$TOK.json"
fi
cp out.json "$BASE/harness/$SUB/out_$TOK.json"
cp usage.json "$BASE/harness/$SUB/usage_$TOK.json"
echo "done $TOK"
