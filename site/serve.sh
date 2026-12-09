#!/bin/sh
# Serve the presentation page locally: ./serve.sh [port]   then open http://localhost:8000
# (A local server is needed because the page loads data.json; opening index.html directly will not.)
cd "$(dirname "$0")" || exit 1
PORT="${1:-8000}"
echo "Op-ed Event Linking · http://localhost:$PORT  (Ctrl-C to stop)"
( sleep 1; command -v open >/dev/null && open "http://localhost:$PORT" ) &
exec python3 -m http.server "$PORT" --bind 127.0.0.1
