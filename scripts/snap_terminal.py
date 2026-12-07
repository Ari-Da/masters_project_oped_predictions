"""Screenshot what a tmux session on thinkpattern shows right now, as a PNG for the final report.
Runs on the Mac: captures the pane text over ssh (tmux capture-pane), renders it in a terminal-styled page,
and screenshots that with headless Chrome. The text is exactly what the session shows; nothing is retyped.

    python3 snap_terminal.py <tmux_session> <out.png> [lines=45] ["caption"]
    python3 snap_terminal.py --cmd "<shell command run on thinkpattern>" <out.png> ["caption"]
"""
import html
import os
import subprocess
import sys
import tempfile

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if sys.argv[1] == "--cmd":
    cmd, out = sys.argv[2], sys.argv[3]
    caption = sys.argv[4] if len(sys.argv) > 4 else ""
    text = subprocess.run(["ssh", "thinkpattern", cmd], capture_output=True, text=True).stdout
    title = f"ariana@thinkpatternai: ~ — {cmd[:110]}"
else:
    sess, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 45
    caption = sys.argv[4] if len(sys.argv) > 4 else ""
    text = subprocess.run(["ssh", "thinkpattern", f"tmux capture-pane -p -J -t {sess} -S -{n}"],
                          capture_output=True, text=True).stdout
    title = f"ariana@thinkpatternai — tmux attach -t {sess}"
lines = text.rstrip("\n").splitlines()[-200:]
page = f"""<!doctype html><meta charset=utf-8><style>
body{{margin:0;background:#1b1f24;font:15px/1.45 Menlo,Monaco,monospace}}
.win{{margin:18px;border-radius:10px;overflow:hidden;background:#232a31;box-shadow:0 8px 30px #0008}}
.bar{{background:#2f363d;color:#c5ccd3;font:13px -apple-system,Helvetica,sans-serif;padding:9px 14px;display:flex;gap:8px;align-items:center}}
.dot{{width:12px;height:12px;border-radius:50%;display:inline-block}}
pre{{margin:0;padding:14px 18px 18px;color:#e6e9ec;white-space:pre-wrap;word-break:break-all}}
.cap{{color:#9aa4ad;font:13px -apple-system,Helvetica,sans-serif;margin:0 20px 16px}}
</style><div class=win><div class=bar><span class=dot style=background:#ff5f57></span><span class=dot style=background:#febc2e></span><span class=dot style=background:#28c840></span>&nbsp;{html.escape(title)}</div>
<pre>{html.escape(chr(10).join(lines))}</pre></div><div class=cap>{html.escape(caption)}</div>"""
with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
    f.write(page)
h = 130 + 22 * max(len(lines), 5) + (24 if caption else 0)
subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", f"--screenshot={os.path.abspath(out)}",
                f"--window-size=1500,{h}", f"file://{f.name}"], capture_output=True)
os.unlink(f.name)
print(out, f"({len(lines)} lines)")
