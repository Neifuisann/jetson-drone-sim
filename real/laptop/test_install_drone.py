"""install_drone.sh against a pretend Jetson: `ssh` runs the command here with another HOME. Backup, code, map, and no change when armed."""
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import threading

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAP = "hall_merged_20261220.npz"
SRC = os.path.join(REPO, "data_bench/map_home_spot_20261225", MAP)
pytestmark = pytest.mark.skipif(not (os.path.exists(SRC) and shutil.which("rsync")), reason="needs the hall map and rsync")


def tool(d, name, text):
    p = d / name
    p.write_text("#!/bin/bash\n" + text)
    p.chmod(0o755)


@pytest.fixture
def jet(tmp_path):
    b, home = tmp_path / "bin", tmp_path / "home"
    b.mkdir()
    (home / "drone_ws/scripts").mkdir(parents=True)
    (home / "drone_ws/data").mkdir()
    (home / "drone_ws/scripts/rth.py").write_text("old")
    (home / "drone_ws/data" / MAP).write_bytes(b"old map")
    (home / "drone_ws/data/.vio_args.json").write_text("{}")
    tool(b, "pgrep", "exit 1\n")            # never touch a real program of this computer
    tool(b, "systemctl", "echo MainPID=0\n")
    tool(b, "curl", "echo 'curl: command not found' >&2; exit 127\n")     # as on the Jetson (2026-12-26: the first real install stopped here)
    posts = []

    class Ctl(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.answer()

        def do_POST(self):
            posts.append((self.path, self.rfile.read(int(self.headers["Content-Length"])).decode()))
            self.answer()

        def answer(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Ctl)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # drop the options and the host, run the rest with the pretend home and the pretend state file
    tool(b, "ssh", 'while [ $# -gt 0 ]; do case "$1" in -o|-l) shift 2 ;; -*) shift ;; *) break ;; esac; done; shift\n'
         'c="$*"; if [[ "$c" = "python3 -"* ]]; then sed "s#/dev/shm/drone_vio/.vio_px4.json#%s/state.json#; s#:8093/#:%d/#" | HOME=%s ${c}; exit; fi\n'
         'HOME=%s exec bash -c "$c"\n' % (tmp_path, srv.server_port, home, home))
    link = 'case "$*" in *jetson_link.py*) echo "-o BatchMode=yes jetson" ;; *) exec %s "$@" ;; esac\n' % shutil.which("python3")
    tool(b, "python3", link)

    def run(*a, state=None):
        f = tmp_path / "state.json"
        f.write_text(json.dumps(state or {}))
        r = subprocess.run([os.path.join(REPO, "real/laptop/install_drone.sh")] + list(a), env=dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"])),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
        return r.returncode, r.stdout
    run.posts = posts
    yield home / "drone_ws", run
    srv.shutdown()


def md5(p):
    return hashlib.md5(open(str(p), "rb").read()).hexdigest()


def test_backup_code_and_map(jet):
    ws, run = jet
    rc, out = run()
    assert rc == 0, out
    b = [d for d in ws.iterdir() if d.name.startswith("backup_")]
    assert len(b) == 1 and (b[0] / "scripts/rth.py").read_text() == "old" and (b[0] / MAP).read_bytes() == b"old map"
    assert md5(ws / "scripts/rth.py") == md5(os.path.join(REPO, "real/jetson/rth.py"))
    assert md5(ws / "data" / MAP) == md5(SRC)
    assert sorted(p.name for p in (ws / "data").iterdir()) == [".vio_args.json", MAP]
    assert run.posts == [("/apply", "{}")] and "ok, keep the drone still" in out, out
    undo = out[out.index("Undo:"):].split("'")[1]
    assert subprocess.run(["bash", "-c", undo], env=dict(os.environ, HOME=str(ws.parent))).returncode == 0
    assert (ws / "scripts/rth.py").read_text() == "old" and (ws / "data" / MAP).read_bytes() == b"old map"


@pytest.mark.parametrize("arm", [2, None])
def test_nothing_changes_when_armed_or_unknown(jet, arm):
    import time
    ws, run = jet
    # the live file is rewritten all the time; this one is written once, seconds before it is read
    rc, out = run(state={"t": time.time() + 100.0, "fc": {"status": {"age": 0.1, "arming_state": arm}}})
    assert rc != 0 and "disarm" in out, out
    assert (ws / "scripts/rth.py").read_text() == "old" and (ws / "data" / MAP).read_bytes() == b"old map"
    assert not [d for d in ws.iterdir() if d.name.startswith("backup_")]
