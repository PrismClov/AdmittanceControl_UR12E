"""Read-only dashboard for the newest controller metrics CSV."""
import csv
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
AXES = ("x", "y", "z", "rx", "ry", "rz")


def snapshot():
    files = sorted(ROOT.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in files:
        with path.open("rb") as stream:
            header = stream.readline().decode().strip().split(",")
            if "F_ext_z" not in header or "contact_state" not in header:
                continue
            start = stream.tell()
            stat = os.fstat(stream.fileno())
            offset = max(start, stat.st_size - 3_000_000)
            stream.seek(offset)
            if offset > start:
                stream.readline()
            lines = stream.read().split(b"\n")[:-1]
        rows = []
        state = ""
        idx = [header.index(k) for k in ("time_s", *("F_ext_" + a for a in AXES))]
        state_idx = header.index("contact_state")
        for fields in csv.reader(line.decode() for line in lines if line):
            if len(fields) == len(header):
                rows.append([float(fields[i]) for i in idx])
                state = fields[state_idx]
        if not rows:
            return dict(status="等待控制器写入采样", rows=[])
        live = time.time() - stat.st_mtime < 2
        labels = {"free":"自由导纳", "confirming":"确认接触", "contact":"接触", "release":"释放", "released":"已释放"}
        status = "实时" if live else "等待新采样 · 显示最后记录"
        return dict(status=f"{status} ｜ {labels.get(state, state)} ｜ {path.name}",
                    rows=[r for r in rows if r[0] >= rows[-1][0] - 20])
    return dict(status="等待控制日志", rows=[])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            body = (ROOT / "live_contact.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif path == "/data":
            body = json.dumps(snapshot(), ensure_ascii=False).encode()
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8767), Handler).serve_forever()
