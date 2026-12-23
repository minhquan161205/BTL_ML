"""Local dashboard, approved history slices and one-hour inference."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from data import DataError, load
import forecast

STATIC = Path(__file__).with_name("static")
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/taxi.svg": ("taxi.svg", "image/svg+xml"),
          "/dispatch.js": ("dispatch.js", "text/javascript"),
          "/app.js": ("app.js", "text/javascript")}
SCOPES = {f"/api/{s}/{m}": (s, m) for s in ("yellow", "green") for m in (5, 6)}
SAMPLES = {f"/sample/{s}.csv": s for s in forecast.TRUSTED}
FORECASTS = {f"/forecast/{s}": s for s in forecast.TRUSTED}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, content_type="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path not in FORECASTS:
            return self.reply(404, {"error": "Không có tài nguyên này."})
        host = self.headers.get("Host")
        if (host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
                or self.headers.get("Origin") != f"http://{host}"):
            return self.reply(403, {"error": "Chỉ nhận yêu cầu từ trang TaxiScope cục bộ."})
        if self.headers.get_content_type() != "text/csv":
            return self.reply(415, {"error": "Chỉ nhận CSV."})
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or len(length) > 7 or not 0 < int(length) <= 2097152:
            return self.reply(413, {"error": "Chọn tệp CSV không rỗng, tối đa 2 MiB."})
        try:
            self.connection.settimeout(15)
            result = forecast.predict(self.rfile.read(int(length)), FORECASTS[self.path])
        except DataError as exc:
            return self.reply(422, {"error": str(exc)})
        except TimeoutError:
            return self.reply(408, {"error": "Hết thời gian đọc tệp."})
        return self.reply(200, result)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in SAMPLES:
            try:
                sample = forecast.sample(SAMPLES[path])
            except (ValueError, OSError, KeyError):
                return self.reply(422, {"error": "Kiểm tra dữ liệu bước 5 tháng 6/2023 để tạo mẫu."})
            return self.reply(200, sample, "text/csv")
        if path in ASSETS:
            name, mime = ASSETS[path]
            return self.reply(200, (STATIC / name).read_bytes(), mime)
        if path not in SCOPES:
            return self.reply(404, {"error": "Không có tài nguyên này."})
        try:
            body = load(*SCOPES[path])
        except DataError as exc:
            return self.reply(422, {"error": str(exc)})
        return self.reply(200, body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    with ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
