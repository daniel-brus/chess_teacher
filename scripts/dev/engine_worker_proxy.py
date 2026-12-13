"""Forward local k3d HTTP to the engine laptop over Tailscale HTTPS.

Pods cannot see the Tailscale interface. They call this process at
host.k3d.internal, and it dials the laptop. The bearer token is still checked
by the worker.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "https://engine-laptop.tail1f3a94.ts.net"
LISTEN = ("0.0.0.0", 18080)  # nosec B104  # k3d pods reach the Windows host here
_DROP_RESPONSE_HEADERS = {"transfer-encoding", "connection", "content-length", "content-encoding"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._forward()

    def do_POST(self) -> None:
        self._forward()

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.command} {self.path} {args[1] if len(args) > 1 else ''}", flush=True)

    def _forward(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length else None
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {"host", "content-length", "connection"}
        }
        request = urllib.request.Request(
            UPSTREAM + self.path,
            data=body,
            headers=headers,
            method=self.command,
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # nosec B310
                payload = response.read()
                status = response.status
                header_items = list(response.headers.items())
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            status = exc.code
            header_items = list(exc.headers.items()) if exc.headers else []
        except urllib.error.URLError as exc:
            payload = f"upstream unavailable: {exc.reason}".encode()
            self.send_response(502)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(status)
        for key, value in header_items:
            if key.lower() in _DROP_RESPONSE_HEADERS:
                continue
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    server = ThreadingHTTPServer(LISTEN, Handler)
    print(f"engine worker proxy on http://{LISTEN[0]}:{LISTEN[1]} -> {UPSTREAM}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
