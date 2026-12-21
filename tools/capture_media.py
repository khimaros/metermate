"""capture deterministic 1280x800 dark OLED docs/media/hero.webp from the real metermate web UI."""

import base64
import hashlib
import http.server
import json
import os
import pathlib
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
MEDIA_DIR = ROOT / "docs/media"
HERO_WEBP = MEDIA_DIR / "hero.webp"
FIXTURE_IMG = ROOT / "tools/media-fixture.jpg"
BINARY = ROOT / "target/release/metermate"
DETECTOR_MODEL = ROOT / "models/detector.onnx"
PREVIEW_HTML = ROOT / "src/preview/index.html"
ICON_SVG = MEDIA_DIR / "icon.svg"
FAVICON_PNG = ROOT / "assets/favicon.png"

WIDTH = 1280
HEIGHT = 800
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# recorded detections from running models/detector.onnx on tools/media-fixture.jpg,
# used only as fallback when models/detector.onnx has not been exported locally.
FALLBACK_DETECTIONS = {
    "w": 640,
    "h": 360,
    "ms": 28.4,
    "detections": [
        {
            "c": "truck",
            "p": 0.78,
            "m": 0.32,
            "parked": False,
            "x1": 362,
            "y1": 132,
            "x2": 484,
            "y2": 230,
        },
        {
            "c": "car",
            "p": 0.91,
            "m": 0.0,
            "parked": True,
            "x1": 304,
            "y1": 106,
            "x2": 438,
            "y2": 172,
        },
        {
            "c": "car",
            "p": 0.89,
            "m": 0.0,
            "parked": True,
            "x1": 446,
            "y1": 90,
            "x2": 538,
            "y2": 138,
        },
    ],
    "motion": [[358, 130, 488, 232]],
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def find_chrome() -> str:
    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        if found := shutil.which(candidate):
            return found
    raise RuntimeError("no headless chromium/google-chrome binary found on PATH")


def make_street_clip(ffmpeg: str, out: pathlib.Path, width: int, height: int, secs: int) -> None:
    """build a fictional fixture video with the white 3-wheeled cart moving along the lane."""
    cx, cy = int(0.58 * width), int(0.36 * height)
    cw, ch = int(0.19 * width), int(0.28 * height)
    # fill the cart's original asphalt patch before overlaying it shifted down-left along the road.
    ax, ay = int(0.24 * width), int(0.55 * height)
    dx = int(0.055 * width)
    dy = int(0.03 * height)
    phase = "if(lt(t,1.2),0,abs(sin((t-1.2)*0.7)))"
    x_expr = f"{cx}-{dx}*{phase}"
    y_expr = f"{cy}+{dy}*{phase}"
    filters = (
        f"[0:v]scale={width}:{height},setsar=1[base];"
        "[base]split=3[bg][p1][p2];"
        f"[p1]crop={cw}:{ch}:{ax}:{ay}[asphalt];"
        f"[p2]crop={cw}:{ch}:{cx}:{cy}[cart];"
        f"[bg][asphalt]overlay=x={cx}:y={cy}:enable='gte(t,1.2)'[road];"
        f"[road][cart]overlay=x='{x_expr}':y='{y_expr}'[out]"
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            str(FIXTURE_IMG),
            "-t",
            str(secs),
            "-r",
            "15",
            "-filter_complex",
            filters,
            "-map",
            "[out]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "15",
            str(out),
        ],
        check=True,
    )


def wait_http_ok(port: int, path: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"server on 127.0.0.1:{port}{path} did not become ready")


class CdpClient:
    """minimal stdlib RFC 6455 WebSocket client for headless Chrome DevTools Protocol."""

    def __init__(self, ws_url: str) -> None:
        host_port, path = ws_url.removeprefix("ws://").split("/", 1)
        host, port_s = host_port.split(":", 1)
        self.sock = socket.create_connection((host, int(port_s)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /{path} HTTP/1.1\r\nHost: {host_port}\r\n"
            f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode()
        if accept.encode("ascii") not in buf:
            raise RuntimeError("CDP WebSocket handshake failed")
        self.buf = buf.split(b"\r\n\r\n", 1)[1]
        self.seq = 0

    def _read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("CDP socket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> dict:
        fragments = bytearray()
        while True:
            b1, b2 = self._read_exact(2)
            fin, opcode = b1 & 0x80, b1 & 0x0F
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            data = self._read_exact(length)
            if opcode == 0x8:
                raise EOFError("CDP socket closed")
            if opcode == 0x9:
                continue
            fragments.extend(data)
            if fin:
                return json.loads(fragments.decode("utf-8"))

    def call(self, method: str, params: dict | None = None) -> dict:
        self.seq += 1
        msg_id = self.seq
        self._send_text(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
        while True:
            msg = self._recv_message()
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})

    def close(self) -> None:
        self.sock.close()


def capture_live_page(url: str, png_path: pathlib.Path, require_boxes: bool = True) -> None:
    """open url in headless Chrome at 1280x800, wait for video + overlay boxes, and screenshot."""
    chrome = find_chrome()
    cdp_port = free_port()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        proc = subprocess.Popen(
            [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={profile}",
                f"--window-size={WIDTH},{HEIGHT}",
                "--force-device-scale-factor=1",
                "--hide-scrollbars",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            wait_http_ok(cdp_port, "/json/list", timeout=15.0)
            targets = json.loads(
                urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=5).read()
            )
            page_target = next(t for t in targets if t.get("type") == "page")
            cdp = CdpClient(page_target["webSocketDebuggerUrl"])
            try:
                cdp.call("Page.enable")
                cdp.call(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": WIDTH, "height": HEIGHT, "deviceScaleFactor": 1, "mobile": False},
                )
                cdp.call("Page.navigate", {"url": url})
                wait_for_live_overlay(cdp, require_boxes=require_boxes)
                shot = cdp.call("Page.captureScreenshot", {"format": "png"})
                png_path.write_bytes(base64.b64decode(shot["data"]))
            finally:
                cdp.close()
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def wait_for_live_overlay(cdp: CdpClient, require_boxes: bool, timeout: float = 20.0) -> None:
    """wait until the real preview page has painted both a camera frame and detection boxes."""
    probe = """(() => {
      const img = document.getElementById('video-img');
      const cv = document.getElementById('overlay');
      const stats = (document.getElementById('stats')?.textContent || '').trim();
      const hasImg = !!(img && !img.hidden && img.complete && img.naturalWidth > 0);
      let painted = 0;
      if (cv && cv.width > 0 && cv.height > 0) {
        const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
        for (let i = 3; i < d.length; i += 64) { if (d[i] > 180) painted++; }
      }
      return { hasImg, painted, stats };
    })()"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = cdp.call("Runtime.evaluate", {"expression": probe, "returnByValue": True})
        val = res.get("result", {}).get("value") or {}
        if (
            val.get("hasImg")
            and val.get("stats") != "waiting for frames"
            and (not require_boxes or val.get("painted", 0) > 25)
        ):
            time.sleep(0.35)
            return
        time.sleep(0.25)
    raise RuntimeError("timed out waiting for live preview frame and detection overlay")


def encode_webp(png_path: pathlib.Path, out_path: pathlib.Path) -> None:
    if cwebp := shutil.which("cwebp"):
        subprocess.run(
            [cwebp, "-quiet", "-q", "88", "-m", "6", str(png_path), "-o", str(out_path)],
            check=True,
        )
        return
    if ffmpeg := shutil.which("ffmpeg"):
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(png_path),
                "-c:v",
                "libwebp",
                "-quality",
                "88",
                str(out_path),
            ],
            check=True,
        )
        return
    raise RuntimeError("need cwebp or ffmpeg on PATH to encode docs/media/hero.webp")


def capture_from_metermate_binary(png_path: pathlib.Path) -> str:
    """run the real metermate binary on a privacy-safe fixture clip and capture its web preview."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg required to generate street fixture clip")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        t = pathlib.Path(tmp)
        make_street_clip(ffmpeg, t / "0.mp4", 1280, 720, secs=25)
        make_street_clip(ffmpeg, t / "1.mp4", 640, 360, secs=25)
        cfg = t / "metermate.toml"
        cfg.write_text(
            f"""[camera]
host = "127.0.0.1"
username = "u"
password = "p"
url = "{t}/{{subtype}}.mp4"

[stream]
gate_subtype = 1

[gate]
min_changed_frac = 0.002
warmup_frames = 15
latch_ms = 1500

[detector]
model = "{DETECTOR_MODEL}"

[scenery]
parked_after_secs = 2
min_sightings = 2
min_occupancy = 0.0
""",
            encoding="utf-8",
        )
        proc = subprocess.Popen(
            [
                str(BINARY),
                "--config",
                str(cfg),
                "--dry-run",
                "--preview",
                f"127.0.0.1:{port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            wait_http_ok(port, "/stats", timeout=30.0)
            capture_live_page(f"http://127.0.0.1:{port}/", png_path, require_boxes=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return "real target/release/metermate preview server"


def capture_from_fixture_server(png_path: pathlib.Path) -> str:
    """serve real src/preview/index.html against media-fixture.jpg when detector.onnx is absent."""
    html_bytes = PREVIEW_HTML.read_bytes()
    icon_bytes = ICON_SVG.read_bytes()
    png_bytes = FAVICON_PNG.read_bytes()
    jpg_bytes = FIXTURE_IMG.read_bytes()
    cfg_bytes = json.dumps(
        {
            "video": "/stream.mjpg",
            "kind": "mjpeg",
            "encode_size": [640, 360],
            "gate_size": [640, 360],
            "roi": [],
            "perspective": [],
            "events": False,
        }
    ).encode("utf-8")
    sse_line = f"data: {json.dumps(FALLBACK_DETECTIONS)}\n\n".encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send(self, ctype: str, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send("text/html; charset=utf-8", html_bytes)
            elif path == "/favicon.svg":
                self._send("image/svg+xml", icon_bytes)
            elif path == "/favicon.png":
                self._send("image/png", png_bytes)
            elif path == "/config":
                self._send("application/json", cfg_bytes)
            elif path == "/crops":
                self._send("application/json", b'{"crops":[],"budget_bytes":0,"used_bytes":0}')
            elif path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                frame = (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii")
                    + jpg_bytes
                    + b"\r\n"
                )
                try:
                    for _ in range(40):
                        self.wfile.write(frame)
                        self.wfile.flush()
                        time.sleep(0.1)
                except OSError:
                    pass
            elif path == "/detections":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    for _ in range(40):
                        self.wfile.write(sse_line)
                        self.wfile.flush()
                        time.sleep(0.1)
                except OSError:
                    pass
            else:
                self.send_error(404)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        capture_live_page(f"http://127.0.0.1:{port}/", png_path, require_boxes=True)
    finally:
        server.shutdown()
        server.server_close()
    return "real src/preview/index.html via local fixture server"


def main() -> int:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        png_path = pathlib.Path(tmp) / "hero.png"
        if BINARY.is_file() and DETECTOR_MODEL.is_file() and shutil.which("ffmpeg"):
            mode = capture_from_metermate_binary(png_path)
        else:
            mode = capture_from_fixture_server(png_path)
        encode_webp(png_path, HERO_WEBP)
    size = HERO_WEBP.stat().st_size
    print(f"wrote {HERO_WEBP.relative_to(ROOT)} ({WIDTH}x{HEIGHT}, {size} bytes) via {mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
