"""
Live Server Launch & Automated Screenshot Capture for All 7 Dashboard Sections.

1. Launches `streamlit run dashboard/app.py` from `RA_Project/` on localhost:8501.
2. Verifies HTTP 200 `ok` on `http://127.0.0.1:8501/_stcore/health`.
3. Connects to headless Chrome via Chrome DevTools Protocol (stdlib WebSocket client)
   and navigates through `?section=1` .. `?section=7`, waiting for Streamlit & Plotly
   charts to finish rendering before saving high-resolution PNG screenshots into
   `RA_Project/dashboard/assets/screenshots/`.
4. Terminates Chrome and Streamlit cleanly on completion.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
SCREENSHOT_DIR = DASHBOARD_DIR / "assets" / "screenshots"

SECTIONS_TO_CAPTURE = [
    (1, "01_research_overview.png", "Research Overview"),
    (2, "02_model_performance_comparison.png", "Model Performance Comparison"),
    (3, "03_biomarker_ablation_study.png", "Biomarker Ablation Study"),
    (4, "04_explainable_ai.png", "Explainable AI"),
    (5, "05_calibration_and_dca.png", "Calibration & Decision Curve Analysis"),
    (6, "06_subgroup_analysis.png", "Subgroup & Differential Cohort Analysis"),
    (7, "07_interactive_prediction_demo.png", "Interactive Prediction Demonstration"),
]


class SimpleCDPClient:
    """Minimal RFC-6455 loopback WebSocket client for Chrome DevTools Protocol using Python stdlib."""

    def __init__(self, ws_url: str):
        # ws://127.0.0.1:9229/devtools/page/<id>
        rest = ws_url.replace("ws://", "")
        host_port, path = rest.split("/", 1)
        host, port_s = host_port.split(":")
        self.sock = socket.create_connection((host, int(port_s)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += self.sock.recv(4096)
        if b"101" not in resp.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"WebSocket handshake failed: {resp!r}")
        self._msg_id = 0

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x81])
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

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("WebSocket closed unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    def _recv_frame(self) -> str:
        while True:
            b1, b2 = self._recv_exact(2)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                raise ConnectionError("WebSocket closed by peer")
            if opcode == 0x9:  # ping -> pong
                pong = bytearray([0x8A, 0x80 | len(data)]) + os.urandom(4)
                self.sock.sendall(bytes(pong))
                continue
            if opcode == 0x1:
                return data.decode("utf-8")

    def call(self, method: str, params: dict | None = None) -> dict:
        self._msg_id += 1
        target_id = self._msg_id
        self._send_text(json.dumps({"id": target_id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self._recv_frame())
            if msg.get("id") == target_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error calling {method}: {msg['error']}")
                return msg.get("result", {})

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def find_browser_exe() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    raise FileNotFoundError("Neither Chrome nor Edge executable was found.")


def wait_for_url(url: str, timeout_s: float = 35.0) -> str:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            last_err = e
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {url} (last error: {last_err})")


def main() -> None:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    browser_exe = find_browser_exe()
    tmp_profile = Path(tempfile.mkdtemp(prefix="ra_dash_cdp_"))

    st_proc = None
    br_proc = None
    cdp = None

    try:
        print("=" * 80)
        print("LAUNCHING LIVE STREAMLIT SERVER: streamlit run dashboard/app.py")
        print("=" * 80)
        st_cmd = [
            sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
            "--server.port", "8517",
            "--server.address", "127.0.0.1",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ]
        st_proc = subprocess.Popen(
            st_cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        try:
            health = wait_for_url("http://127.0.0.1:8517/_stcore/health", timeout_s=40.0).strip()
        except Exception:
            if st_proc.stdout is not None:
                try:
                    out_txt = st_proc.stdout.read() if st_proc.poll() is not None else ""
                    if out_txt:
                        print("Streamlit process output:\n", out_txt)
                except Exception:
                    pass
            raise
        print(f"✅ Streamlit server live at http://127.0.0.1:8517 (health='{health}')")

        br_cmd = [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--hide-scrollbars",
            "--remote-debugging-port=9237",
            "--remote-allow-origins=*",
            f"--user-data-dir={tmp_profile}",
            "--window-size=1600,1500",
            "about:blank",
        ]
        br_proc = subprocess.Popen(br_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        targets_raw = wait_for_url("http://127.0.0.1:9237/json", timeout_s=20.0)
        targets = json.loads(targets_raw)
        page_target = next(t for t in targets if t.get("type") == "page")
        cdp = SimpleCDPClient(page_target["webSocketDebuggerUrl"])
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")

        for sec_num, filename, label in SECTIONS_TO_CAPTURE:
            cdp.call("Emulation.setDeviceMetricsOverride", {
                "width": 1560, "height": 1400, "deviceScaleFactor": 1.5, "mobile": False,
            })
            url = f"http://127.0.0.1:8517/?section={sec_num}"
            cdp.call("Page.navigate", {"url": url})

            # Wait until Streamlit app container renders, status spinner finishes, and charts populate
            ready = False
            t0 = time.time()
            while time.time() - t0 < 25.0:
                time.sleep(0.6)
                js_check = """
                (() => {
                    const app = document.querySelector('[data-testid="stAppViewContainer"]');
                    if (!app) return {ok: false};
                    const running = document.querySelector('[data-testid="stStatusWidget"]');
                    const skeletons = document.querySelectorAll('[data-testid="stSkeleton"], .stSkeleton').length;
                    const plots = document.querySelectorAll('.js-plotly-plot').length;
                    const txtLen = app.innerText ? app.innerText.length : 0;
                    return {ok: (!running && skeletons === 0 && txtLen > 450 && plots > 0), plots, skeletons, txtLen};
                })()
                """
                eval_res = cdp.call("Runtime.evaluate", {"expression": js_check, "returnByValue": True})
                val = eval_res.get("result", {}).get("value", {})
                if val.get("ok"):
                    ready = True
                    break

            time.sleep(1.5)  # Allow Plotly WebGL/SVG labels to settle cleanly

            # Measure full content height so entire section is captured cleanly
            h_eval = cdp.call("Runtime.evaluate", {
                "expression": """
                (() => {
                    const el = document.querySelector('[data-testid="stMainBlockContainer"]')
                               || document.querySelector('.block-container')
                               || document.body;
                    return Math.min(2600, Math.max(1500, Math.ceil(el.scrollHeight + 120)));
                })()
                """,
                "returnByValue": True,
            })
            full_h = int(h_eval.get("result", {}).get("value", 1500))
            cdp.call("Emulation.setDeviceMetricsOverride", {
                "width": 1560, "height": full_h, "deviceScaleFactor": 1.5, "mobile": False,
            })
            time.sleep(0.6)

            shot = cdp.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
            png_bytes = base64.b64decode(shot["data"])
            out_path = SCREENSHOT_DIR / filename
            out_path.write_bytes(png_bytes)
            print(f"  📸 Section {sec_num} ({label:<38s}) -> {out_path.name} ({len(png_bytes)//1024:,} KB, height={full_h}px, ready={ready})")

        print("\n✅ All 7 live Streamlit dashboard screenshots captured successfully!")

    finally:
        if cdp is not None:
            cdp.close()
        for p in (br_proc, st_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()
        shutil.rmtree(tmp_profile, ignore_errors=True)


if __name__ == "__main__":
    main()
