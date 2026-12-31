"""Record a real browser session of the running Gradio app as an MP4 demo.

Unlike a slide deck, every frame comes from ``Page.captureScreenshot`` on the
live application while a user types two questions, clicks the run button, waits
for GPU inference, and observes the accepted and abstained results.

Prerequisites (local Windows demo machine):
  1. Start the app:  python app.py          (http://127.0.0.1:7860)
  2. Start Chrome with remote debugging, e.g.:
     chrome --headless=new --disable-gpu --disable-extensions --no-first-run
            --remote-debugging-port=9223 --remote-allow-origins=*
            --user-data-dir=<profile-dir> --window-size=1600,1000
            http://127.0.0.1:7860
  3. python scripts/record_live_demo.py

The final silent video is 1600x1000, 10 fps, about 30 seconds.
"""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import imageio_ffmpeg
from PIL import Image
import requests
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "TrustPath_KGQA_DEMO.mp4"


class Browser:
    def __init__(self, port: int = 9223):
        pages = requests.get(f"http://127.0.0.1:{port}/json", timeout=10).json()
        page = next(p for p in pages if p.get("type") == "page" and "127.0.0.1:7860" in p.get("url", ""))
        self.ws = connect(page["webSocketDebuggerUrl"], max_size=30_000_000)
        self.seq = 0

    def call(self, method: str, params: dict | None = None) -> dict:
        self.seq += 1
        self.ws.send(json.dumps({"id": self.seq, "method": method, "params": params or {}}))
        while True:
            message = json.loads(self.ws.recv())
            if message.get("id") == self.seq:
                if "error" in message:
                    raise RuntimeError(f"CDP {method}: {message['error']}")
                return message.get("result", {})

    def js(self, expression: str):
        result = self.call(
            "Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True}
        )
        return result.get("result", {}).get("value")


class Recorder:
    def __init__(self, browser: Browser, fps: float = 10.0):
        self.browser = browser
        self.fps = fps
        self.frames: list[tuple[float, bytes]] = []
        self.start = time.monotonic()

    def grab(self) -> None:
        result = self.browser.call(
            "Page.captureScreenshot", {"format": "jpeg", "quality": 86, "fromSurface": True}
        )
        self.frames.append((time.monotonic() - self.start, base64.b64decode(result["data"])))

    def hold(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while for_now() < end:
            self.grab()
            time.sleep(max(0.0, min(0.08, end - for_now())))

    def wait_for_text(self, needle: str, timeout: float = 20.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.hold(0.18)
            if self.browser.js(f"document.body.innerText.includes({json.dumps(needle)})"):
                return
        raise TimeoutError(f"Timed out waiting for page text: {needle}")

    def click(self, x: float, y: float) -> None:
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            params = {"type": kind, "x": x, "y": y}
            if kind != "mouseMoved":
                params.update({"button": "left", "clickCount": 1})
            self.browser.call("Input.dispatchMouseEvent", params)

    def center_of(self, expression: str) -> tuple[float, float]:
        value = self.browser.js(
            "(()=>{const e=" + expression + ";const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()"
        )
        return float(value["x"]), float(value["y"])

    def type_text(self, text: str, chunk: int = 6, pause: float = 0.045) -> None:
        for i in range(0, len(text), chunk):
            self.browser.call("Input.insertText", {"text": text[i : i + chunk]})
            self.hold(pause)

    def render(self, out: Path) -> None:
        if not self.frames:
            raise RuntimeError("No frames recorded")
        stamps = [t for t, _ in self.frames]
        duration = stamps[-1] + 0.35
        timeline = [i / self.fps for i in range(int(duration * self.fps) + 1)]
        # Decode once and reuse for the nearest real capture (no synthetic slides).
        decoded = [(t, Image.open(BytesIO(data)).convert("RGB")) for t, data in self.frames]
        width, height = decoded[0][1].size
        writer = imageio_ffmpeg.write_frames(
            str(out),
            (width, height),
            fps=self.fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            output_params=["-crf", "21", "-preset", "medium", "-movflags", "+faststart"],
            macro_block_size=1,
        )
        writer.send(None)
        idx = 0
        for target in timeline:
            while idx + 1 < len(decoded) and decoded[idx + 1][0] <= target:
                idx += 1
            writer.send(decoded[idx][1].tobytes())
        writer.close()
        print(
            f"wrote {out} size={width}x{height} fps={self.fps} "
            f"duration={len(timeline)/self.fps:.2f}s captures={len(self.frames)}"
        )


def for_now() -> float:
    return time.monotonic()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--port", type=int, default=9223)
    args = ap.parse_args()

    b = Browser(args.port)
    b.call("Emulation.setDeviceMetricsOverride", {"width": 1600, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
    b.call("Page.reload", {"ignoreCache": True})
    time.sleep(4)
    rec = Recorder(b)
    rec.start = time.monotonic()
    rec.hold(1.6)  # live UI is visible without any title card

    textarea = "document.querySelector('textarea')"
    run_button = "[...document.querySelectorAll('button')].find(b=>b.innerText.includes('运行 TrustPath'))"

    # ---- Live example 1: type, click, wait for actual GPU inference, accepted ----
    x, y = rec.center_of(textarea)
    rec.click(x, y)
    b.js("document.querySelector('textarea').focus();document.querySelector('textarea').select();true")
    rec.hold(0.25)
    rec.type_text("what genres do the movies acted by [Twiggy] fall under")
    rec.hold(0.7)
    x, y = rec.center_of(run_button)
    rec.click(x, y)
    rec.wait_for_text("已接受", timeout=25)
    rec.hold(5.5)

    # ---- Live example 2: switch to 3 hops and type a harder question ----
    b.js("document.querySelector('input[type=radio][value=\"3\"]').click(); true")
    rec.hold(0.8)
    x, y = rec.center_of(textarea)
    rec.click(x, y)
    b.js("document.querySelector('textarea').focus();document.querySelector('textarea').select();true")
    rec.hold(0.25)
    rec.type_text("the movies written by the screenwriter of [Gone] starred who")
    rec.hold(0.7)
    x, y = rec.center_of(run_button)
    rec.click(x, y)
    rec.wait_for_text("已拒答", timeout=30)
    rec.hold(6.0)
    rec.hold(0.4)
    b.ws.close()
    rec.render(Path(args.out))


if __name__ == "__main__":
    main()
