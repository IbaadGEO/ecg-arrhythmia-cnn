"""Record the README images of the explorer: the replay, threshold, single-beat and "How it works" images.

Set up once, in the same environment as the explorer:
    pip install -r requirements-media.txt
    playwright install chromium      # only if Google Chrome is not installed
Then (the script starts and stops the explorer itself):
    python record_media.py [explorer] [ml-detector] [ml-layers] [ml-decision] [ml-sweep] [threshold] [beat]
With no names, all seven are recorded. The other images come from readme_figures.py and demo.py.
"""
import base64
import io
import re
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from PIL import Image, ImageOps
from playwright.sync_api import Error, sync_playwright

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "docs/media"
SCALE = 1.5  # screen pixels per CSS pixel
# name: caption above the canvas, seconds recorded (before the diagram restarts), width of the image
CANVAS = {
    "explorer": (r"^Replay: ", 15, 1200),
    "ml-detector": (r"^Filter \d+ of 32", 8, 820),
    "ml-layers": (r"^Output of the four blocks", 9, 820),
    "ml-decision": (r"^Score components", 9, 820),
    "ml-sweep": (r"^Abnormal score with each section flattened", 9, 820),
}
THRESHOLDS = (56, 66, 76, 86, 76, 66, 56, 46, 36, 26, 36, 46)  # hundredths; starts at the model's own 0.56


def image(png, width, margin=0, box=None):
    im = Image.open(io.BytesIO(png)).convert("RGB")
    if box:
        im = im.crop([round(v * SCALE) for v in box])
    if margin:
        im = ImageOps.expand(im, round(margin * SCALE), im.getpixel((0, 0)))
    return im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)


def save(frames, times, name, quality):
    path = MEDIA / f"{name}.webp"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=0, quality=quality, method=4)
    print(path.name, frames[0].size, len(frames), "frames", path.stat().st_size // 1024, "KB")


@contextmanager
def explorer():
    """Run the explorer on a free port, and stop it afterwards."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "explorer.py", "--server.headless", "true",
                               "--server.address", "127.0.0.1", "--server.port", str(port)],
                              cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2)
                break
            except OSError:
                if server.poll() is not None:
                    sys.exit("The explorer stopped. Run `streamlit run explorer.py` to see why.")
                time.sleep(0.5)
        else:
            sys.exit("The explorer did not start within a minute.")
        yield f"http://127.0.0.1:{port}/"
    finally:
        server.terminate()
        server.wait()


def launch(p):
    """Google Chrome if it is installed, otherwise the Chromium that Playwright downloads."""
    try:
        return p.chromium.launch(channel="chrome")
    except Error:
        return p.chromium.launch()


def open_app(browser, url, width, height):
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=SCALE)
    page.goto(url)
    page.get_by_text("Whole-recording results").wait_for(timeout=60000)
    page.wait_for_timeout(2500)
    return page


def column(page, first, last):
    """Left, top, right and bottom of the main column from one element to the lowest of another kind, in CSS pixels."""
    tabs = page.get_by_test_id("stTabs").bounding_box()
    top = first.bounding_box()["y"]
    ends = [box["y"] + box["height"] for box in (e.bounding_box() for e in last.all()) if box]
    return tabs["x"] - 8, top - 12, tabs["x"] + tabs["width"] + 8, max(ends) + 12


def select_missed_beat(page):
    page.get_by_role("tab", name="Beat", exact=True).click()
    page.wait_for_timeout(1500)
    page.get_by_text(re.compile("^missed abnormal")).click()
    page.get_by_text("Beat 1 of 32").wait_for()
    page.wait_for_timeout(2500)


def record_canvas(browser, url, name):
    caption, seconds, width = CANVAS[name]
    page = open_app(browser, url, 1300, 1400)
    if name == "ml-sweep":  # the README shows a missed V beat
        select_missed_beat(page)
    page.get_by_role("tab", name="How it works").click()
    diagram = page.locator(".live").filter(has=page.locator(".cap", has_text=re.compile(caption)))
    diagram.wait_for(timeout=30000)
    page.wait_for_timeout(3000)
    diagram.scroll_into_view_if_needed()
    diagram.locator(".again").click()
    page.wait_for_timeout(150)  # let the restarted diagram draw its first frame
    shots = diagram.evaluate("""(root, ms) => new Promise(done => {
        const canvas = root.querySelector('canvas'), out = [], start = performance.now();
        const id = setInterval(() => {
            const t = performance.now() - start;
            if (t > ms) { clearInterval(id); done(out); } else out.push([t, canvas.toDataURL('image/png')]);
        }, 110); })""", seconds * 1000)
    starts = [t for t, _ in shots] + [seconds * 1000]
    times = [max(20, round(b - a)) for a, b in zip(starts, starts[1:])]
    times[-1] = max(times[-1], 1500)
    save([image(base64.b64decode(png.split(",")[1]), width, margin=8) for _, png in shots], times, name, 80)
    page.close()


def record_threshold(browser, url):
    page = open_app(browser, url, 1560, 1300)
    slider, shots, current = page.get_by_role("slider").first, [], THRESHOLDS[0]
    for value in THRESHOLDS:
        slider.focus()
        for _ in range(abs(value - current)):
            page.keyboard.press("ArrowRight" if value > current else "ArrowLeft")
        current = value
        page.wait_for_timeout(300)
        shown = slider.get_attribute("aria-valuetext")
        if shown != f"{value / 100:.2f}":
            sys.exit(f"The slider shows {shown}, not {value / 100:.2f}")
        page.wait_for_timeout(1700)
        shots.append((page.screenshot(), column(page, page.get_by_test_id("stMetric").first, page.locator(".chart"))))
    left, top, right, _ = shots[0][1]
    bottom = max(box[3] for _, box in shots)  # the table has one more row at exploratory thresholds
    frames = [image(png, 1000, box=(left, top, right, bottom)) for png, _ in shots]
    save(frames, [1500] + [600] * (len(frames) - 1), "threshold", 82)
    page.close()


def record_beat(browser, url):
    page = open_app(browser, url, 1560, 2000)
    select_missed_beat(page)
    page.get_by_text("Summary", exact=True).click()
    page.wait_for_timeout(2500)
    box = column(page, page.get_by_role("button", name="Previous beat"), page.get_by_test_id("stImage"))
    image(page.screenshot(), 1100, box=box).save(MEDIA / "beat.jpg", quality=88)
    print("beat.jpg")
    page.close()


def main():
    names = sys.argv[1:] or [*CANVAS, "threshold", "beat"]
    if unknown := set(names) - {*CANVAS, "threshold", "beat"}:
        sys.exit(f"Unknown: {', '.join(sorted(unknown))}.")
    with explorer() as url, sync_playwright() as p:
        browser = launch(p)
        for name in names:
            if name in CANVAS:
                record_canvas(browser, url, name)
            else:
                {"threshold": record_threshold, "beat": record_beat}[name](browser, url)
        browser.close()


if __name__ == "__main__":
    main()
