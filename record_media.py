"""Record the README images of the explorer: the replay, threshold, single-beat and "How it works" images.

Needs Google Chrome, the explorer running on port 8501, and:  pip install playwright pillow
    streamlit run explorer.py
    python record_media.py [explorer] [ml-detector] [ml-layers] [ml-decision] [ml-sweep] [threshold] [beat]
With no names, all seven are recorded. The other images come from readme_figures.py and demo.py.
"""
import base64
import io
import re
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

MEDIA = Path(__file__).resolve().parent / "docs/media"
URL = "http://localhost:8501/"
# name: caption above the canvas, seconds recorded (before the diagram restarts), width of the image
CANVAS = {
    "explorer": (r"^Replay: ", 15, 1200),
    "ml-detector": (r"^Filter \d+ of 32", 8, 820),
    "ml-layers": (r"^Output of the four blocks", 9, 820),
    "ml-decision": (r"^Score components", 9, 820),
    "ml-sweep": (r"^Abnormal score with each section flattened", 9, 820),
}
THRESHOLDS = (56, 66, 76, 86, 76, 66, 56, 46, 36, 26, 36, 46)  # hundredths; starts at the model's own 0.56
# Page areas in CSS pixels at a window width of 1560
THRESHOLD_AREA = {"x": 370, "y": 219, "width": 1120, "height": 848}
BEAT_AREA = {"x": 370, "y": 633, "width": 1120, "height": 1014}


def image(png, width):
    im = Image.open(io.BytesIO(png)).convert("RGB")
    return im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)


def save(frames, times, name, quality):
    path = MEDIA / f"{name}.webp"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=0, quality=quality, method=4)
    print(path.name, frames[0].size, len(frames), "frames", path.stat().st_size // 1024, "KB")


def open_app(browser, width, height):
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1.5)
    page.goto(URL)
    page.get_by_text("Whole-recording results").wait_for(timeout=60000)
    page.wait_for_timeout(2500)
    return page


def select_missed_beat(page):
    page.get_by_role("tab", name="Beat", exact=True).click()
    page.wait_for_timeout(1500)
    page.get_by_text(re.compile("^missed abnormal")).click()
    page.get_by_text("Beat 1 of 32").wait_for()
    page.wait_for_timeout(2500)


def record_canvas(browser, name):
    caption, seconds, width = CANVAS[name]
    page = open_app(browser, 1300, 1400)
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
    save([image(base64.b64decode(url.split(",")[1]), width) for _, url in shots], times, name, 80)
    page.close()


def record_threshold(browser):
    page = open_app(browser, 1560, 1300)
    slider, frames, current = page.get_by_role("slider").first, [], THRESHOLDS[0]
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
        frames.append(image(page.screenshot(clip=THRESHOLD_AREA), 1000))
    save(frames, [1500] + [600] * (len(frames) - 1), "threshold", 82)
    page.close()


def record_beat(browser):
    page = open_app(browser, 1560, 2000)
    select_missed_beat(page)
    page.get_by_text("Summary", exact=True).click()
    page.wait_for_timeout(2500)
    image(page.screenshot(clip=BEAT_AREA), 1100).save(MEDIA / "beat.jpg", quality=88)
    print("beat.jpg")
    page.close()


def main():
    names = sys.argv[1:] or [*CANVAS, "threshold", "beat"]
    if unknown := set(names) - {*CANVAS, "threshold", "beat"}:
        sys.exit(f"Unknown: {', '.join(sorted(unknown))}.")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for name in names:
            if name in CANVAS:
                record_canvas(browser, name)
            else:
                {"threshold": record_threshold, "beat": record_beat}[name](browser)
        browser.close()


if __name__ == "__main__":
    main()
