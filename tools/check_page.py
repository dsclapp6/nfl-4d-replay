"""Does the website hold up? In three browsers and five sizes: nothing scrolls sideways, the demo fits, both sides show the
same instant, every clip plays to its end, the keyboard works, and a missing file is said in words.

    pip install -r requirements-demo.txt && playwright install chromium webkit firefox
    python tools/check_page.py                   # or one browser: chromium, webkit, firefox
"""
import functools
import http.server
import sys
import threading
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parent.parent / "web"
SIZES = [(320, 568), (390, 844), (768, 1024), (844, 390), (1280, 800)]
GPU = ["--mute-audio", "--enable-gpu"] + ["--use-angle=metal"] * (sys.platform == "darwin")     # drawn in software, the replay freezes the page
READY = "document.getElementById('wait').hidden && !!document.querySelector('#views [aria-pressed=true]') && document.getElementById('video').readyState > 1"
MEASURED = "!document.getElementById('ruler').hidden && document.getElementById('ruler').textContent"
KNOWN = "clips/", "WebKitBlobResource error 1"     # the clip this check blocks; Safari's engine noting that the last clip was let go
# Has the film come round to its start again, after its last quarter of a second? (Firefox stops when looping is turned off, so it stays on.)
TO_THE_END = """(() => { let peak = 0; window.played = false; video.currentTime = 0; video.play(); const look = () => {
  if (peak > video.duration - .25 && video.currentTime < peak - .5) played = true; else { peak = Math.max(peak, video.seeking ? 0 : video.currentTime); requestAnimationFrame(look); } }; look(); })()"""
SPEED = """(async () => { let n = 0; const from = performance.now(); while (performance.now() - from < 4000) { await new Promise(requestAnimationFrame); n++; } return n / (performance.now() - from) * 1000; })()"""


class Server(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_): pass

    def end_headers(self):                        # the page only runs with the headers it is published with
        for line in (WEB / "_headers").read_text().split("\n\n")[0].splitlines()[1:]:
            if not line.strip().startswith("Strict-Transport"):
                self.send_header(*line.strip().split(": ", 1))
        super().end_headers()

    def copyfile(self, *a):
        try:
            super().copyfile(*a)
        except (BrokenPipeError, ConnectionResetError):       # the page gave up on a clip, as it should
            pass


def wait(page, js, seconds=60):                   # Playwright's own wait uses eval, which the page's headers forbid
    end = time.time() + seconds
    while not (got := page.evaluate(js)):
        assert time.time() < end, f"waited {seconds} s for {js}"
        time.sleep(.05)
    return got


def check(kind, open_page):
    bad = 0

    def expect(what, ok):
        nonlocal bad
        bad += not ok
        print(f"{'ok' if ok else 'BAD':4}{kind:9}{what}", flush=True)

    for w, h in SIZES:
        page = open_page(viewport=dict(width=w, height=h))
        wait(page, READY)
        page.click("#moment")
        said = wait(page, MEASURED)
        wide = page.evaluate("document.documentElement.scrollWidth")
        expect(f"{w} px: {wide:.0f} px wide, measures {said}", wide <= w)
        if w == 1280:
            tall = page.evaluate("facts.getBoundingClientRect().bottom - demo.getBoundingClientRect().top")
            expect(f"the demo is {tall:.0f} px tall and fits under the bar", tall < 800 - 56)
        page.context.close()

    page = open_page(viewport=dict(width=1280, height=800))
    wait(page, READY)
    for clip in (0, 1, 2, 3):
        before = page.evaluate("video.src")
        page.click(f"#clips li:nth-child({clip + 1}) button")
        wait(page, f"video.src !== '{before}' && video.readyState > 1 && !video.paused")
        for camera in range(page.evaluate("document.querySelectorAll('[data-camera]').length")):
            before = page.evaluate("video.src")
            page.click(f"[data-camera='{camera}']")
            wait(page, f"video.src !== '{before}' && video.readyState > 1 && !!document.querySelector('[data-camera=\\'{camera}\\'][aria-pressed=true]') && document.getElementById('wait').hidden")
            page.evaluate(TO_THE_END)
            wait(page, "played", 40)
        page.evaluate("video.pause(); video.currentTime = 0")
        time.sleep(.5)
        expect("  the call waits for the moment that decides it", page.evaluate("ruler.hidden") or page.evaluate("mark.hidden"))
        page.click("#moment")
        wait(page, "!mark.hidden && video.paused && !video.seeking")
        expect(f"play {clip + 1}, all cameras to the end, then: {wait(page, MEASURED)}", page.evaluate("video.paused"))
        expect("  the timeline names that moment where the bar stands", page.evaluate("(() => { const m = mark.getBoundingClientRect(), b = document.querySelector('input[type=range]').getBoundingClientRect(); return Math.abs(m.x + m.width / 2 - b.x - 8 - (b.width - 16) * video.currentTime / video.duration) < 3; })()"))
        for view in ("broadcast", "goal", "above", "ball"):
            page.click(f"[data-view={view}]")
            expect(f"  {view} view keeps the measured moment", page.evaluate(f"document.querySelector('[data-view={view}]').ariaPressed === 'true'"))
        page.focus("#replay")
        page.keyboard.press("ArrowLeft")
        expect("  the arrow keys turn the replay", not page.evaluate("document.querySelector('#views [aria-pressed=true]')"))
        page.evaluate("document.activeElement.blur()")
        at = page.evaluate("video.currentTime")
        page.keyboard.press("ArrowRight")
        time.sleep(.5)
        after = page.evaluate("video.currentTime")
        page.keyboard.press("ArrowLeft")
        time.sleep(.5)
        expect("  and elsewhere step the film one frame each way",
               .02 < after - at < .05 and abs(page.evaluate("video.currentTime") - at) < .01)
    page.keyboard.press("Space")
    expect("space plays", not page.evaluate("video.paused"))
    page.evaluate("[...document.querySelectorAll('#clips button')].at(-1).click(); document.querySelector('[data-camera=\"0\"]').click()")
    time.sleep(3)
    expect("a play and then a camera, quickly: both are kept", page.evaluate("document.querySelector('#clips li:last-child button').ariaPressed === 'true' && document.querySelector('[data-camera=\"0\"]').ariaPressed === 'true' && !video.paused && facts.textContent.includes('No touchdown')"))
    page.evaluate("[...document.querySelectorAll('#clips button')].forEach((b) => b.click())")
    page.evaluate("document.querySelector('#clips button').click()")
    time.sleep(3)
    expect("picking every play at once ends on the last one", page.evaluate("document.querySelector('#clips button').ariaPressed === 'true' && facts.textContent.includes('Undetermined') && wait.hidden"))
    if kind == "chromium":
        page.evaluate("demo.scrollIntoView(); if (video.paused) video.play()")
        fps = page.evaluate(SPEED)
        expect(f"{fps:.0f} frames a second while playing", fps > 55)
    page.route("**/clips/*", lambda r: r.abort())
    page.click("[data-camera='0']")
    wait(page, "document.getElementById('wait').textContent.startsWith('This clip did not load')")
    page.unroute("**/clips/*")
    page.click("[data-camera='1']")
    wait(page, "document.getElementById('wait').hidden")
    expect("a missing clip is said in words, and the next pick works", True)
    page.context.close()
    return bad


def part(kind):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Server, directory=WEB))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        browser, errors = getattr(p, kind).launch(args=GPU if kind == "chromium" else []), []

        def open_page(**options):
            page = browser.new_context(service_workers="block", **options).new_page()
            page.on("pageerror", lambda e: (errors.append(e), print("BAD page error:", e, flush=True)))
            page.on("console", lambda m: m.type == "error" and not any(known in str(m.location) + m.text for known in KNOWN) and (errors.append(m), print("BAD console:", m.text, flush=True)))
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            return page

        bad = check(kind, open_page) + len(errors)
        browser.close()
    print(f"{kind}: {f'{bad} bad' if bad else 'all fine'}", flush=True)
    server.shutdown()
    return bad


if __name__ == "__main__":
    # One browser at a time: three at once slow each other down.
    sys.exit(any([part(kind) for kind in sys.argv[1:] or ("chromium", "webkit", "firefox")]))
