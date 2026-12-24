"""Does the website hold up? In three browsers and five sizes: nothing scrolls sideways, the demo fits, the wipe and the camera work,
both shots play to their end, the keyboard works, and a missing file is said in words.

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
READY = "document.getElementById('wait').hidden && video.readyState > 1 && !!document.querySelector('[data-camera][aria-pressed=true]')"
WIPE = "+handle.getAttribute('aria-valuenow')"
LOOSE = "stage.classList.contains('loose')"
# The clip this check blocks, Safari's engine noting that the last clip was let go, and the style that Playwright adds to take a picture there.
KNOWN = "clips/", "WebKitBlobResource error 1", "Refused to apply a stylesheet"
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
        page.evaluate("moment.click()")
        said = wait(page, "video.paused && !video.seeking && goal.textContent.includes('short to') && goal.textContent")
        wide = page.evaluate("document.documentElement.scrollWidth")
        expect(f"{w} px: {wide:.0f} px wide, says {said}", wide <= w)
        if w == 1280:
            tall = page.evaluate("controls.getBoundingClientRect().bottom - demo.getBoundingClientRect().top")
            expect(f"the demo is {tall:.0f} px tall and fits under the bar", tall < 800 - 56)
        page.context.close()

    page = open_page(viewport=dict(width=1280, height=800))
    wait(page, READY)
    wait(page, "video.paused && !video.seeking")
    expect("the opening stops at the marked moment and asks", not page.evaluate("ask.hidden") and page.evaluate("answer.hidden"))
    held = page.evaluate("video.currentTime")
    page.click("[data-said=touchdown]")
    crossed = [wait(page, "handle.getAttribute('aria-valuenow') < 40 && video.currentTime")]
    wait(page, "!answer.hidden && !video.seeking")
    said = page.evaluate("verdict.textContent")
    expect(f"the call is answered after the wipe: {said}", said == "Touchdown" and crossed == [held] and page.evaluate("yours.textContent") == "You said touchdown.")
    page.click("[data-rule=college]")
    wait(page, f"!video.seeking && Math.abs(video.currentTime - {held}) < .001 && goal.textContent.startsWith('11 cm short to 21')", 5)
    expect("college rules give the other answer", page.evaluate("verdict.textContent") == "Too close to call")
    ends = [page.evaluate(f"(() => {{ slip.value = {v}; slip.dispatchEvent(new Event('input')); return goal.textContent; }})()") for v in (-1, 1)]
    expect(f"the ball can be moved from {ends[0]} to {ends[1]}", ends == ["11 cm short of the goal line", "21 cm past the goal line"])
    page.click("#moment")
    page.evaluate("document.activeElement.blur()")
    page.keyboard.press("ArrowRight")
    wait(page, "!video.seeking && slip.value === '0' && goal.textContent.includes(' to ')")
    looks = []
    for view in ("goal", "above", "pylon"):
        page.click(f"[data-view={view}]")
        time.sleep(2)
        looks.append(page.screenshot(animations="allow", caret="initial"))
    expect("another moment puts it back, and the three views differ", len(set(looks)) == 3)
    page.evaluate("(() => { document.querySelector('[data-rule=nfl]').click(); slip.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })); slip.value = 1; slip.dispatchEvent(new Event('input')); })()")
    time.sleep(2)
    expect("a ball moved while the camera flies stays there", page.evaluate("goal.textContent") == "39 cm past the goal line")
    page.evaluate("video.play()")
    expect("playing on follows the runner and hides the numbers", wait(page, "!video.paused && !document.querySelector('[data-view][aria-pressed=true]') && getComputedStyle(goal).visibility === 'hidden'", 5))
    page.click("#moment")
    page.click("#look")
    wait(page, f"!{LOOSE} && Math.abs(parseFloat(handle.style.left) - {WIPE}) < 1")
    page.context.close()

    page = open_page(viewport=dict(width=1280, height=800))
    wait(page, READY)
    page.click("[data-said='no touchdown']")
    wait(page, "handle.getAttribute('aria-valuenow') < 90")
    page.mouse.click(1100, 600)
    expect("cutting the wipe short still gives the answer", wait(page, "!answer.hidden", 3))
    page.click("#look")
    wait(page, f"!{LOOSE} && Math.abs(parseFloat(handle.style.left) - {WIPE}) < 1")
    for camera in (0, 1):
        page.click(f"[data-camera='{camera}']")
        wait(page, f"document.querySelector('[data-camera=\"{camera}\"]').ariaPressed === 'true' && document.getElementById('wait').hidden")
        page.evaluate(TO_THE_END)
        wait(page, "played", 40)
        page.click("#moment")
        wait(page, "video.paused && !video.seeking")
        expect(f"shot {camera + 1} to the end, then the marked moment where the bar stands", page.evaluate("(() => { const m = moment.getBoundingClientRect(), b = document.querySelector('#track input').getBoundingClientRect(); return Math.abs(m.x + m.width / 2 - b.x - 8 - (b.width - 16) * video.currentTime / video.duration) < 12; })()"))

    page.evaluate("demo.scrollIntoView({ behavior: 'instant' })")
    box = page.evaluate("(() => { const b = stage.getBoundingClientRect(); return [b.x, b.y, b.width, b.height]; })()")
    seen = lambda: page.screenshot(clip=dict(x=box[0] + .45 * box[2], y=box[1] + .15 * box[3], width=.28 * box[2], height=.7 * box[3]), animations="allow", caret="initial")      # the replay's side, clear of the buttons and the numbers
    at = lambda u, v: (box[0] + u * box[2], box[1] + v * box[3])
    page.mouse.move(*at(.5, .5))
    page.mouse.down()
    page.mouse.move(*at(.2, .5), steps=5)
    page.mouse.up()
    time.sleep(.3)
    expect("dragging the handle wipes", abs(wait(page, WIPE) - 20) < 3 and not page.evaluate(LOOSE))
    page.mouse.move(*at(.1, .4))
    page.mouse.down()
    page.mouse.move(*at(.3, .4), steps=5)
    page.mouse.up()
    time.sleep(.3)
    expect("and so does dragging the real clip", abs(page.evaluate(WIPE) - 30) < 3 and not page.evaluate(LOOSE))
    page.focus("#handle")
    page.keyboard.press("ArrowRight")
    time.sleep(.2)
    expect("the arrow keys wipe", abs(page.evaluate(WIPE) - 35) < 3)
    locked = seen()
    page.mouse.move(*at(.6, .3))
    page.mouse.down()
    page.mouse.move(*at(.8, .35), steps=8)
    page.mouse.up()
    time.sleep(2.2)
    first = seen()
    expect("dragging the replay lets go of the camera", page.evaluate(LOOSE) and first != locked)
    page.mouse.move(*at(.5, .5))
    page.mouse.wheel(0, -300)
    time.sleep(1)
    near = seen()
    expect("the wheel zooms and the page stays", near != first and page.evaluate("Math.abs(stage.getBoundingClientRect().y - " + str(box[1]) + ") < 1"))
    page.focus("#replay")
    page.keyboard.press("ArrowLeft")
    time.sleep(.5)
    expect("the arrow keys turn it", seen() != near)
    page.click("#look")
    wait(page, f"Math.abs(parseFloat(handle.style.left) - {WIPE}) < 1")
    time.sleep(.3)
    expect("back to the clip gives the same picture as before", seen() == locked and not page.evaluate(LOOSE))
    page.evaluate("solid.value = .9; solid.dispatchEvent(new Event('input'))")
    time.sleep(.3)
    expect("see through fades the players", seen() != locked)
    page.evaluate("document.activeElement.blur()")
    then = page.evaluate("video.currentTime")
    page.keyboard.press("ArrowRight")
    time.sleep(.5)
    after = page.evaluate("video.currentTime")
    page.keyboard.press("ArrowLeft")
    time.sleep(.5)
    expect("elsewhere the arrow keys step the film one frame each way", .02 < after - then < .05 and abs(page.evaluate("video.currentTime") - then) < .01)
    page.keyboard.press("Space")
    time.sleep(.3)
    expect("space plays", not page.evaluate("video.paused"))
    page.evaluate("[0, 1, 0, 1, 0].forEach((i) => document.querySelector(`[data-camera='${i}']`).click())")
    time.sleep(3)
    expect("picking shots in a hurry ends on the last one", page.evaluate("document.querySelector('[data-camera=\"0\"]').ariaPressed === 'true' && document.getElementById('wait').hidden"))
    if kind == "chromium":
        for what in ("lined up", "with a loose camera"):
            page.evaluate("if (video.paused) video.play()")
            fps = page.evaluate(SPEED)
            expect(f"{fps:.0f} frames a second, {what}", fps > 55)
            page.click("#look")
            time.sleep(1.5)
    page.route("**/clips/*", lambda r: r.abort())
    page.click("[data-camera='1']")
    wait(page, "document.getElementById('wait').textContent.startsWith('This clip did not load')")
    page.unroute("**/clips/*")
    page.click("[data-camera='0']")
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
