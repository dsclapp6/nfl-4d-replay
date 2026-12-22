"""Does the page hold up? At several widths, before and after the call appears, it checks that nothing scrolls sideways and
every button is on the screen. Then it wanders: cancels at different moments, presses twice, reloads halfway, and
breaks a file or the engine. Each time the page must say one plain sentence and still work. Last, it lets the sample run
to its end twice and reads the call.

    pip install -r requirements-demo.txt && playwright install chromium webkit
    python tools/check_page.py                   # or one part: chromium, webkit, wander, sample
"""
import functools
import http.server
import multiprocessing
import sys
import threading
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parent.parent / "web"
SIZES = [(320, 568), (390, 844), (768, 1024), (844, 390), (1280, 800)]
GPU = ["--enable-gpu"] + ["--use-angle=metal"] * (sys.platform == "darwin")     # drawn in software, the replay freezes the page
ACT = "document.body.dataset.act"
WIDE = "Math.max(innerWidth, visualViewport.width, document.documentElement.scrollWidth, document.body.scrollWidth)"
STEP = "([...document.querySelectorAll('[data-step]')].find((d) => !d.hidden)?.dataset.step ?? 'clip')"
OFF = """[...document.querySelectorAll('#tool button, .words button, #reload')].filter((b) => {
  const r = b.getBoundingClientRect(), hidden = getComputedStyle(b).visibility === 'hidden';
  return r.width && !hidden && r.top < innerHeight && (r.left < 0 || r.top < 0 || r.right > %d + .5 || r.bottom > %d + .5);
}).map((b) => b.id || b.textContent.trim())"""
SAID = {"The sample did not load. Check your connection.", "Something broke on our side."}      # all a visitor may read here


class Server(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_): pass

    def end_headers(self):                        # the page only runs with the headers it is published with
        for line in (WEB / "_headers").read_text().split("\n/engine")[0].splitlines()[1:]:
            self.send_header(*line.strip().split(": ", 1))
        super().end_headers()

    def copyfile(self, *a):
        try:
            super().copyfile(*a)
        except (BrokenPipeError, ConnectionResetError):       # the page cancelled a download, as it should
            pass


def wait(page, js, seconds=120):                  # Playwright's own wait uses eval, which the page's headers forbid
    end = time.time() + seconds
    while not page.evaluate(js):
        assert time.time() < end, f"waited {seconds} s for {js}: {page.inner_text('body')[-300:]}"
        time.sleep(.05)


def layout(kind, open_page):
    bad = 0
    for size in SIZES:
        page = open_page(viewport=dict(width=size[0], height=size[1]), is_mobile=size[0] < 1000, has_touch=size[0] < 1000)

        def check(where):
            nonlocal bad
            wide, off = page.evaluate(WIDE), page.evaluate(OFF % size)
            ok = wide <= size[0] and not off
            bad += not ok
            print(f"{'ok' if ok else 'BAD':4}{kind:9}{size[0]:5} px  {where:20}{wide:.0f} px wide{'  off the screen: ' + ', '.join(off) if off else ''}", flush=True)

        wait(page, ACT + " !== 'load'")
        check("before the call")
        wait(page, ACT + " === 'call'")
        check("after the call")
        page.click("#sample")
        wait(page, "!document.getElementById('film').hidden")
        check("reading the sample")
        tall = page.evaluate("document.getElementById('film').getBoundingClientRect().height")
        if tall < 150:
            bad += 1
            print(f"BAD {kind} {size[0]} px  the picture is only {tall:.0f} px tall")
        page.click("#cancel")
        wait(page, STEP + " === 'clip'")
        page.route("**/sample/*", lambda r: r.abort())
        page.click("#sample")
        wait(page, STEP + " === 'stopped'")
        check("stopped")
        page.context.close()
    return bad


def wander(kind, open_page):
    bad = 0

    def expect(what, ok, page):
        nonlocal bad
        bad += not ok
        print(f"{'ok' if ok else 'BAD':4}{what}{'' if ok else ': ' + page.inner_text('body')[-200:]}", flush=True)

    def stopped(page):
        wait(page, STEP + " === 'stopped'")
        return page.inner_text("#why") in SAID

    page = open_page()
    wait(page, ACT + " === 'call'")
    for wanted in ("Starting", "Reading the clips"):                 # cancel at once, then while reading
        page.click("#sample")
        wait(page, f"document.getElementById('doing').textContent === '{wanted}'")
        page.click("#cancel")
        time.sleep(3)
        expect(f"cancel during '{wanted}' stays cancelled", page.evaluate(STEP) == "clip", page)
    page.evaluate("sample.click(); sample.click()")
    wait(page, "!document.getElementById('film').hidden")
    page.click("#cancel")
    time.sleep(3)
    expect("cancel after pressing twice stays cancelled", page.evaluate(STEP) == "clip", page)
    page.click("#sample")
    wait(page, "!document.getElementById('film').hidden")
    page.reload()
    wait(page, ACT + " === 'call'")
    expect("reload halfway opens on the real dive", page.evaluate(STEP) == "clip" and page.inner_text("#verdict").upper() == "TOO CLOSE", page)

    for what, path, how in (("a missing clip", "**/sample/slow.mp4", lambda r: r.fulfill(status=404, body="Not found")),
                            ("a garbled list", "**/sample/sample.json", lambda r: r.fulfill(body="<html>")),
                            ("a garbled engine", "**/replay4d.zip", lambda r: r.fulfill(body="nonsense")),
                            ("no engine", "**/engine.js", lambda r: r.abort()),
                            ("no networks", "**/net.js", lambda r: r.abort())):
        page.route(path, how)
        page.click("#sample")
        expect(f"{what} says one plain sentence", stopped(page), page)
        page.unroute(path)
        page.click("#close")
        expect("  and Close goes back", page.evaluate(STEP) == "clip", page)
    page.context.close()

    for what, block, address, said in (("no 3D code", "**/replay.js", "", "The replay did not load."), ("no play", "**/nothing", "?play=no-such-play", "There is no such play."),
                                       ("a garbled play", "**/plays/*.json", "", "The replay did not load.")):
        page = open_page(address=address, before=lambda p: p.route(block, lambda r: r.fulfill(body="{", content_type="application/json")))
        wait(page, "document.getElementById('loading').className === 'failed'")
        expect(f"{what} says: {said}", page.inner_text("#loading span") == said, page)
        page.unroute(block)
        page.click("#reload")
        wait(page, ACT + " === 'call'")
        expect("  and Try again works", True, page)
        page.context.close()
    return bad


def sample(kind, open_page):
    page, bad = open_page(), 0
    wait(page, ACT + " === 'call'")
    page.click("#sample")                                             # given up halfway through the engine's work
    wait(page, "document.getElementById('doing').textContent === 'Finding the runner'", 600)
    page.click("#cancel")
    for turn in ("after cancelling", "again after Start over"):
        began = time.time()
        page.click("#sample")
        wait(page, STEP + " !== 'work'", 900)
        wait(page, ACT + " === 'call'")
        said = page.inner_text("#verdict")
        ok = page.evaluate(STEP) == "clip" and said.upper() == "TOUCHDOWN"
        bad += not ok
        print(f"{'ok' if ok else 'BAD':4}the sample, {turn}: {said} {page.inner_text('#margin')} ({time.time() - began:.0f} s)", flush=True)
        if not ok:
            break
        page.click("#again")
        wait(page, "!document.body.classList.contains('own') && " + ACT + " === 'call'")
    page.context.close()
    return bad


def part(name):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Server, directory=WEB))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        kind = p.webkit if name == "webkit" else p.chromium
        browser, errors = kind.launch(args=GPU if kind is p.chromium else []), []

        def open_page(address="", before=None, **options):
            page = browser.new_context(service_workers="block", **options).new_page()
            page.on("pageerror", lambda e: (errors.append(e), print("BAD page error:", e, flush=True)))
            if before:
                before(page)
            page.goto(f"http://127.0.0.1:{server.server_port}/{address}")
            return page

        bad = (globals()[name] if name in ("wander", "sample") else layout)(name, open_page) + len(errors)
        browser.close()
    print(f"{name}: {f'{bad} bad' if bad else 'all fine'}", flush=True)
    raise SystemExit(bool(bad))


def main():
    parts = [multiprocessing.Process(target=part, args=(n,)) for n in sys.argv[1:] or ("chromium", "webkit", "wander", "sample")]
    for p in parts:
        p.start()
    for p in parts:
        p.join()
    raise SystemExit(any(p.exitcode for p in parts))


if __name__ == "__main__":
    main()
