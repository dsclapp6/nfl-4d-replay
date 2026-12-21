"""Does the page fit a phone? Opens the site at several widths, picks a clip before and after the call appears, and
checks that nothing scrolls sideways, that every button of the marking tool is on the screen, that the clip is big
enough to mark and that pressing the middle of a dot moves that dot.

    pip install -r requirements-demo.txt && playwright install chromium webkit
    python tools/check_page.py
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
GPU = ["--enable-gpu"] + ["--use-angle=metal"] * (sys.platform == "darwin")     # drawn in software, the replay freezes the page
ACT = "document.body.dataset.act"
WIDE = "Math.max(innerWidth, visualViewport.width, document.documentElement.scrollWidth, document.body.scrollWidth)"
STEP = "[...document.querySelectorAll('[data-step]')].find((d) => !d.hidden)?.dataset.step"
OFF = """[...document.querySelectorAll('#tool :is(button:not(.handle), .button, select, input[type=range])')].filter((b) => {
  const r = b.getBoundingClientRect();
  return r.width && (r.left < 0 || r.top < 0 || r.right > %d + .5 || r.bottom > %d + .5);
}).map((b) => b.id || b.textContent.trim())"""

DOTS = """[...document.querySelectorAll('.handle')].map((d) => {
  const r = d.getBoundingClientRect();
  return [d.textContent, r.left + r.width / 2, r.top + r.height / 2, d === document.activeElement];
})"""


class Server(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_): pass

    def end_headers(self):                        # the page only runs with the headers it is published with
        for line in (WEB / "_headers").read_text().split("\n/engine")[0].splitlines()[1:]:
            self.send_header(*line.strip().split(": ", 1))
        super().end_headers()


def wait(page, js, seconds=120):                  # Playwright's own wait uses eval, which the page's headers forbid
    end = time.time() + seconds
    while not page.evaluate(js):
        assert time.time() < end, f"waited {seconds} s for {js}: {page.inner_text('body')[-300:]}"
        time.sleep(.05)


def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Server, directory=WEB))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bad = 0

    def check(page, size, where):
        nonlocal bad
        wide, off = page.evaluate(WIDE), page.evaluate(OFF % size)
        ok = wide <= size[0] and not off
        bad += not ok
        print(f"{'ok' if ok else 'BAD':4}{size[0]:5} px  {where:28}{wide:.0f} px wide{'  off the screen: ' + ', '.join(off) if off else ''}", flush=True)

    with sync_playwright() as p:
        for kind in (p.chromium, p.webkit):
            browser = kind.launch(args=GPU if kind is p.chromium else [])
            print(kind.name)
            for size in SIZES:
                for late in (False, True):
                    page = browser.new_page(viewport=dict(width=size[0], height=size[1]), is_mobile=size[0] < 1000, has_touch=size[0] < 1000)
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    wait(page, ACT + " !== 'load'")
                    if late:
                        wait(page, ACT + " === 'call'")
                    when = "after the call" if late else "before it"
                    check(page, size, when)
                    page.set_input_files("#pick", WEB / "sample/live.mp4")
                    wait(page, STEP + " === 'moment'")
                    check(page, size, when + ", moment")
                    page.evaluate("document.getElementById('moment').click()")   # even if a finger couldn't reach it
                    wait(page, STEP + " === 'field'")
                    check(page, size, when + ", field")
                    tall = page.evaluate("(({width, height}) => Math.min(height, width * 9 / 16))(document.getElementById('film').getBoundingClientRect())")
                    if tall < 150:
                        bad += 1
                        print(f"BAD {size[0]:5} px  the clip is only {tall:.0f} px tall")
                    for i, name in enumerate([d[0] for d in page.evaluate(DOTS)]):
                        before = page.evaluate(DOTS)
                        page.mouse.move(*before[i][1:3])
                        page.mouse.down()
                        page.mouse.move(before[i][1] + 5, before[i][2])
                        time.sleep(.2)
                        after = page.evaluate(DOTS)
                        page.mouse.move(*before[i][1:3])
                        page.mouse.up()
                        moved = [a[0] for a, b in zip(after, before) if abs(a[1] - b[1]) > 2]
                        keys = [a[0] for a in after if a[3]]
                        if moved != [name] or keys != [name]:
                            bad += 1
                            print(f"BAD {size[0]:5} px  pressing {name} moves {moved}, and the arrow keys move {keys}")
                    page.close()
            browser.close()
    print(f"{bad} bad" if bad else "everything fits")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
