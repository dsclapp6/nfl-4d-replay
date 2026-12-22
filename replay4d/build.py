"""One command: from marked footage to the 3D replay in your browser.

    python -m replay4d.build footage/my-play/play.json     rebuild what has changed, then open the replay
    python -m replay4d.build                               open the website with the plays that come with the project

Steps whose results are newer than everything they were made from are skipped.
"""
import functools
import http.server
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"


def run(module, args, makes, needs):
    """Run one step in its own process unless its results are up to date."""
    if makes and all(Path(m).exists() for m in makes) and min(Path(m).stat().st_mtime for m in makes) >= max(Path(n).stat().st_mtime for n in needs):
        print(f"{module}: up to date", flush=True)
        return
    print(f"{module}:", flush=True)
    if subprocess.run([sys.executable, "-m", f"replay4d.{module}", *map(str, args)]).returncode:
        raise SystemExit(f"stopped: the {module} step failed")


def build(path):
    from replay4d import export, video             # here, so that opening a finished replay needs nothing installed
    folder = path.parent
    bases = [folder / name for name in video.read_play(path)["shots"]]
    made = lambda kind: [Path(f"{b}.{kind}") for b in bases]
    clicks = [sorted(folder.glob(f"{b.name}.f*[0-9].clicks.json")) for b in bases]
    for b, c in zip(bases, clicks):
        if not Path(f"{b}.mp4").exists():
            raise SystemExit(f"{b}.mp4 is missing")
        if not c:
            raise SystemExit(f"{b.name} has no marked frame yet; make one with: python -m replay4d.click {b}.mp4 --frame <frame>")
    calibs = [[Path(str(c).replace(".clicks.", ".calib.")) for c in cs] for cs in clicks]
    run("calib", sum(clicks, []), sum(calibs, []), sum(clicks, []))
    for b, c in zip(bases, calibs):
        run("track", c, [f"{b}.track.npz"], c)
        run("people", [f"{b}.mp4"], [f"{b}.people.npz"], [f"{b}.mp4"])
    run("ball", [path], made("ball.npz"), [path])
    solved = [folder / "sync.json", folder / "bodies.npz"]
    measured = made("track.npz") + made("ball.npz") + made("people.npz")
    if not solved[1].exists() or solved[1].stat().st_mtime < max(m.stat().st_mtime for m in measured):
        run("sync", [path], [], [])                # body.py fine-tunes sync.json, so the two always run together
        run("body", [path], [], [])
    run("call", [path], [folder / "call.json"], solved)
    return export.main(path)


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def view(name):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=WEB))
    url = f"http://127.0.0.1:{server.server_port}/{name and f'?play={name}'}"
    print(f"\n{url}\nCtrl+C to stop", flush=True)
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    if any(a.startswith("-") for a in sys.argv[1:]):
        sys.exit(__doc__)
    view(build(Path(sys.argv[1])) if len(sys.argv) > 1 else "")
