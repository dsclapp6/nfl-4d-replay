// Runs the project's own Python (replay4d/browser.py) inside the browser with Pyodide.
import { loadPyodide } from './engine/pyodide.mjs';
import { counted } from './counted.js';

const GLUE = `
import json, sys
from types import SimpleNamespace
import numpy as np
from js import askNet, tell
sys.path.insert(0, "/app")
from replay4d import people


class Net:
    """Stands in for an ONNX Runtime session: sends the input to net.js and waits for the answer."""
    SHAPES = dict(people=[1, 3, 416, 416], joints=[1, 3, 256, 192], depth=[1, 256, 256, 3])

    def __init__(self, name):
        self.name = name

    def get_inputs(self):
        return [SimpleNamespace(shape=self.SHAPES[self.name])]

    def run(self, _, feeds):
        (x,) = feeds.values()
        got = askNet(self.name, np.ascontiguousarray(x, np.float32).ravel(), list(x.shape))
        flat, out, at = np.asarray(got.data.to_py()), [], 0
        for shape in json.loads(got.shapes):
            n = int(np.prod(shape))
            out.append(flat[at:at + n].reshape(shape))
            at += n
        return out


people.session = lambda name, gpu: Net({"yolox_m": "people"}.get(name, "joints"))
from replay4d import browser
browser.HOME.mkdir(exist_ok=True)
finder = browser.Near()
report = lambda f, share, kp, score: tell(json.dumps(dict(frame=int(f), share=share, kp=kp, score=score)))


def run(fn, args, films):
    """Answers in JSON. SystemExit is how this project says in words that it cannot go on."""
    args = json.loads(args)
    if films is not None:
        args.insert(1 if fn == "add_shot" else 0, [bytes(f) for f in films.to_py()])
    args += dict(find_carrier=[finder, report], rebuild=[finder, Net("depth"), report]).get(fn, [])
    try:
        return json.dumps(dict(value=getattr(browser, fn)(*args)))
    except SystemExit as e:
        return json.dumps(dict(refused=str(e)))
`;

let id, run;
const flag = new Int32Array(new SharedArrayBuffer(4)), box = new SharedArrayBuffer(12 << 20);

self.tell = (json) => self.postMessage({ id, report: JSON.parse(json) });

self.fetch = counted;                                                       // Pyodide loads its parts with fetch too

async function start() {
  const { port1, port2 } = new MessageChannel();
  self.postMessage({ net: { port: port2, flag, box } }, [port2]);          // the page starts net.js with these
  self.askNet = (name, x, shape) => {
    const view = x.getBuffer('f32');
    new Float32Array(box, 4096, view.data.length).set(view.data);
    view.release();
    Atomics.store(flag, 0, 0);
    port1.postMessage({ name, shape: shape.toJs() });
    if (Atomics.wait(flag, 0, 0, 60000) === 'timed-out') throw new Error('The network did not answer within a minute.');
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(box, 0, flag[0]).slice()));
    if (head.error) throw new Error(head.error);
    const size = head.shapes.reduce((sum, s) => sum + s.reduce((a, b) => a * b, 1), 0);
    return { data: new Float32Array(box, 4096, size).slice(), shapes: JSON.stringify(head.shapes) };
  };
  const py = await loadPyodide({ indexURL: new URL('./engine/', import.meta.url).href,
    stdout: (line) => self.postMessage({ id, say: line.trim() }), stderr: () => {} });
  const [pack] = await Promise.all([counted('replay4d.zip').then((r) => r.arrayBuffer()), py.loadPackage(['numpy', 'scipy', 'opencv-python'], { messageCallback() {} })]);
  py.unpackArchive(pack, 'zip', { extractDir: '/app' });
  py.runPython(GLUE);
  run = py.globals.get('run');
  self.postMessage({ ready: true });
}

self.onmessage = ({ data }) => {
  id = data.id;
  try { self.postMessage({ id, ...JSON.parse(run(data.fn, JSON.stringify(data.args), data.films)) }); }
  catch (e) { self.postMessage({ id, failed: String(e.message ?? e) }); }
};
start().catch((e) => self.postMessage({ failed: String(e.message ?? e) }));
