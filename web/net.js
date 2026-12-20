// The neural networks, in a worker of their own. Python (engine.js) sleeps on shared memory until the answer is there.
import * as ort from './engine/ort.wasm.min.mjs';
import { counted } from './counted.js';

ort.env.wasm.wasmPaths = new URL('./engine/', import.meta.url).href;
ort.env.logLevel = 'error';

/** Can a worker start workers of its own here? Where it cannot, ONNX Runtime would wait forever for its threads. */
const helpers = () => new Promise((ok) => {
  const w = new Worker(new URL('./jpeg.js?probe', import.meta.url)), end = (yes) => { w.terminate(); ok(yes); };
  w.onmessage = () => end(true);
  w.onerror = () => end(false);
  setTimeout(end, 5000, false);
});

self.onmessage = async ({ data: { port, flag, box } }) => {
  try {
    ort.env.wasm.numThreads = await helpers() ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    const sessions = {};
    const files = { people: 'engine/people.onnx', joints: 'engine/joints.onnx', depth: 'engine/depth.onnx' };
    const bytes = await Promise.all(Object.values(files).map(async (f) => new Uint8Array(await (await counted(f)).arrayBuffer())));
    for (const [i, name] of Object.keys(files).entries()) sessions[name] = await ort.InferenceSession.create(bytes[i], { executionProviders: ['wasm'] });
    port.onmessage = async ({ data: { name, shape } }) => {
      let head;
      try {
        const s = sessions[name], x = new Float32Array(box, 4096, shape.reduce((a, b) => a * b)).slice();
        const got = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', x, shape) });
        let at = 4096;
        head = { shapes: s.outputNames.map((k) => {
          const out = Float32Array.from(got[k].data, Number);
          new Float32Array(box, at, out.length).set(out);
          at += 4 * out.length;
          return [...got[k].dims];
        }) };
      } catch (e) { head = { error: String(e.message ?? e) }; }
      const text = new TextEncoder().encode(JSON.stringify(head).slice(0, 4000));
      new Uint8Array(box, 0, text.length).set(text);
      Atomics.store(flag, 0, text.length);
      Atomics.notify(flag, 0);
    };
    self.postMessage({ ready: true });
  } catch (e) { self.postMessage({ failed: String(e.message ?? e) }); }
};
