// fetch that tells the page how many bytes have arrived.
const plain = self.fetch.bind(self);

export async function counted(url, options) {
  const r = await plain(url, options);
  if (!r.ok) throw new Error(`Could not load ${url} (${r.status}).`);
  const count = new TransformStream({ transform(part, out) { self.postMessage({ bytes: part.length }); out.enqueue(part); } });
  return new Response(r.body.pipeThrough(count), { headers: { 'Content-Type': r.headers.get('Content-Type') ?? '' } });
}
