// Turns pictures into JPEGs. In a worker, because browsers put this on hold on the page itself while its tab is hidden.
const c = new OffscreenCanvas(1, 1), g = c.getContext('2d', { willReadFrequently: true });

self.onmessage = async ({ data: { img, size } }) => {
  [c.width, c.height] = size;
  g.drawImage(img, 0, 0, ...size);
  img.close();
  self.postMessage(await c.convertToBlob({ type: 'image/jpeg', quality: .92 }));
};
if (self.location.search) self.postMessage('here');                        // net.js asks whether it can start one
