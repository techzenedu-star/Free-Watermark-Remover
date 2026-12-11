/* worker.js — Background Web Worker for smooth watermark removal */
importScripts('inpaint.js');

self.addEventListener('message', (e) => {
  const { id, width, height, buffer, mask } = e.data;
  try {
    const data = new Uint8ClampedArray(buffer);
    const maskArr = new Uint8Array(mask);
    self.Inpaint.inpaintRGBA(data, width, height, maskArr, (value) => {
      self.postMessage({ id, type: 'progress', value });
    });
    self.postMessage({ id, type: 'done', buffer: data.buffer }, [data.buffer]);
  } catch (err) {
    self.postMessage({ id, type: 'error', message: err && err.message ? err.message : String(err) });
  }
});