/* ai-inpaint.js — In-browser LaMa AI Inpainting via ONNX Runtime Web */
(() => {
  'use strict';

  const MODEL_SIZE = 512;
  const CACHE_NAME = 'watermark-remover-ai-v1';
  const MODEL_URLS = [
    'https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx',
  ];

  let sessionPromise = null;
  let cachedSession = null;

  const yieldUI = () => new Promise((r) => setTimeout(r, 25));

  async function fetchModelBytes(onProgress) {
    let lastErr = null;

    for (const url of MODEL_URLS) {
      try {
        // 1. Check browser Cache Storage first (instant after first download)
        if ('caches' in window) {
          try {
            const cache = await caches.open(CACHE_NAME);
            const hit = await cache.match(url);
            if (hit) {
              onProgress?.(0.25, 'Loading cached AI model…');
              const buf = await hit.arrayBuffer();
              if (buf.byteLength > 10_000_000) return new Uint8Array(buf);
            }
          } catch (_) { /* ignore cache errors */ }
        }

        // 2. Download with live MB progress
        onProgress?.(0.02, 'Downloading AI model (one-time)…');
        const res = await fetch(url, { mode: 'cors' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);

        const total = Number(res.headers.get('content-length')) || 208_000_000;
        let bytes;

        if (res.body && res.body.getReader) {
          const reader = res.body.getReader();
          const chunks = [];
          let received = 0;

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            chunks.push(value);
            received += value.byteLength;
            const frac = Math.min(1, received / total);
            const mbDone = (received / 1048576).toFixed(0);
            const mbTot = (total / 1048576).toFixed(0);
            onProgress?.(0.02 + frac * 0.58, `Downloading AI model (${mbDone} / ${mbTot} MB)…`);
          }

          bytes = new Uint8Array(received);
          let offset = 0;
          for (const c of chunks) {
            bytes.set(c, offset);
            offset += c.byteLength;
          }
        } else {
          bytes = new Uint8Array(await res.arrayBuffer());
        }

        // 3. Save in Cache Storage for future visits
        if ('caches' in window) {
          try {
            const cache = await caches.open(CACHE_NAME);
            await cache.put(
              url,
              new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } })
            );
          } catch (_) { /* storage quota full — still works in memory */ }
        }

        return bytes;
      } catch (err) {
        lastErr = err;
      }
    }

    throw lastErr || new Error('Could not download AI model');
  }

  async function getSession(onProgress) {
    if (cachedSession) return cachedSession;
    if (sessionPromise) return sessionPromise;

    sessionPromise = (async () => {
      if (typeof window.ort === 'undefined') {
        throw new Error('ONNX Runtime Web is not loaded');
      }

      // Single-threaded WASM works reliably on GitHub Pages (no COOP/COEP headers needed)
      window.ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';
      window.ort.env.wasm.numThreads = 1;
      window.ort.env.wasm.simd = true;

      let bytes = await fetchModelBytes(onProgress);
      onProgress?.(0.65, 'Initializing AI engine…');
      await yieldUI();

      const session = await window.ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      bytes = null; // free raw buffer

      cachedSession = session;
      return session;
    })();

    try {
      return await sessionPromise;
    } catch (err) {
      sessionPromise = null;
      throw err;
    }
  }

  /* Find connected masked clusters and create generous square context crops */
  function findCrops(mask, W, H) {
    const visited = new Uint8Array(W * H);
    const queue = new Int32Array(W * H);
    const boxes = [];

    for (let i = 0; i < W * H; i++) {
      if (!mask[i] || visited[i]) continue;
      let head = 0, tail = 0;
      queue[tail++] = i;
      visited[i] = 1;
      let minX = W, minY = H, maxX = 0, maxY = 0;

      while (head < tail) {
        const cur = queue[head++];
        const x = cur % W;
        const y = (cur - x) / W;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;

        if (x > 0 && mask[cur - 1] && !visited[cur - 1]) { visited[cur - 1] = 1; queue[tail++] = cur - 1; }
        if (x + 1 < W && mask[cur + 1] && !visited[cur + 1]) { visited[cur + 1] = 1; queue[tail++] = cur + 1; }
        if (y > 0 && mask[cur - W] && !visited[cur - W]) { visited[cur - W] = 1; queue[tail++] = cur - W; }
        if (y + 1 < H && mask[cur + W] && !visited[cur + W]) { visited[cur + W] = 1; queue[tail++] = cur + W; }
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const side = Math.round(Math.max(bw * 3.0, bh * 3.0, 280));
      const cw = Math.min(W, side);
      const ch = Math.min(H, side);
      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      const x0 = Math.max(0, Math.min(W - cw, Math.round(cx - cw * 0.5)));
      const y0 = Math.max(0, Math.min(H - ch, Math.round(cy - ch * 0.5)));

      boxes.push({ x0, y0, x1: x0 + cw, y1: y0 + ch });
    }

    // Merge overlapping crops
    let merged = true;
    while (merged) {
      merged = false;
      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          const a = boxes[i], b = boxes[j];
          if (a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0) {
            a.x0 = Math.min(a.x0, b.x0);
            a.y0 = Math.min(a.y0, b.y0);
            a.x1 = Math.max(a.x1, b.x1);
            a.y1 = Math.max(a.y1, b.y1);
            boxes.splice(j, 1);
            merged = true;
            break;
          }
        }
        if (merged) break;
      }
    }

    return boxes.map((b) => ({ x: b.x0, y: b.y0, w: b.x1 - b.x0, h: b.y1 - b.y0 }));
  }

  /* Soft 2px outward feather alpha so AI patch blends invisibly into HD image */
  function buildFeatherAlpha(mask, W, H, rx, ry, rw, rh) {
    const n = rw * rh;
    const base = new Uint8Array(n);
    for (let y = 0; y < rh; y++) {
      const sRow = (ry + y) * W + rx;
      const dRow = y * rw;
      for (let x = 0; x < rw; x++) base[dRow + x] = mask[sRow + x] ? 1 : 0;
    }

    const alpha = new Float32Array(n);
    for (let y = 0; y < rh; y++) {
      const row = y * rw;
      for (let x = 0; x < rw; x++) {
        const idx = row + x;
        if (base[idx]) {
          alpha[idx] = 1.0;
          continue;
        }
        let d1 = false, d2 = false;
        for (let dy = -2; dy <= 2 && !d1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= rh) continue;
          for (let dx = -2; dx <= 2; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= rw) continue;
            if (base[ny * rw + nx]) {
              const dist = Math.abs(dx) + Math.abs(dy);
              if (dist <= 1) { d1 = true; break; }
              if (dist <= 3) d2 = true;
            }
          }
        }
        alpha[idx] = d1 ? 0.65 : d2 ? 0.28 : 0.0;
      }
    }
    return alpha;
  }

  function dilateBinaryMask(m, size, radius) {
    const out = new Float32Array(m.length);
    for (let y = 0; y < size; y++) {
      const row = y * size;
      for (let x = 0; x < size; x++) {
        if (m[row + x] > 0.5) {
          const y0 = Math.max(0, y - radius);
          const y1 = Math.min(size - 1, y + radius);
          const x0 = Math.max(0, x - radius);
          const x1 = Math.min(size - 1, x + radius);
          for (let yy = y0; yy <= y1; yy++) {
            const rr = yy * size;
            for (let xx = x0; xx <= x1; xx++) out[rr + xx] = 1.0;
          }
        }
      }
    }
    return out;
  }

  async function inpaintRGBA(imageData, mask, onProgress) {
    const W = imageData.width;
    const H = imageData.height;
    const out = new Uint8ClampedArray(imageData.data);

    const crops = findCrops(mask, W, H);
    if (!crops.length) {
      onProgress?.(1, 'Done');
      return out;
    }

    const session = await getSession(onProgress);
    const inputNames = session.inputNames;
    const maskName = inputNames.find((n) => n.toLowerCase().includes('mask')) || inputNames[1];
    const imgName = inputNames.find((n) => n !== maskName) || inputNames[0];
    const outName = session.outputNames[0];

    // Full-image source canvas
    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = W;
    srcCanvas.height = H;
    const srcCtx = srcCanvas.getContext('2d');
    srcCtx.putImageData(imageData, 0, 0);

    // Full-mask source canvas
    const maskSrcCanvas = document.createElement('canvas');
    maskSrcCanvas.width = W;
    maskSrcCanvas.height = H;
    const maskSrcCtx = maskSrcCanvas.getContext('2d');
    const maskImgData = maskSrcCtx.createImageData(W, H);
    for (let i = 0, p = 0; i < W * H; i++, p += 4) {
      const v = mask[i] ? 255 : 0;
      maskImgData.data[p] = v;
      maskImgData.data[p + 1] = v;
      maskImgData.data[p + 2] = v;
      maskImgData.data[p + 3] = 255;
    }
    maskSrcCtx.putImageData(maskImgData, 0, 0);

    // Reusable 512x512 working canvases
    const inCanvas = document.createElement('canvas');
    inCanvas.width = MODEL_SIZE;
    inCanvas.height = MODEL_SIZE;
    const inCtx = inCanvas.getContext('2d', { willReadFrequently: true });

    const mCanvas = document.createElement('canvas');
    mCanvas.width = MODEL_SIZE;
    mCanvas.height = MODEL_SIZE;
    const mCtx = mCanvas.getContext('2d', { willReadFrequently: true });

    const outCanvas = document.createElement('canvas');
    outCanvas.width = MODEL_SIZE;
    outCanvas.height = MODEL_SIZE;
    const outCtx = outCanvas.getContext('2d');

    const area = MODEL_SIZE * MODEL_SIZE;

    for (let ci = 0; ci < crops.length; ci++) {
      const R = crops[ci];
      const baseP = 0.7 + (ci / crops.length) * 0.28;
      onProgress?.(
        baseP,
        crops.length > 1
          ? `AI removing watermark (${ci + 1}/${crops.length})…`
          : 'AI removing watermark…'
      );
      await yieldUI();

      // Scale crop & mask to 512x512
      inCtx.imageSmoothingEnabled = true;
      inCtx.imageSmoothingQuality = 'high';
      inCtx.drawImage(srcCanvas, R.x, R.y, R.w, R.h, 0, 0, MODEL_SIZE, MODEL_SIZE);

      mCtx.imageSmoothingEnabled = false;
      mCtx.drawImage(maskSrcCanvas, R.x, R.y, R.w, R.h, 0, 0, MODEL_SIZE, MODEL_SIZE);

      const cropPx = inCtx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
      const maskPx = mCtx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;

      // Build NCHW Float32 tensors
      const imgArr = new Float32Array(3 * area);
      const rawMask = new Float32Array(area);
      for (let i = 0, p = 0; i < area; i++, p += 4) {
        imgArr[i] = cropPx[p] / 255;
        imgArr[area + i] = cropPx[p + 1] / 255;
        imgArr[2 * area + i] = cropPx[p + 2] / 255;
        rawMask[i] = maskPx[p] > 127 ? 1.0 : 0.0;
      }
      const maskArr = dilateBinaryMask(rawMask, MODEL_SIZE, 2);

      const imgTensor = new window.ort.Tensor('float32', imgArr, [1, 3, MODEL_SIZE, MODEL_SIZE]);
      const maskTensor = new window.ort.Tensor('float32', maskArr, [1, 1, MODEL_SIZE, MODEL_SIZE]);

      const feeds = { [imgName]: imgTensor, [maskName]: maskTensor };
      const results = await session.run(feeds);
      const resTensor = results[outName];
      const resData = resTensor.data;

      // Auto-detect whether model outputs [0..1] or [0..255]
      let maxVal = 0;
      for (let i = 0; i < resData.length; i += 64) {
        if (resData[i] > maxVal) maxVal = resData[i];
      }
      const scale = maxVal <= 2.0 ? 255 : 1;

      const outImg = outCtx.createImageData(MODEL_SIZE, MODEL_SIZE);
      const od = outImg.data;
      for (let i = 0, p = 0; i < area; i++, p += 4) {
        od[p] = Math.max(0, Math.min(255, Math.round(resData[i] * scale)));
        od[p + 1] = Math.max(0, Math.min(255, Math.round(resData[area + i] * scale)));
        od[p + 2] = Math.max(0, Math.min(255, Math.round(resData[2 * area + i] * scale)));
        od[p + 3] = 255;
      }
      outCtx.putImageData(outImg, 0, 0);

      imgTensor.dispose?.();
      maskTensor.dispose?.();
      resTensor.dispose?.();

      // Scale 512x512 AI result back to crop's exact original resolution
      const backCanvas = document.createElement('canvas');
      backCanvas.width = R.w;
      backCanvas.height = R.h;
      const backCtx = backCanvas.getContext('2d', { willReadFrequently: true });
      backCtx.imageSmoothingEnabled = true;
      backCtx.imageSmoothingQuality = 'high';
      backCtx.drawImage(outCanvas, 0, 0, MODEL_SIZE, MODEL_SIZE, 0, 0, R.w, R.h);
      const backPx = backCtx.getImageData(0, 0, R.w, R.h).data;

      // Feather-blend only the watermark pixels into the original HD output
      const alpha = buildFeatherAlpha(mask, W, H, R.x, R.y, R.w, R.h);
      for (let y = 0; y < R.h; y++) {
        const dstRow = (R.y + y) * W + R.x;
        const srcRow = y * R.w;
        for (let x = 0; x < R.w; x++) {
          const a = alpha[srcRow + x];
          if (a <= 0) continue;
          const dp = (dstRow + x) * 4;
          const sp = (srcRow + x) * 4;
          const inv = 1 - a;
          out[dp] = Math.round(out[dp] * inv + backPx[sp] * a);
          out[dp + 1] = Math.round(out[dp + 1] * inv + backPx[sp + 1] * a);
          out[dp + 2] = Math.round(out[dp + 2] * inv + backPx[sp + 2] * a);
        }
      }
    }

    onProgress?.(1, 'Done');
    return out;
  }

  window.AIInpaint = { inpaintRGBA };
})();