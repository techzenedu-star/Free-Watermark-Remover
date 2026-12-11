/* inpaint.js — Multiscale PatchMatch texture-aware watermark removal engine */
(() => {
  'use strict';

  function buildMask(W, H, boxes, pad = 0) {
    const mask = new Uint8Array(W * H);
    if (!boxes || !boxes.length) return mask;
    for (const b of boxes) {
      const x0 = Math.max(0, Math.floor(b.x - pad));
      const y0 = Math.max(0, Math.floor(b.y - pad));
      const x1 = Math.min(W, Math.ceil(b.x + b.w + pad));
      const y1 = Math.min(H, Math.ceil(b.y + b.h + pad));
      for (let y = y0; y < y1; y++) {
        const row = y * W;
        for (let x = x0; x < x1; x++) mask[row + x] = 1;
      }
    }
    return mask;
  }

  function planRegions(mask, W, H, marginFn) {
    const visited = new Uint8Array(W * H);
    const queue = new Int32Array(W * H);
    const rawRects = [];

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
      const mRaw = typeof marginFn === 'function' ? marginFn(bw, bh) : (Number.isFinite(marginFn) ? marginFn : 16);
      const m = Math.max(2, Math.round(mRaw));

      rawRects.push({
        x0: Math.max(0, minX - m),
        y0: Math.max(0, minY - m),
        x1: Math.min(W, maxX + 1 + m),
        y1: Math.min(H, maxY + 1 + m),
      });
    }

    let merged = true;
    while (merged) {
      merged = false;
      for (let i = 0; i < rawRects.length; i++) {
        for (let j = i + 1; j < rawRects.length; j++) {
          const a = rawRects[i], b = rawRects[j];
          if (a.x0 <= b.x1 && a.x1 >= b.x0 && a.y0 <= b.y1 && a.y1 >= b.y0) {
            a.x0 = Math.min(a.x0, b.x0);
            a.y0 = Math.min(a.y0, b.y0);
            a.x1 = Math.max(a.x1, b.x1);
            a.y1 = Math.max(a.y1, b.y1);
            rawRects.splice(j, 1);
            merged = true;
            break;
          }
        }
        if (merged) break;
      }
    }

    return rawRects.map((r) => {
      const w = r.x1 - r.x0;
      const h = r.y1 - r.y0;
      const subMask = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) {
        const srcRow = (r.y0 + y) * W + r.x0;
        const dstRow = y * w;
        for (let x = 0; x < w; x++) subMask[dstRow + x] = mask[srcRow + x];
      }
      return { x: r.x0, y: r.y0, w, h, mask: subMask };
    });
  }

  function getMaskedIndices(mask) {
    let count = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) count++;
    const list = new Int32Array(count);
    let k = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) list[k++] = i;
    return list;
  }

  function directionalInit(r, g, b, mask, w, h) {
    const n = w * h;
    const leftX = new Int32Array(n);
    const rightX = new Int32Array(n);
    const topY = new Int32Array(n);
    const botY = new Int32Array(n);

    let knownSumR = 0, knownSumG = 0, knownSumB = 0, knownCount = 0;

    for (let y = 0; y < h; y++) {
      const row = y * w;
      let last = -1;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        if (!mask[idx]) {
          last = x;
          knownSumR += r[idx]; knownSumG += g[idx]; knownSumB += b[idx]; knownCount++;
        } else {
          leftX[idx] = last;
        }
      }
      last = -1;
      for (let x = w - 1; x >= 0; x--) {
        const idx = row + x;
        if (!mask[idx]) last = x;
        else rightX[idx] = last;
      }
    }

    if (knownCount === 0) return false;
    const fallbackR = knownSumR / knownCount;
    const fallbackG = knownSumG / knownCount;
    const fallbackB = knownSumB / knownCount;

    for (let x = 0; x < w; x++) {
      let last = -1;
      for (let y = 0; y < h; y++) {
        const idx = y * w + x;
        if (!mask[idx]) last = y;
        else topY[idx] = last;
      }
      last = -1;
      for (let y = h - 1; y >= 0; y--) {
        const idx = y * w + x;
        if (!mask[idx]) last = y;
        else botY[idx] = last;
      }
    }

    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        if (!mask[idx]) continue;

        let sr = 0, sg = 0, sb = 0, sw = 0;

        const lx = leftX[idx];
        if (lx !== -1) {
          const d = x - lx; const wt = 1 / (d * d); const k = row + lx;
          sr += r[k] * wt; sg += g[k] * wt; sb += b[k] * wt; sw += wt;
        }
        const rx = rightX[idx];
        if (rx !== -1) {
          const d = rx - x; const wt = 1 / (d * d); const k = row + rx;
          sr += r[k] * wt; sg += g[k] * wt; sb += b[k] * wt; sw += wt;
        }
        const ty = topY[idx];
        if (ty !== -1) {
          const d = y - ty; const wt = 1 / (d * d); const k = ty * w + x;
          sr += r[k] * wt; sg += g[k] * wt; sb += b[k] * wt; sw += wt;
        }
        const by = botY[idx];
        if (by !== -1) {
          const d = by - y; const wt = 1 / (d * d); const k = by * w + x;
          sr += r[k] * wt; sg += g[k] * wt; sb += b[k] * wt; sw += wt;
        }

        if (sw > 0) {
          r[idx] = sr / sw; g[idx] = sg / sw; b[idx] = sb / sw;
        } else {
          r[idx] = fallbackR; g[idx] = fallbackG; b[idx] = fallbackB;
        }
      }
    }
    return true;
  }

  function sorSmooth(r, g, b, maskedList, w, h, iterations, omega) {
    const len = maskedList.length;
    if (!len) return;

    for (let it = 0; it < iterations; it++) {
      for (let i = 0; i < len; i++) {
        const idx = maskedList[i];
        const x = idx % w;
        const y = (idx - x) / w;
        let sr = 0, sg = 0, sb = 0, cnt = 0;

        if (x > 0) { const k = idx - 1; sr += r[k]; sg += g[k]; sb += b[k]; cnt++; }
        if (x + 1 < w) { const k = idx + 1; sr += r[k]; sg += g[k]; sb += b[k]; cnt++; }
        if (y > 0) { const k = idx - w; sr += r[k]; sg += g[k]; sb += b[k]; cnt++; }
        if (y + 1 < h) { const k = idx + w; sr += r[k]; sg += g[k]; sb += b[k]; cnt++; }

        if (cnt > 0) {
          const inv = 1 / cnt;
          r[idx] += omega * (sr * inv - r[idx]);
          g[idx] += omega * (sg * inv - g[idx]);
          b[idx] += omega * (sb * inv - b[idx]);
        }
      }
    }
  }

  /* Fast per-frame fill for video playback */
  function fastFillRGBA(data, w, h, mask) {
    const n = w * h;
    const r = new Float32Array(n);
    const g = new Float32Array(n);
    const b = new Float32Array(n);

    for (let i = 0, p = 0; i < n; i++, p += 4) {
      r[i] = data[p]; g[i] = data[p + 1]; b[i] = data[p + 2];
    }

    if (!directionalInit(r, g, b, mask, w, h)) return;
    const maskedList = getMaskedIndices(mask);
    sorSmooth(r, g, b, maskedList, w, h, 8, 1.45);
    sorSmooth(r, g, b, maskedList, w, h, 2, 1.0);

    for (let i = 0; i < maskedList.length; i++) {
      const idx = maskedList[i];
      const p = idx * 4;
      data[p] = Math.max(0, Math.min(255, Math.round(r[idx])));
      data[p + 1] = Math.max(0, Math.min(255, Math.round(g[idx])));
      data[p + 2] = Math.max(0, Math.min(255, Math.round(b[idx])));
    }
  }

  /* Fast deterministic PRNG (xorshift32) */
  function makeRng(seed) {
    let s = (seed | 0) || 1337;
    return () => {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      return (s >>> 0);
    };
  }

  /* Build 2D summed-area table for fast mask queries */
  function buildMaskSAT(mask, w, h) {
    const sat = new Int32Array((w + 1) * (h + 1));
    const sw = w + 1;
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      const mRow = y * w;
      const curRow = (y + 1) * sw;
      const prevRow = y * sw;
      for (let x = 0; x < w; x++) {
        rowSum += mask[mRow + x];
        sat[curRow + x + 1] = sat[prevRow + x + 1] + rowSum;
      }
    }
    return sat;
  }

  function querySAT(sat, sw, x0, y0, x1, y1) {
    return (
      sat[(y1 + 1) * sw + (x1 + 1)] -
      sat[y0 * sw + (x1 + 1)] -
      sat[(y1 + 1) * sw + x0] +
      sat[y0 * sw + x0]
    );
  }

  /* Multiscale PatchMatch texture synthesis */
  function solveRegionPatchMatch(r0, g0, b0, mask0, w0, h0, onStep) {
    const levels = [{ w: w0, h: h0, r: r0, g: g0, b: b0, mask: mask0 }];

    while (levels.length < 6) {
      const cur = levels[levels.length - 1];
      if (cur.w < 24 || cur.h < 24) break;
      const nw = Math.ceil(cur.w / 2);
      const nh = Math.ceil(cur.h / 2);
      const nr = new Float32Array(nw * nh);
      const ng = new Float32Array(nw * nh);
      const nb = new Float32Array(nw * nh);
      const nmask = new Uint8Array(nw * nh);
      let maskedCount = 0;

      for (let y = 0; y < nh; y++) {
        const sy0 = y * 2;
        const sy1 = Math.min(cur.h - 1, sy0 + 1);
        for (let x = 0; x < nw; x++) {
          const sx0 = x * 2;
          const sx1 = Math.min(cur.w - 1, sx0 + 1);
          const coords = [
            sy0 * cur.w + sx0,
            sy0 * cur.w + sx1,
            sy1 * cur.w + sx0,
            sy1 * cur.w + sx1,
          ];
          let sr = 0, sg = 0, sb = 0, known = 0;
          for (let c = 0; c < 4; c++) {
            const k = coords[c];
            if (!cur.mask[k]) {
              sr += cur.r[k]; sg += cur.g[k]; sb += cur.b[k]; known++;
            }
          }
          const di = y * nw + x;
          if (known >= 3) {
            nr[di] = sr / known; ng[di] = sg / known; nb[di] = sb / known;
            nmask[di] = 0;
          } else {
            if (known > 0) {
              nr[di] = sr / known; ng[di] = sg / known; nb[di] = sb / known;
            }
            nmask[di] = 1;
            maskedCount++;
          }
        }
      }

      if (maskedCount === 0) break;
      levels.push({ w: nw, h: nh, r: nr, g: ng, b: nb, mask: nmask });
    }

    const totalLevels = levels.length;
    const rng = makeRng(w0 * 73856093 ^ h0 * 19349663);
    let prevNN = null;

    for (let li = totalLevels - 1; li >= 0; li--) {
      const L = levels[li];
      const { w, h, r: cr, g: cg, b: cb, mask: cmask } = L;
      const n = w * h;
      const maskedList = getMaskedIndices(cmask);
      const baseProg = (totalLevels - 1 - li) / totalLevels;
      const levelSpan = 1 / totalLevels;

      if (!maskedList.length) {
        if (onStep) onStep(baseProg + levelSpan);
        continue;
      }

      // Initialize colors from harmonic fill (coarsest) or bilinear upsample (finer)
      if (li === totalLevels - 1) {
        if (!directionalInit(cr, cg, cb, cmask, w, h)) return;
        sorSmooth(cr, cg, cb, maskedList, w, h, 35, 1.6);
      } else {
        const P = levels[li + 1];
        for (let i = 0; i < maskedList.length; i++) {
          const idx = maskedList[i];
          const x = idx % w;
          const y = (idx - x) / w;
          const px = Math.min(P.w - 1, Math.max(0, (x + 0.5) * 0.5 - 0.5));
          const py = Math.min(P.h - 1, Math.max(0, (y + 0.5) * 0.5 - 0.5));
          const x0 = Math.floor(px), y0 = Math.floor(py);
          const x1 = Math.min(P.w - 1, x0 + 1), y1 = Math.min(P.h - 1, y0 + 1);
          const fx = px - x0, fy = py - y0;

          const i00 = y0 * P.w + x0;
          const i10 = y0 * P.w + x1;
          const i01 = y1 * P.w + x0;
          const i11 = y1 * P.w + x1;

          const w00 = (1 - fx) * (1 - fy);
          const w10 = fx * (1 - fy);
          const w01 = (1 - fx) * fy;
          const w11 = fx * fy;

          cr[idx] = P.r[i00] * w00 + P.r[i10] * w10 + P.r[i01] * w01 + P.r[i11] * w11;
          cg[idx] = P.g[i00] * w00 + P.g[i10] * w10 + P.g[i01] * w01 + P.g[i11] * w11;
          cb[idx] = P.b[i00] * w00 + P.b[i10] * w10 + P.b[i01] * w01 + P.b[i11] * w11;
        }
      }

      const pr = Math.min(w, h) < 28 ? 2 : 3; // 7x7 patches (5x5 on tiny levels)
      const sat = buildMaskSAT(cmask, w, h);
      const sw = w + 1;

      // Mark valid source patch centers (100% outside the mask) and active target centers
      const validSrc = new Uint8Array(n);
      const needNN = new Uint8Array(n);
      let validCount = 0;

      for (let y = 0; y < h; y++) {
        const y0 = Math.max(0, y - pr);
        const y1 = Math.min(h - 1, y + pr);
        const row = y * w;
        const canBeSrcY = y >= pr && y < h - pr;
        for (let x = 0; x < w; x++) {
          const x0 = Math.max(0, x - pr);
          const x1 = Math.min(w - 1, x + pr);
          const mSum = querySAT(sat, sw, x0, y0, x1, y1);
          const idx = row + x;
          if (mSum > 0) {
            needNN[idx] = 1;
          } else if (canBeSrcY && x >= pr && x < w - pr) {
            validSrc[idx] = 1;
            validCount++;
          }
        }
      }

      if (validCount === 0) {
        sorSmooth(cr, cg, cb, maskedList, w, h, 45, 1.6);
        prevNN = null;
        if (onStep) onStep(baseProg + levelSpan);
        continue;
      }

      const validList = new Int32Array(validCount);
      let vk = 0;
      for (let i = 0; i < n; i++) if (validSrc[i]) validList[vk++] = i;

      // Gentle preference for closer source patches so lighting/gradients stay natural
      const spatialPenalty = 0.015 * Math.pow(2, li);

      const patchDist = (ax, ay, bx, by) => {
        let sum = 0;
        let wsum = 0;
        const dy0 = -pr < -ay ? -ay : -pr;
        const dy1 = pr > h - 1 - ay ? h - 1 - ay : pr;
        const dx0 = -pr < -ax ? -ax : -pr;
        const dx1 = pr > w - 1 - ax ? w - 1 - ax : pr;

        for (let dy = dy0; dy <= dy1; dy++) {
          const aRow = (ay + dy) * w;
          const bRow = (by + dy) * w;
          for (let dx = dx0; dx <= dx1; dx++) {
            const ai = aRow + ax + dx;
            const bi = bRow + bx + dx;
            const dr = cr[ai] - cr[bi];
            const dg = cg[ai] - cg[bi];
            const db = cb[ai] - cb[bi];
            const wt = cmask[ai] ? 1.0 : 2.5;
            sum += (dr * dr + dg * dg + db * db) * wt;
            wsum += wt;
          }
        }
        const ddx = ax - bx;
        const ddy = ay - by;
        return (sum / wsum) + (ddx * ddx + ddy * ddy) * spatialPenalty;
      };

      const nnx = new Int32Array(n);
      const nny = new Int32Array(n);
      const nnd = new Float32Array(n);

      // Initialize NNF (upsample from coarser level if available, else pick best of 3 random)
      for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
          const idx = row + x;
          if (!needNN[idx]) continue;

          let bx = -1, by = -1;
          if (prevNN) {
            const px = Math.min(prevNN.w - 1, x >> 1);
            const py = Math.min(prevNN.h - 1, y >> 1);
            const pIdx = py * prevNN.w + px;
            if (prevNN.needNN[pIdx]) {
              const cx = Math.min(w - 1 - pr, Math.max(pr, (prevNN.nnx[pIdx] << 1) + (x & 1)));
              const cy = Math.min(h - 1 - pr, Math.max(pr, (prevNN.nny[pIdx] << 1) + (y & 1)));
              if (validSrc[cy * w + cx]) {
                bx = cx; by = cy;
              }
            }
          }

          if (bx === -1) {
            let bestD = Infinity;
            for (let t = 0; t < 3; t++) {
              const vIdx = validList[rng() % validCount];
              const vx = vIdx % w;
              const vy = (vIdx - vx) / w;
              const d = patchDist(x, y, vx, vy);
              if (d < bestD) { bestD = d; bx = vx; by = vy; }
            }
            nnx[idx] = bx; nny[idx] = by; nnd[idx] = bestD;
          } else {
            nnx[idx] = bx; nny[idx] = by; nnd[idx] = patchDist(x, y, bx, by);
          }
        }
      }

      // Adaptive passes so small boxes are ultra-accurate and huge 4K regions stay fast
      const bigLevel = maskedList.length > 35000;
      const emPasses = li === totalLevels - 1 ? 5 : li === 0 ? (bigLevel ? 2 : 3) : 4;
      const pmIters = li === 0 ? (bigLevel ? 2 : 3) : 4;
      const maxSearchRad = Math.max(w, h);

      const nextR = new Float32Array(maskedList.length);
      const nextG = new Float32Array(maskedList.length);
      const nextB = new Float32Array(maskedList.length);

      for (let pass = 0; pass < emPasses; pass++) {
        // Recompute distances after colors changed in previous pass
        if (pass > 0) {
          for (let y = 0; y < h; y++) {
            const row = y * w;
            for (let x = 0; x < w; x++) {
              const idx = row + x;
              if (needNN[idx]) nnd[idx] = patchDist(x, y, nnx[idx], nny[idx]);
            }
          }
        }

        // PatchMatch propagation + random search
        for (let it = 0; it < pmIters; it++) {
          const fwd = (it & 1) === 0;
          const yStart = fwd ? 0 : h - 1;
          const yEnd = fwd ? h : -1;
          const yStep = fwd ? 1 : -1;
          const xStart = fwd ? 0 : w - 1;
          const xEnd = fwd ? w : -1;
          const xStep = fwd ? 1 : -1;

          for (let y = yStart; y !== yEnd; y += yStep) {
            const row = y * w;
            for (let x = xStart; x !== xEnd; x += xStep) {
              const idx = row + x;
              if (!needNN[idx]) continue;

              let bx = nnx[idx];
              let by = nny[idx];
              let bd = nnd[idx];

              // Propagate from horizontal neighbor
              const nx = x - xStep;
              if (nx >= 0 && nx < w) {
                const nIdx = row + nx;
                if (needNN[nIdx]) {
                  const cx = nnx[nIdx] + xStep;
                  const cy = nny[nIdx];
                  if (cx >= pr && cx < w - pr && validSrc[cy * w + cx]) {
                    const d = patchDist(x, y, cx, cy);
                    if (d < bd) { bd = d; bx = cx; by = cy; }
                  }
                }
              }

              // Propagate from vertical neighbor
              const ny = y - yStep;
              if (ny >= 0 && ny < h) {
                const nIdx = ny * w + x;
                if (needNN[nIdx]) {
                  const cx = nnx[nIdx];
                  const cy = nny[nIdx] + yStep;
                  if (cy >= pr && cy < h - pr && validSrc[cy * w + cx]) {
                    const d = patchDist(x, y, cx, cy);
                    if (d < bd) { bd = d; bx = cx; by = cy; }
                  }
                }
              }

              // Exponentially shrinking random search around current best
              for (let rad = maxSearchRad; rad >= 2; rad = (rad * 0.5) | 0) {
                const span = (rad << 1) + 1;
                const cx = bx + ((rng() % span) - rad);
                const cy = by + ((rng() % span) - rad);
                if (cx >= pr && cx < w - pr && cy >= pr && cy < h - pr && validSrc[cy * w + cx]) {
                  const d = patchDist(x, y, cx, cy);
                  if (d < bd) { bd = d; bx = cx; by = cy; }
                }
              }

              nnx[idx] = bx;
              nny[idx] = by;
              nnd[idx] = bd;
            }
          }
        }

        // Reconstruct masked pixels via similarity-weighted patch voting
        // On the very final pass at full resolution, use tight 3x3 crisp voting to avoid haze
        const isFinalCrisp = li === 0 && pass === emPasses - 1;
        const vr = isFinalCrisp ? 1 : pr;

        for (let i = 0; i < maskedList.length; i++) {
          const idx = maskedList[i];
          const x = idx % w;
          const y = (idx - x) / w;

          const cy0 = Math.max(0, y - vr);
          const cy1 = Math.min(h - 1, y + vr);
          const cx0 = Math.max(0, x - vr);
          const cx1 = Math.min(w - 1, x + vr);

          let minD = Infinity;
          for (let cy = cy0; cy <= cy1; cy++) {
            const cRow = cy * w;
            for (let cx = cx0; cx <= cx1; cx++) {
              const cIdx = cRow + cx;
              if (needNN[cIdx] && nnd[cIdx] < minD) minD = nnd[cIdx];
            }
          }

          const temp = isFinalCrisp
            ? Math.max(12, minD * 0.25 + 10)
            : Math.max(30, minD * 0.6 + 25);

          let sr = 0, sg = 0, sb = 0, swt = 0;
          for (let cy = cy0; cy <= cy1; cy++) {
            const cRow = cy * w;
            for (let cx = cx0; cx <= cx1; cx++) {
              const cIdx = cRow + cx;
              if (!needNN[cIdx]) continue;
              const sx = nnx[cIdx] + (x - cx);
              const sy = nny[cIdx] + (y - cy);
              const sIdx = sy * w + sx;
              const diff = nnd[cIdx] - minD;
              const wt = Math.exp(-Math.min(20, diff / temp));
              sr += cr[sIdx] * wt;
              sg += cg[sIdx] * wt;
              sb += cb[sIdx] * wt;
              swt += wt;
            }
          }

          if (swt > 0) {
            nextR[i] = sr / swt;
            nextG[i] = sg / swt;
            nextB[i] = sb / swt;
          } else {
            nextR[i] = cr[idx];
            nextG[i] = cg[idx];
            nextB[i] = cb[idx];
          }
        }

        for (let i = 0; i < maskedList.length; i++) {
          const idx = maskedList[i];
          cr[idx] = nextR[i];
          cg[idx] = nextG[i];
          cb[idx] = nextB[i];
        }

        if (onStep) onStep(baseProg + levelSpan * ((pass + 1) / emPasses));
      }

      prevNN = { w, h, nnx, nny, needNN };
    }
  }

  function inpaintRGBA(data, W, H, mask, onProgress) {
    // Generous margin gives PatchMatch plenty of clean surrounding texture to copy from
    const regions = planRegions(mask, W, H, (bw, bh) =>
      Math.max(48, Math.min(110, Math.round(Math.max(bw, bh) * 0.85)))
    );

    if (!regions.length) {
      if (onProgress) onProgress(1);
      return;
    }

    for (let ri = 0; ri < regions.length; ri++) {
      const R = regions[ri];
      const n = R.w * R.h;
      const r = new Float32Array(n);
      const g = new Float32Array(n);
      const b = new Float32Array(n);

      for (let y = 0; y < R.h; y++) {
        const srcRow = (R.y + y) * W + R.x;
        const dstRow = y * R.w;
        for (let x = 0; x < R.w; x++) {
          const p = (srcRow + x) * 4;
          const di = dstRow + x;
          r[di] = data[p];
          g[di] = data[p + 1];
          b[di] = data[p + 2];
        }
      }

      solveRegionPatchMatch(r, g, b, R.mask, R.w, R.h, (frac) => {
        if (onProgress) onProgress((ri + frac) / regions.length);
      });

      for (let y = 0; y < R.h; y++) {
        const srcRow = (R.y + y) * W + R.x;
        const dstRow = y * R.w;
        for (let x = 0; x < R.w; x++) {
          const di = dstRow + x;
          if (!R.mask[di]) continue;
          const p = (srcRow + x) * 4;
          data[p] = Math.max(0, Math.min(255, Math.round(r[di])));
          data[p + 1] = Math.max(0, Math.min(255, Math.round(g[di])));
          data[p + 2] = Math.max(0, Math.min(255, Math.round(b[di])));
        }
      }
    }

    if (onProgress) onProgress(1);
  }

  globalThis.Inpaint = {
    buildMask,
    planRegions,
    fastFillRGBA,
    inpaintRGBA,
  };
})();