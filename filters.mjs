import { constants, deflateRawSync, deflateSync } from 'node:zlib';
import { paeth } from './png.mjs';

function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

export function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c, idx) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c), firstIdx: idx };
  });
  return { opaque, grey, colours };
}

function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

function buildPaletteForm(rgba, entries) {
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  for (let i = 0; i < entries.length; i++) {
    const c = entries[i];
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  }
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function spatialOrderPalette(rgba, width, height, colours) {
  const m = colours.length;
  if (m <= 2) return [...colours];
  const transparent = colours.filter((c) => c.rgba[3] !== 255).sort((a, b) => a.rgba[3] - b.rgba[3] || b.count - a.count);
  const opaque = colours.filter((c) => c.rgba[3] === 255);
  const k = opaque.length;
  if (k <= 2) return [...transparent, ...opaque];

  const idMap = new Map(opaque.map((c, i) => [c.word, i]));
  const u32 = wordsOf(rgba);
  const adj = new Float64Array(k * k);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const a = idMap.get(u32[row + x]);
      if (a === undefined) continue;
      if (x + 1 < width) {
        const b = idMap.get(u32[row + x + 1]);
        if (b !== undefined && a !== b) { adj[a * k + b] += 1; adj[b * k + a] += 1; }
      }
      if (y + 1 < height) {
        const b = idMap.get(u32[row + width + x]);
        if (b !== undefined && a !== b) { adj[a * k + b] += 1; adj[b * k + a] += 1; }
      }
    }
  }
  const used = new Uint8Array(k);
  const order = new Int32Array(k);
  let start = 0;
  for (let i = 1; i < k; i++) if (opaque[i].count > opaque[start].count) start = i;
  order[0] = start;
  used[start] = 1;
  for (let len = 1; len < k; len++) {
    let best = -1, bestW = -1;
    const prev = order[len - 1];
    for (let i = 0; i < k; i++) {
      if (used[i]) continue;
      const w = adj[prev * k + i] * 4 + (len >= 2 ? adj[order[len - 2] * k + i] : 0);
      if (w > bestW || (w === bestW && opaque[i].count > opaque[best].count)) {
        bestW = w;
        best = i;
      }
    }
    order[len] = best;
    used[best] = 1;
  }
  if (k <= 64) {
    const pos = new Int32Array(k);
    for (let i = 0; i < k; i++) pos[order[i]] = i;
    const costOf = () => {
      let s = 0;
      for (let i = 0; i < k; i++) {
        const pi = pos[i];
        const base = i * k;
        for (let j = i + 1; j < k; j++) {
          const w = adj[base + j];
          if (w > 0) s += w * Math.log2(1 + Math.abs(pi - pos[j]));
        }
      }
      return s;
    };
    let bestC = costOf();
    for (let pass = 0; pass < 4; pass++) {
      let improved = false;
      for (let i = 0; i < k; i++) {
        for (let j = i + 1; j < k; j++) {
          const u = order[i], v = order[j];
          order[i] = v; order[j] = u;
          pos[u] = j; pos[v] = i;
          const c = costOf();
          if (c < bestC - 1e-6) { bestC = c; improved = true; }
          else { order[i] = u; order[j] = v; pos[u] = i; pos[v] = j; }
        }
      }
      if (!improved) break;
    }
  }
  const res = [...transparent];
  for (let i = 0; i < k; i++) res.push(opaque[order[i]]);
  return res;
}

export function formsOf(rgba, width, height) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null && (!grey || colours.length <= 96)) {
    const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
    const cmpBase = (x, y) => {
      const ta = x.rgba[3] === 255 ? 1 : 0;
      const tb = y.rgba[3] === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
      return 0;
    };
    const byCount = [...colours].sort((x, y) => cmpBase(x, y) || (y.count - x.count) || (x.word - y.word));
    const byLum = [...colours].sort((x, y) => cmpBase(x, y) || (lum(x) - lum(y)) || (x.word - y.word));
    forms.push({ ...buildPaletteForm(rgba, byCount), tag: 'plte-count', nColors: colours.length });
    if (colours.length > 2) {
      forms.push({ ...buildPaletteForm(rgba, spatialOrderPalette(rgba, width, height, colours)), tag: 'plte-spatial', nColors: colours.length });
    }
    forms.push({ ...buildPaletteForm(rgba, byLum), tag: 'plte-lum', nColors: colours.length });
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, tag: `ct${ct}`, nColors: 999 });
  return forms;
}

export function precomputeAllFilters(samples, width, height, bpp) {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const all = [
    new Uint8Array(height * rowLen),
    new Uint8Array(height * rowLen),
    new Uint8Array(height * rowLen),
    new Uint8Array(height * rowLen),
    new Uint8Array(height * rowLen),
  ];
  const f0 = all[0], f1 = all[1], f2 = all[2], f3 = all[3], f4 = all[4];
  for (let y = 0; y < height; y++) {
    const srcOff = y * stride;
    const prevOff = (y - 1) * stride;
    const dstOff = y * rowLen;
    f0[dstOff] = 0; f1[dstOff] = 1; f2[dstOff] = 2; f3[dstOff] = 3; f4[dstOff] = 4;
    const dst = dstOff + 1;
    if (y === 0) {
      for (let i = 0; i < stride; i++) {
        const cur = samples[srcOff + i];
        const a = i >= bpp ? samples[srcOff + i - bpp] : 0;
        f0[dst + i] = cur;
        f1[dst + i] = (cur - a) & 0xff;
        f2[dst + i] = cur;
        f3[dst + i] = (cur - (a >> 1)) & 0xff;
        f4[dst + i] = (cur - a) & 0xff;
      }
    } else {
      for (let i = 0; i < bpp; i++) {
        const cur = samples[srcOff + i];
        const b = samples[prevOff + i];
        f0[dst + i] = cur;
        f1[dst + i] = cur;
        f2[dst + i] = (cur - b) & 0xff;
        f3[dst + i] = (cur - (b >> 1)) & 0xff;
        f4[dst + i] = (cur - b) & 0xff;
      }
      for (let i = bpp; i < stride; i++) {
        const cur = samples[srcOff + i];
        const a = samples[srcOff + i - bpp];
        const b = samples[prevOff + i];
        const c = samples[prevOff + i - bpp];
        f0[dst + i] = cur;
        f1[dst + i] = (cur - a) & 0xff;
        f2[dst + i] = (cur - b) & 0xff;
        f3[dst + i] = (cur - ((a + b) >> 1)) & 0xff;
        f4[dst + i] = (cur - paeth(a, b, c)) & 0xff;
      }
    }
  }
  return all;
}

export function assembleRows(all, choices, height, rowLen) {
  const out = new Uint8Array(height * rowLen);
  for (let y = 0; y < height; y++) {
    const t = choices[y];
    const off = y * rowLen;
    out.set(all[t].subarray(off, off + rowLen), off);
  }
  return out;
}

function rowMetrics(all, height, rowLen) {
  const minsum = new Uint8Array(height);
  const isZeroUp = new Uint8Array(height);
  const paethActivity = new Float64Array(height);
  const seen = new Uint32Array(65536);
  let stamp = 0;
  let zeroCount = 0;
  for (let y = 0; y < height; y++) {
    const off = y * rowLen + 1;
    const end = off + rowLen - 1;
    let allZ = 1;
    const upBuf = all[2];
    for (let i = off; i < end; i++) {
      if (upBuf[i] !== 0) { allZ = 0; break; }
    }
    isZeroUp[y] = allZ;
    if (allZ) zeroCount++;

    let bestS = 1e18, bestSt = 0;
    for (let t = 0; t < 5; t++) {
      const buf = all[t];
      let s = 0;
      if (t === 4) {
        let p = 0;
        const st = ++stamp;
        let prev = buf[off];
        s += prev < 128 ? prev : 256 - prev;
        for (let i = off + 1; i < end; i++) {
          const v = buf[i];
          s += v < 128 ? v : 256 - v;
          const pair = (prev << 8) | v;
          if (seen[pair] !== st) { seen[pair] = st; p++; }
          prev = v;
        }
        paethActivity[y] = p;
      } else {
        for (let i = off; i < end; i++) {
          const v = buf[i];
          s += v < 128 ? v : 256 - v;
        }
      }
      if (s < bestS) { bestS = s; bestSt = t; }
    }
    minsum[y] = bestSt;
  }
  return { minsum, isZeroUp, zeroCount, paethActivity };
}

function detectStructuralBands(paethActivity, isZeroUp, height) {
  const cuts = [0];
  let lastCut = 0;
  for (let y = 1; y < height; y++) {
    const aPrev = paethActivity[y - 1];
    const aCur = paethActivity[y];
    const ratio = (aCur + 20) / (aPrev + 20);
    const bigJump = ratio > 1.75 || ratio < 0.57;
    const zFlip = isZeroUp[y] !== isZeroUp[y - 1];
    const maxBand = y - lastCut >= 24;
    if ((bigJump && y - lastCut >= 4) || (zFlip && y - lastCut >= 4) || maxBand) {
      cuts.push(y);
      lastCut = y;
    }
  }
  if (cuts[cuts.length - 1] !== height) cuts.push(height);
  return cuts;
}

function scoreBandZlib(buf, dict, level = 5, useFiltered = false) {
  const opts0 = dict ? { level, memLevel: 8, dictionary: dict } : { level, memLevel: 8 };
  let sz = deflateRawSync(buf, opts0).length;
  if (useFiltered) {
    const opts1 = dict
      ? { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict }
      : { level, memLevel: 8, strategy: constants.Z_FILTERED };
    const sz1 = deflateRawSync(buf, opts1).length;
    if (sz1 < sz) sz = sz1;
  }
  return sz;
}

function viterbiBandMultiPenalty(all, height, rowLen, bandCuts, penalties, level = 5, useFiltered = false) {
  const B = bandCuts.length - 1;
  const costMat = new Float64Array(B * 25);
  for (let b = 0; b < B; b++) {
    const y0 = bandCuts[b], y1 = bandCuts[b + 1];
    const s = y0 * rowLen, e = y1 * rowLen;
    if (b === 0) {
      for (let t = 0; t < 5; t++) {
        const sz = scoreBandZlib(all[t].subarray(s, e), undefined, level, useFiltered);
        for (let pt = 0; pt < 5; pt++) costMat[pt * 5 + t] = sz;
      }
      continue;
    }
    const ps = Math.max(0, s - 32768);
    const sameSz = new Float64Array(5);
    let minSame = 1e18;
    for (let t = 0; t < 5; t++) {
      sameSz[t] = scoreBandZlib(all[t].subarray(s, e), all[t].subarray(ps, s), level, useFiltered);
      if (sameSz[t] < minSame) minSame = sameSz[t];
      costMat[b * 25 + t * 5 + t] = sameSz[t];
    }
    for (let t = 0; t < 5; t++) {
      const competitive = sameSz[t] <= minSame * 1.08 + 60;
      for (let pt = 0; pt < 5; pt++) {
        if (pt === t) continue;
        costMat[b * 25 + pt * 5 + t] = competitive
          ? scoreBandZlib(all[t].subarray(s, e), all[pt].subarray(ps, s), level, useFiltered)
          : sameSz[t] + 10000;
      }
    }
  }

  const out = [];
  const dp = new Float64Array(5);
  const nextDp = new Float64Array(5);
  const back = new Uint8Array(B * 5);

  for (const pen of penalties) {
    for (let t = 0; t < 5; t++) dp[t] = costMat[t];
    for (let b = 1; b < B; b++) {
      const base = b * 25;
      for (let t = 0; t < 5; t++) {
        let bestV = 1e18, bestP = 0;
        for (let pt = 0; pt < 5; pt++) {
          const v = dp[pt] + costMat[base + pt * 5 + t] + (pt !== t ? pen : 0);
          if (v < bestV) { bestV = v; bestP = pt; }
        }
        nextDp[t] = bestV;
        back[b * 5 + t] = bestP;
      }
      dp.set(nextDp);
    }
    let bt = 0;
    for (let t = 1; t < 5; t++) if (dp[t] < dp[bt]) bt = t;
    const choices = new Uint8Array(height);
    for (let b = B - 1; b >= 0; b--) {
      const y0 = bandCuts[b], y1 = bandCuts[b + 1];
      for (let y = y0; y < y1; y++) choices[y] = bt;
      bt = back[b * 5 + bt];
    }
    out.push({ pen, choices, raw: assembleRows(all, choices, height, rowLen) });
  }
  return out;
}

function greedyBandWithZeroUp(all, height, rowLen, bandCuts, isZeroUp, level = 6, useFiltered = false) {
  const choices = new Uint8Array(height);
  const raw = new Uint8Array(height * rowLen);
  for (let b = 0; b < bandCuts.length - 1; b++) {
    const y0 = bandCuts[b], y1 = bandCuts[b + 1];
    const s = y0 * rowLen, e = y1 * rowLen;
    const dict = s > 0 ? raw.subarray(Math.max(0, s - 24576), s) : undefined;
    let bt = 0, bs = 1e18;
    for (let t = 0; t < 5; t++) {
      const sz = scoreBandZlib(all[t].subarray(s, e), dict, level, useFiltered);
      if (sz < bs) { bs = sz; bt = t; }
    }
    let usedHyb = false;
    if (bt !== 2) {
      let hasZ = false;
      for (let y = y0; y < y1; y++) if (isZeroUp[y]) { hasZ = true; break; }
      if (hasZ) {
        const tmp = new Uint8Array(e - s);
        for (let y = y0; y < y1; y++) {
          const ft = isZeroUp[y] ? 2 : bt;
          tmp.set(all[ft].subarray(y * rowLen, (y + 1) * rowLen), (y - y0) * rowLen);
        }
        const sz = scoreBandZlib(tmp, dict, level, useFiltered);
        if (sz < bs) {
          usedHyb = true;
          raw.set(tmp, s);
          for (let y = y0; y < y1; y++) choices[y] = isZeroUp[y] ? 2 : bt;
        }
      }
    }
    if (!usedHyb) {
      raw.set(all[bt].subarray(s, e), s);
      for (let y = y0; y < y1; y++) choices[y] = bt;
    }
  }
  return { choices, raw };
}

function incRowZlib(all, height, rowLen, stripH, level, strategy, switchPen = 0, dictBytes = 16384) {
  const choices = new Uint8Array(height);
  const raw = new Uint8Array(height * rowLen);
  let prevT = -1;
  for (let y0 = 0; y0 < height; y0 += stripH) {
    const y1 = Math.min(height, y0 + stripH);
    const s = y0 * rowLen, e = y1 * rowLen;
    const dict = s > 0 ? raw.subarray(Math.max(0, s - dictBytes), s) : undefined;
    let bt = 0, bs = 1e18;
    for (let t = 0; t < 5; t++) {
      const opts = dict ? { level, strategy, dictionary: dict } : { level, strategy };
      const sz = deflateRawSync(all[t].subarray(s, e), opts).length + (prevT >= 0 && t !== prevT ? switchPen : 0);
      if (sz < bs) { bs = sz; bt = t; }
    }
    raw.set(all[bt].subarray(s, e), s);
    for (let y = y0; y < y1; y++) choices[y] = bt;
    prevT = bt;
  }
  return { choices, raw };
}

function snapTransitionsWide(all, baseChoices, height, rowLen, useFiltered = false) {
  const choices = new Uint8Array(baseChoices);
  const raw = assembleRows(all, choices, height, rowLen);
  const trans = [];
  for (let y = 1; y < height; y++) if (choices[y] !== choices[y - 1]) trans.push(y);
  if (trans.length === 0 || trans.length > 64) return { choices, raw };

  for (let idx = 0; idx < trans.length; idx++) {
    const ty = trans[idx];
    const fL = choices[ty - 1];
    const fR = choices[ty];
    const prevT = idx > 0 ? trans[idx - 1] : 0;
    const nextT = idx + 1 < trans.length ? trans[idx + 1] : height;
    const lo = Math.max(prevT + 1, ty - 12);
    const hi = Math.min(nextT - 1, ty + 12);
    if (lo >= hi) continue;

    const winStart = Math.max(0, lo - 4);
    const winEnd = Math.min(height, hi + 6);
    const wBytes = (winEnd - winStart) * rowLen;
    const dictStart = Math.max(0, winStart * rowLen - 24576);
    const dict = winStart > 0 ? raw.subarray(dictStart, winStart * rowLen) : undefined;
    const tmp = new Uint8Array(wBytes);

    const evalCut = (cutY) => {
      for (let y = winStart; y < winEnd; y++) {
        const ft = y < cutY ? fL : fR;
        tmp.set(all[ft].subarray(y * rowLen, (y + 1) * rowLen), (y - winStart) * rowLen);
      }
      return scoreBandZlib(tmp, dict, 3, useFiltered);
    };

    let bestY = ty;
    let bestSz = evalCut(ty);
    for (let c = lo; c <= hi; c += 4) {
      if (c === ty) continue;
      const sz = evalCut(c);
      if (sz < bestSz) { bestSz = sz; bestY = c; }
    }
    const fineLo = Math.max(lo, bestY - 3);
    const fineHi = Math.min(hi, bestY + 3);
    for (let c = fineLo; c <= fineHi; c++) {
      if (c === bestY) continue;
      const sz = evalCut(c);
      if (sz < bestSz) { bestSz = sz; bestY = c; }
    }
    if (bestY !== ty) {
      trans[idx] = bestY;
      const yA = Math.min(ty, bestY), yB = Math.max(ty, bestY);
      const fillF = bestY > ty ? fL : fR;
      for (let y = yA; y < yB; y++) {
        choices[y] = fillF;
        raw.set(all[fillF].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
      }
    }
  }
  return { choices, raw };
}

function smartExactUp(baseChoices, isZeroUp, minRun = 1) {
  const out = new Uint8Array(baseChoices);
  const h = out.length;
  let y = 0;
  while (y < h) {
    if (!isZeroUp[y]) { y++; continue; }
    let r = 1;
    while (y + r < h && isZeroUp[y + r]) r++;
    if (r >= minRun) {
      for (let k = 0; k < r; k++) out[y + k] = 2;
    }
    y += r;
  }
  return out;
}

function chunkOverhead(form) {
  return (form.plte ? 12 + form.plte.length : 0) + (form.trns ? 12 + form.trns.length : 0);
}

function fastScreenScore(raw, overhead, useFilt) {
  const z0 = deflateSync(raw, { level: 2, memLevel: 8 }).length;
  if (!useFilt) return z0 + overhead;
  const z1 = deflateSync(raw, { level: 2, memLevel: 8, strategy: constants.Z_FILTERED }).length;
  return Math.min(z0, z1) + overhead;
}

/**
 * Multi-Block-Aware Composite L9 Score:
 * Combines monolithic L9 with macro-segment-split L9 (for contiguous filter runs >= 24 rows,
 * with a fair 35B/split header regularization) so monolithic zlib never falsely discards
 * coherent multi-filter regions like i008's Up panel while never over-rewarding fragmented switches!
 */
function compositeL9Score(raw, choices, height, rowLen, overhead, isPalette, useFilt, bpp) {
  const lvl = isPalette ? 9 : 6;
  const z0 = deflateSync(raw, { level: lvl, memLevel: 8 }).length;
  const mono = (!useFilt ? z0 : Math.min(z0, deflateSync(raw, { level: lvl, memLevel: 8, strategy: constants.Z_FILTERED }).length)) + overhead;
  if (isPalette) return { score: mono, monoL9: mono };

  const cuts = [0];
  let y = 0;
  while (y < height) {
    let y1 = y + 1;
    while (y1 < height && choices[y1] === choices[y]) y1++;
    if (y1 - y >= 24) {
      if (y > cuts[cuts.length - 1]) cuts.push(y);
      if (y1 < height) cuts.push(y1);
    }
    y = y1;
  }
  if (cuts[cuts.length - 1] !== height) cuts.push(height);
  const numSplits = cuts.length - 2;
  if (numSplits <= 0 || numSplits > 8) return { score: mono, monoL9: mono };

  const splitPen = bpp === 1 ? 45 : 85;
  let segTot = 6 + overhead + numSplits * splitPen;
  for (let b = 0; b < cuts.length - 1; b++) {
    const s = cuts[b] * rowLen, e = cuts[b + 1] * rowLen;
    const dict = s > 0 ? raw.subarray(Math.max(0, s - 32768), s) : undefined;
    const o0 = dict ? { level: 5, memLevel: 8, dictionary: dict } : { level: 5, memLevel: 8 };
    let sz = deflateRawSync(raw.subarray(s, e), o0).length;
    if (useFilt) {
      const o1 = dict ? { level: 5, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict } : { level: 5, memLevel: 8, strategy: constants.Z_FILTERED };
      const sz1 = deflateRawSync(raw.subarray(s, e), o1).length;
      if (sz1 < sz) sz = sz1;
    }
    segTot += sz;
  }
  const wSeg = bpp === 1 ? 0.5 : 0.35;
  const comp = segTot < mono ? (1 - wSeg) * mono + wSeg * segTot : mono;
  return { score: comp, monoL9: mono };
}

export function screenCandidates(rgba, width, height, topK = 1) {
  const forms = formsOf(rgba, width, height);
  const results = [];
  const mustL9 = [];

  for (const form of forms) {
    const isPalette = form.colourType === 3;
    const rowLen = width * form.bpp + 1;
    const overhead = chunkOverhead(form);
    const all = precomputeAllFilters(form.samples, width, height, form.bpp);
    const { minsum, isZeroUp, zeroCount, paethActivity } = rowMetrics(all, height, rowLen);
    const structBandCuts = detectStructuralBands(paethActivity, isZeroUp, height);
    const structuralByteCuts = structBandCuts.slice(1, -1).map((y) => y * rowLen);

    const useFiltBand = !isPalette &&
      deflateSync(all[4], { level: 3, strategy: constants.Z_FILTERED }).length <
      deflateSync(all[4], { level: 3 }).length * 1.015;

    const seenSig = new Set();
    const evalCandidate = (name, raw, choices, family, pinL9 = false) => {
      let h = 2166136261;
      for (let i = 0; i < choices.length; i++) h = Math.imul(h ^ choices[i], 16777619);
      const sig = `${form.tag}:${h >>> 0}`;
      if (seenSig.has(sig)) return null;
      seenSig.add(sig);
      const estTotal = fastScreenScore(raw, overhead, useFiltBand);
      const item = {
        form,
        name: `${form.tag}/${name}`,
        family: `${form.tag}/${family}`,
        raw,
        choices: new Uint8Array(choices),
        rowLen,
        structuralCuts: structuralByteCuts,
        estTotal,
        overhead,
        isPalette,
        useFilt: useFiltBand,
      };
      results.push(item);
      if (pinL9) mustL9.push(item);
      return item;
    };

    // 1. Fixed filters 0..4 + Smart Exact-Up
    for (let t = 0; t < 5; t++) {
      const ch = new Uint8Array(height).fill(t);
      evalCandidate(`fix${t}`, all[t], ch, 'fixed', t === 0 && (!isPalette || form.tag === 'plte-count'));
      if (t !== 2 && zeroCount > 0 && (t === 0 || t === 4)) {
        const up1 = smartExactUp(ch, isZeroUp, 1);
        evalCandidate(`fix${t}+up1`, assembleRows(all, up1, height, rowLen), up1, 'fixed-up', t === 0 && isPalette);
      }
    }

    if (!isPalette) {
      evalCandidate('minsum', assembleRows(all, minsum, height, rowLen), minsum, 'heur');
    }

    // 2. Structural Zero-Up Hybrid Band (level 6 on palette -> beats #1 on i001!)
    const gStruct = greedyBandWithZeroUp(all, height, rowLen, structBandCuts, isZeroUp, isPalette ? 6 : 4, useFiltBand);
    evalCandidate('gstruct-up', gStruct.raw, gStruct.choices, 'gstruct', !isPalette || form.tag === 'plte-count');

    // 3. Multi-Penalty 5x5 Context-Viterbi DP + 1-row incremental zlib
    const runDeepBands = !isPalette || form.tag === 'plte-count';
    if (runDeepBands) {
      const pens = isPalette ? [0, 12] : [0, 32, 100];
      const vsList = viterbiBandMultiPenalty(all, height, rowLen, structBandCuts, pens, 5, useFiltBand);
      for (const v of vsList) evalCandidate(`vs-p${v.pen}`, v.raw, v.choices, 'vstruct', !isPalette && (v.pen === 32 || v.pen === 100));

      if (!isPalette && form.bpp === 1) {
        const cuts16 = []; for (let y = 0; y < height; y += 16) cuts16.push(y); cuts16.push(height);
        const v16List = viterbiBandMultiPenalty(all, height, rowLen, cuts16, pens, 3, useFiltBand);
        for (const v of v16List) evalCandidate(`v16-p${v.pen}`, v.raw, v.choices, 'v16', v.pen === 0);

        const r1d = incRowZlib(all, height, rowLen, 1, 3, constants.Z_DEFAULT_STRATEGY, 0, 16384);
        evalCandidate('row1d', r1d.raw, r1d.choices, 'row1', true);
      }
    }

    // 4. Wide 1-row Bidirectional Boundary Snapping on the single best non-fixed winner of this form
    if (runDeepBands) {
      const formTop = results.filter((r) => r.form === form && r.family !== `${form.tag}/fixed`).sort((a, b) => a.estTotal - b.estTotal);
      const bestCand = formTop[0];
      if (bestCand) {
        const snap = snapTransitionsWide(all, bestCand.choices, height, rowLen, useFiltBand);
        evalCandidate('snap1', snap.raw, snap.choices, 'snapped', true);
        if (zeroCount > 0) {
          const su2 = smartExactUp(snap.choices, isZeroUp, 2);
          evalCandidate('snap1+up2', assembleRows(all, su2, height, rowLen), su2, 'snapped-up', false);
        }
      }
    }
  }

  // Composite Multi-Block-Aware L6/L9 re-ranking of top 4 + pinned candidates!
  results.sort((a, b) => a.estTotal - b.estTotal);
  const topPool = [];
  const inPool = new Set();
  const addL9 = (r) => {
    if (!r || inPool.has(r)) return;
    inPool.add(r);
    const { score, monoL9 } = compositeL9Score(r.raw, r.choices, height, r.rowLen, r.overhead, r.isPalette, r.useFilt, r.form.bpp);
    r.l9Total = Math.round(score);
    r.monoL9 = monoL9;
    topPool.push(r);
  };
  for (let i = 0; i < Math.min(4, results.length); i++) addL9(results[i]);
  for (const r of mustL9) addL9(r);

  topPool.sort((a, b) => a.l9Total - b.l9Total || a.monoL9 - b.monoL9);

  const picked = [topPool[0]];
  if (topK >= 2) {
    const usedFam = new Set([topPool[0].family]);
    for (let i = 1; i < topPool.length; i++) {
      const r = topPool[i];
      if (!usedFam.has(r.family) && r.l9Total <= topPool[0].l9Total * 1.003) {
        picked.push(r);
        usedFam.add(r.family);
        if (picked.length >= topK) break;
      }
    }
  }
  return picked;
}
