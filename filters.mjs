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

function dominantEdgeWord(rgba, width, height) {
  const u32 = wordsOf(rgba);
  const edgeCnt = new Map();
  for (let y = 0; y < height; y++) {
    const wl = u32[y * width];
    edgeCnt.set(wl, (edgeCnt.get(wl) || 0) + 2);
    const wr = u32[y * width + width - 1];
    edgeCnt.set(wr, (edgeCnt.get(wr) || 0) + 1);
  }
  let bestW = u32[0], bestC = -1;
  for (const [w, c] of edgeCnt) if (c > bestC) { bestC = c; bestW = w; }
  return bestW;
}

function spatialOrderPalette(rgba, width, height, colours, startWord = null) {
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
  if (startWord !== null && idMap.has(startWord)) {
    start = idMap.get(startWord);
  } else {
    for (let i = 1; i < k; i++) if (opaque[i].count > opaque[start].count) start = i;
  }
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
    const minI = transparent.length === 0 ? 1 : 0; // Keep index 0 pinned to startWord for Filter-0 edge merge!
    for (let pass = 0; pass < 4; pass++) {
      let improved = false;
      for (let i = minI; i < k; i++) {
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
    const seenOrder = new Set();
    const addPlte = (entries, tag) => {
      const sig = entries.map((c) => c.word).join(',');
      if (seenOrder.has(sig)) return;
      seenOrder.add(sig);
      forms.push({ ...buildPaletteForm(rgba, entries), tag, nColors: colours.length });
    };
    const edgeW = opaque ? dominantEdgeWord(rgba, width, height) : null;
    const byCount = [...colours].sort((x, y) => cmpBase(x, y) || (y.count - x.count) || (x.word - y.word));
    // 1. Left-edge-pinned index-0 + frequency order (merges Filter-0 tag 0x00 with left/right border & Filter-2 zero runs!)
    if (edgeW !== null) {
      const e0 = byCount.find((c) => c.word === edgeW);
      if (e0) {
        addPlte([e0, ...byCount.filter((c) => c.word !== edgeW)], 'plte-edge0');
      }
    }
    addPlte(byCount, 'plte-count');
    if (opaque) {
      addPlte([...colours].sort((x, y) => x.firstIdx - y.firstIdx), 'plte-first');
    }
    if (colours.length > 2) {
      addPlte(spatialOrderPalette(rgba, width, height, colours, edgeW), 'plte-spatial');
    }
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

function rowMetrics(all, height, rowLen, computePairs = false) {
  const minsum = new Uint8Array(height);
  const pairs = computePairs ? new Uint8Array(height) : null;
  const isZeroUp = new Uint8Array(height);
  const rowTrans = new Int32Array(height);
  const rowSums = Array.from({ length: 5 }, () => new Float64Array(height));
  const seen = computePairs ? new Uint32Array(65536) : null;
  let stamp = 0;
  let zeroCount = 0;
  for (let y = 0; y < height; y++) {
    const off = y * rowLen + 1;
    const end = off + rowLen - 1;
    let allZ = 1;
    const upBuf = all[2];
    const f0Buf = all[0];
    let rt = 0;
    let prev0 = f0Buf[off];
    if (upBuf[off] !== 0) allZ = 0;
    for (let i = off + 1; i < end; i++) {
      if (upBuf[i] !== 0) allZ = 0;
      const v0 = f0Buf[i];
      if (v0 !== prev0) { rt++; prev0 = v0; }
    }
    isZeroUp[y] = allZ;
    rowTrans[y] = rt;
    if (allZ) zeroCount++;

    let bestS = 1e18, bestSt = 0;
    let bestP = 1e18, bestPt = 0;
    for (let t = 0; t < 5; t++) {
      const buf = all[t];
      let s = 0;
      if (computePairs) {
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
        if (p < bestP) { bestP = p; bestPt = t; }
      } else {
        for (let i = off; i < end; i++) {
          const v = buf[i];
          s += v < 128 ? v : 256 - v;
        }
      }
      rowSums[t][y] = s;
      if (s < bestS) { bestS = s; bestSt = t; }
    }
    minsum[y] = bestSt;
    if (computePairs) pairs[y] = bestPt;
  }
  return { minsum, pairs, isZeroUp, rowTrans, zeroCount, rowSums };
}

function detectStructuralBands(rowSums, isZeroUp, height, minGap = 4, maxBand = 18) {
  const cuts = [0];
  let lastCut = 0;
  for (let y = 1; y < height; y++) {
    let jump = false;
    for (let t = 0; t < 5; t++) {
      const r = (rowSums[t][y] + 180) / (rowSums[t][y - 1] + 180);
      if (r > 1.75 || r < 0.57) { jump = true; break; }
    }
    const zFlip = isZeroUp[y] !== isZeroUp[y - 1];
    if (((jump || zFlip) && y - lastCut >= minGap) || y - lastCut >= maxBand) {
      cuts.push(y);
      lastCut = y;
    }
  }
  if (cuts[cuts.length - 1] !== height) cuts.push(height);
  return cuts;
}

function scoreBandZlib(buf, dict, level = 6, useFiltered = false) {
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

function scoreBandOneStrat(buf, dict, level, useFiltOnly) {
  const opts = useFiltOnly
    ? (dict ? { level, memLevel: 8, strategy: constants.Z_FILTERED, dictionary: dict } : { level, memLevel: 8, strategy: constants.Z_FILTERED })
    : (dict ? { level, memLevel: 8, dictionary: dict } : { level, memLevel: 8 });
  return deflateRawSync(buf, opts).length;
}

function viterbiBandMultiPenalty(all, height, rowLen, bandCuts, penalties, level = 6, useFiltered = false, reverse = false, crossFiltered = false) {
  const B = bandCuts.length - 1;
  const costMat = new Float64Array(B * 25);
  const totalBytes = height * rowLen;
  const prevComp = new Uint8Array(5).fill(1);
  const sameSz = new Float64Array(5);
  const sameFilt = new Uint8Array(5);
  for (let bi = 0; bi < B; bi++) {
    const b = reverse ? (B - 1 - bi) : bi;
    const y0 = bandCuts[b], y1 = bandCuts[b + 1];
    const s = y0 * rowLen, e = y1 * rowLen;
    if (bi === 0) {
      let min0 = 1e18;
      for (let t = 0; t < 5; t++) {
        const sz = scoreBandZlib(all[t].subarray(s, e), undefined, level, useFiltered);
        sameSz[t] = sz;
        if (sz < min0) min0 = sz;
        for (let pt = 0; pt < 5; pt++) costMat[pt * 5 + t] = sz;
      }
      for (let t = 0; t < 5; t++) prevComp[t] = sameSz[t] <= min0 * 1.055 + 48 ? 1 : 0;
      continue;
    }
    const ps = reverse ? e : Math.max(0, s - 32768);
    const pe = reverse ? Math.min(totalBytes, e + 32768) : s;
    let minSame = 1e18;
    for (let t = 0; t < 5; t++) {
      const sub = all[t].subarray(s, e);
      const dict = all[t].subarray(ps, pe);
      const sz0 = scoreBandOneStrat(sub, dict, level, false);
      let sz = sz0, wf = 0;
      if (useFiltered && t > 0) {
        const sz1 = scoreBandOneStrat(sub, dict, level, true);
        if (sz1 < sz) { sz = sz1; wf = 1; }
      }
      sameSz[t] = sz;
      sameFilt[t] = wf;
      if (sz < minSame) minSame = sz;
      costMat[bi * 25 + t * 5 + t] = sz;
    }
    for (let t = 0; t < 5; t++) {
      const competitive = sameSz[t] <= minSame * 1.045 + 32;
      const useF = crossFiltered && sameFilt[t] === 1;
      for (let pt = 0; pt < 5; pt++) {
        if (pt === t) continue;
        costMat[bi * 25 + pt * 5 + t] = (competitive && prevComp[pt])
          ? scoreBandOneStrat(all[t].subarray(s, e), all[pt].subarray(ps, pe), level, useF)
          : sameSz[t] + 10000;
      }
    }
    for (let t = 0; t < 5; t++) prevComp[t] = sameSz[t] <= minSame * 1.055 + 48 ? 1 : 0;
  }

  const out = [];
  const dp = new Float64Array(5);
  const nextDp = new Float64Array(5);
  const back = new Uint8Array(B * 5);

  for (const pen of penalties) {
    for (let t = 0; t < 5; t++) dp[t] = costMat[t];
    for (let bi = 1; bi < B; bi++) {
      const base = bi * 25;
      for (let t = 0; t < 5; t++) {
        let bestV = 1e18, bestP = 0;
        for (let pt = 0; pt < 5; pt++) {
          const v = dp[pt] + costMat[base + pt * 5 + t] + (pt !== t ? pen : 0);
          if (v < bestV) { bestV = v; bestP = pt; }
        }
        nextDp[t] = bestV;
        back[bi * 5 + t] = bestP;
      }
      dp.set(nextDp);
    }
    let bt = 0;
    for (let t = 1; t < 5; t++) if (dp[t] < dp[bt]) bt = t;
    const choices = new Uint8Array(height);
    for (let bi = B - 1; bi >= 0; bi--) {
      const b = reverse ? (B - 1 - bi) : bi;
      const y0 = bandCuts[b], y1 = bandCuts[b + 1];
      for (let y = y0; y < y1; y++) choices[y] = bt;
      bt = back[bi * 5 + bt];
    }
    out.push({ pen, choices, raw: assembleRows(all, choices, height, rowLen) });
  }
  return out;
}

// Header-bias-free Marginal-Cost Viterbi for 1-bpp greyscale:
// cost(pt -> t on band b) = deflate(prevCtx[pt] + band[t]) - deflate(prevCtx[pt])
function marginalViterbiBand(all, height, rowLen, bandCuts, ctxRows = 19, level = 5, pen = 0) {
  const B = bandCuts.length - 1;
  const costMat = new Float64Array(B * 25);
  const sc = (buf) => deflateRawSync(buf, { level, memLevel: 8 }).length;
  const baseP = new Float64Array(5);
  const sameM = new Float64Array(5);
  for (let b = 0; b < B; b++) {
    const y0 = bandCuts[b], y1 = bandCuts[b + 1];
    const s = y0 * rowLen, e = y1 * rowLen;
    if (b === 0) {
      for (let t = 0; t < 5; t++) {
        const sz = sc(all[t].subarray(s, e));
        for (let pt = 0; pt < 5; pt++) costMat[pt * 5 + t] = sz;
      }
      continue;
    }
    const ps = Math.max(0, (y0 - ctxRows) * rowLen);
    const pLen = s - ps, bLen = e - s;
    let minSame = 1e18;
    for (let pt = 0; pt < 5; pt++) {
      baseP[pt] = sc(all[pt].subarray(ps, s));
      sameM[pt] = sc(all[pt].subarray(ps, e)) - baseP[pt];
      if (sameM[pt] < minSame) minSame = sameM[pt];
      costMat[b * 25 + pt * 5 + pt] = sameM[pt];
    }
    const tmp = new Uint8Array(pLen + bLen);
    for (let pt = 0; pt < 5; pt++) {
      tmp.set(all[pt].subarray(ps, s), 0);
      for (let t = 0; t < 5; t++) {
        if (pt === t) continue;
        if (sameM[t] > minSame * 1.07 + 20) { costMat[b * 25 + pt * 5 + t] = sameM[t] + 10000; continue; }
        tmp.set(all[t].subarray(s, e), pLen);
        costMat[b * 25 + pt * 5 + t] = sc(tmp) - baseP[pt];
      }
    }
  }
  const dp = new Float64Array(5), nextDp = new Float64Array(5), back = new Uint8Array(B * 5);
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
    for (let y = bandCuts[b]; y < bandCuts[b + 1]; y++) choices[y] = bt;
    bt = back[b * 5 + bt];
  }
  return { choices, raw: assembleRows(all, choices, height, rowLen) };
}

function marginalSnapTransitions(all, baseChoices, height, rowLen, level = 6) {
  const choices = new Uint8Array(baseChoices);
  const trans = [];
  for (let y = 1; y < height; y++) if (choices[y] !== choices[y - 1]) trans.push(y);
  if (trans.length === 0 || trans.length > 36) return { choices, raw: assembleRows(all, choices, height, rowLen) };
  for (let idx = 0; idx < trans.length; idx++) {
    const ty = trans[idx], fL = choices[ty - 1], fR = choices[ty];
    const lo = Math.max((idx > 0 ? trans[idx - 1] : 0) + 1, ty - 10);
    const hi = Math.min((idx + 1 < trans.length ? trans[idx + 1] : height) - 1, ty + 10);
    if (lo >= hi) continue;
    const ws = Math.max(0, lo - 16), we = Math.min(height, hi + 16);
    const tmp = new Uint8Array((we - ws) * rowLen);
    const evalCut = (cutY) => {
      for (let y = ws; y < we; y++) {
        const ft = y < lo ? choices[y] : (y >= hi ? choices[y] : (y < cutY ? fL : fR));
        tmp.set(all[ft].subarray(y * rowLen, (y + 1) * rowLen), (y - ws) * rowLen);
      }
      return deflateRawSync(tmp, { level, memLevel: 8 }).length;
    };
    let bestY = ty, bestSz = evalCut(ty);
    for (let c = lo; c <= hi; c += 2) {
      if (c === ty) continue;
      const sz = evalCut(c);
      if (sz < bestSz) { bestSz = sz; bestY = c; }
    }
    for (let c = Math.max(lo, bestY - 1); c <= Math.min(hi, bestY + 1); c++) {
      if (c === bestY) continue;
      const sz = evalCut(c);
      if (sz < bestSz) { bestSz = sz; bestY = c; }
    }
    if (bestY !== ty) {
      trans[idx] = bestY;
      const fillF = bestY > ty ? fL : fR;
      for (let y = Math.min(ty, bestY); y < Math.max(ty, bestY); y++) choices[y] = fillF;
    }
  }
  return { choices, raw: assembleRows(all, choices, height, rowLen) };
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

function incRowZlib(all, height, rowLen, stripH, level, switchPen = 0, dictBytes = 32768, useFilt = false) {
  const choices = new Uint8Array(height);
  const raw = new Uint8Array(height * rowLen);
  let prevT = -1;
  for (let y0 = 0; y0 < height; y0 += stripH) {
    const y1 = Math.min(height, y0 + stripH);
    const s = y0 * rowLen, e = y1 * rowLen;
    const dict = s > 0 ? raw.subarray(Math.max(0, s - dictBytes), s) : undefined;
    let bt = 0, bs = 1e18;
    for (let t = 0; t < 5; t++) {
      const sz = scoreBandZlib(all[t].subarray(s, e), dict, level, useFilt) + (prevT >= 0 && t !== prevT ? switchPen : 0);
      if (sz < bs) { bs = sz; bt = t; }
    }
    raw.set(all[bt].subarray(s, e), s);
    for (let y = y0; y < y1; y++) choices[y] = bt;
    prevT = bt;
  }
  return { choices, raw };
}

function snapTransitionsWide(all, baseChoices, height, rowLen, useFiltOnly = false, snapLevel = 5) {
  const choices = new Uint8Array(baseChoices);
  const raw = assembleRows(all, choices, height, rowLen);
  const trans = [];
  for (let y = 1; y < height; y++) if (choices[y] !== choices[y - 1]) trans.push(y);
  if (trans.length === 0 || trans.length > 72) return { choices, raw };

  const effSnapLvl = trans.length > 24 ? Math.min(snapLevel, 4) : snapLevel;
  const radius = trans.length > 24 ? 8 : 6;
  for (let idx = 0; idx < trans.length; idx++) {
    const ty = trans[idx];
    const fL = choices[ty - 1];
    const fR = choices[ty];
    const prevT = idx > 0 ? trans[idx - 1] : 0;
    const nextT = idx + 1 < trans.length ? trans[idx + 1] : height;
    const lo = Math.max(prevT + 1, ty - radius);
    const hi = Math.min(nextT - 1, ty + radius);
    if (lo >= hi) continue;

    const winStart = Math.max(0, lo - 3);
    const winEnd = Math.min(height, hi + 4);
    const wBytes = (winEnd - winStart) * rowLen;
    const dictStart = Math.max(0, winStart * rowLen - 32768);
    const dict = winStart > 0 ? raw.subarray(dictStart, winStart * rowLen) : undefined;
    const tmp = new Uint8Array(wBytes);

    const evalCut = (cutY) => {
      for (let y = winStart; y < winEnd; y++) {
        const ft = y < cutY ? fL : fR;
        tmp.set(all[ft].subarray(y * rowLen, (y + 1) * rowLen), (y - winStart) * rowLen);
      }
      return scoreBandOneStrat(tmp, dict, effSnapLvl, useFiltOnly);
    };

    let bestY = ty;
    let bestSz = evalCut(ty);
    for (let c = lo; c <= hi; c += 3) {
      if (c === ty) continue;
      const sz = evalCut(c);
      if (sz < bestSz) { bestSz = sz; bestY = c; }
    }
    const fineLo = Math.max(lo, bestY - 1);
    const fineHi = Math.min(hi, bestY + 1);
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

function smartSelectiveUp(baseChoices, isZeroUp, rowTrans, minTrans = 4) {
  const out = new Uint8Array(baseChoices);
  for (let y = 0; y < out.length; y++) {
    if (isZeroUp[y] && rowTrans[y] >= minTrans) out[y] = 2;
  }
  return out;
}

function chunkOverhead(form) {
  return (form.plte ? 12 + form.plte.length : 0) + (form.trns ? 12 + form.trns.length : 0);
}

function fastScreenScore(raw, overhead, useFilt) {
  const z0 = deflateSync(raw, { level: 1, memLevel: 8 }).length;
  if (!useFilt) return z0 + overhead;
  const z1 = deflateSync(raw, { level: 1, memLevel: 8, strategy: constants.Z_FILTERED }).length;
  return Math.min(z0, z1) + overhead;
}

// Multi-Block L6 scoring with realistic per-split & micro-transition penalties:
// accurately scores genuine multi-filter block structures (i002/i003/i006/i007) at matched L6
// while preventing noisy over-switching on 1-bpp greyscale (i008)!
function multiBlockL6Score(raw, choices, height, rowLen, overhead, isPalette, bpp, useFilt) {
  const z0 = deflateSync(raw, { level: 6, memLevel: 8 }).length;
  const z1 = useFilt ? deflateSync(raw, { level: 6, memLevel: 8, strategy: constants.Z_FILTERED }).length : 1e18;
  const filtBetter = z1 < z0;
  const mono = Math.min(z0, z1) + overhead;
  if (isPalette) return { score: mono, monoL6: mono, filtBetter };

  const rawCuts = [0];
  for (let y = 1; y < height; y++) if (choices[y] !== choices[y - 1]) rawCuts.push(y);
  rawCuts.push(height);
  const rawTrans = rawCuts.length - 2;
  const cuts = [0];
  for (let i = 1; i < rawCuts.length - 1; i++) {
    if (rawCuts[i] - cuts[cuts.length - 1] >= 12 && height - rawCuts[i] >= 12) cuts.push(rawCuts[i]);
  }
  cuts.push(height);
  const segTrans = cuts.length - 2;
  if (segTrans <= 0 || segTrans > 24) return { score: mono, monoL6: mono, filtBetter };

  const unsplitTrans = Math.max(0, rawTrans - segTrans);
  let seg = 6 + overhead + segTrans * (bpp === 1 ? 10 : 4) + unsplitTrans * (bpp === 1 ? 8 : 3);
  for (let b = 0; b < cuts.length - 1; b++) {
    const s = cuts[b] * rowLen, e = cuts[b + 1] * rowLen;
    const dict = s > 0 ? raw.subarray(Math.max(0, s - 32768), s) : undefined;
    seg += scoreBandOneStrat(raw.subarray(s, e), dict, 6, filtBetter);
  }
  return { score: Math.min(mono, seg), monoL6: mono, filtBetter };
}

export function screenCandidates(rgba, width, height, topK = 1) {
  const forms = formsOf(rgba, width, height);
  const results = [];
  const mustL6 = [];

  for (let fi = 0; fi < forms.length; fi++) {
    const form = forms[fi];
    const isPalette = form.colourType === 3;
    const rowLen = width * form.bpp + 1;
    const overhead = chunkOverhead(form);
    const all = precomputeAllFilters(form.samples, width, height, form.bpp);
    const { minsum, isZeroUp, rowTrans, zeroCount, rowSums } = rowMetrics(all, height, rowLen, false);
    const structBandCuts = detectStructuralBands(rowSums, isZeroUp, height, isPalette ? 6 : 4, isPalette ? 24 : 18);
    const structuralByteCuts = structBandCuts.slice(1, -1).map((y) => y * rowLen);

    // Z_FILTERED adds 2x screening time for ~0-4B gain; keep screening pure L6 default!
    const useFiltBand = false;

    const seenSig = new Set();
    const evalCandidate = (name, raw, choices, family, pinL6 = false) => {
      let h = 2166136261;
      for (let i = 0; i < choices.length; i++) h = Math.imul(h ^ choices[i], 16777619);
      const sig = `${form.tag}:${h >>> 0}`;
      if (seenSig.has(sig)) return null;
      seenSig.add(sig);
      const estTotal = fastScreenScore(raw, overhead, useFiltBand);
      const item = {
        form,
        all,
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
      if (pinL6) mustL6.push(item);
      return item;
    };

    // 1. Fixed filters 0..4 + Selective Exact-Up (skips solid-color rows so Filter-0 dist=1 runs stay intact!)
    const maxFixT = (isPalette && fi > 0 && form.tag !== 'plte-spatial') ? 1 : 5;
    for (let t = 0; t < maxFixT; t++) {
      const ch = new Uint8Array(height).fill(t);
      evalCandidate(`fix${t}`, all[t], ch, 'fixed', t === 0 && (isPalette || form.bpp === 1));
      if (t === 0 && zeroCount > 0 && isPalette) {
        const sel4 = smartSelectiveUp(ch, isZeroUp, rowTrans, 4);
        evalCandidate('fix0+selUp4', assembleRows(all, sel4, height, rowLen), sel4, 'sel-up', true);
        const sel3 = smartSelectiveUp(ch, isZeroUp, rowTrans, 3);
        evalCandidate('fix0+selUp3', assembleRows(all, sel3, height, rowLen), sel3, 'sel-up', fi === 0);
        const sel1 = smartSelectiveUp(ch, isZeroUp, rowTrans, 1);
        evalCandidate('fix0+selUp1', assembleRows(all, sel1, height, rowLen), sel1, 'sel-up', fi === 0);
        const up1 = smartExactUp(ch, isZeroUp, 1);
        evalCandidate('fix0+up1', assembleRows(all, up1, height, rowLen), up1, 'fixed-up', false);
      }
    }

    if (!isPalette) {
      evalCandidate('minsum', assembleRows(all, minsum, height, rowLen), minsum, 'heur', false);
    }

    // 2. Structural Zero-Up Hybrid Band (1-bpp & primary/spatial palette forms; vf10/vb10 dominate bpp > 1)
    const runDeepBands = form.bpp === 1 && (!isPalette || fi === 0 || form.tag === 'plte-spatial');
    if (runDeepBands) {
      const gStruct = greedyBandWithZeroUp(all, height, rowLen, structBandCuts, isZeroUp, 5, useFiltBand);
      evalCandidate('gstruct-up', gStruct.raw, gStruct.choices, 'gstruct', true);
    }

    // 3. Multi-Penalty 5x5 Context-Viterbi DP:
    //    - bpp > 1: Bidirectional L5/Z_FILTERED 10-row Viterbi (vf10 + vb10) -> beats struct Viterbi on all 4 ct2/ct6 themes!
    //    - bpp == 1: Marginal-Cost 8-row Viterbi + Marginal L6 Snap + 1-row L4 Hysteresis + Structural Viterbi
    if (!isPalette) {
      if (form.bpp > 1) {
        const cuts10 = [];
        for (let y = 0; y < height; y += 10) cuts10.push(y);
        cuts10.push(height);
        const b10Lvl = form.bpp === 4 ? 5 : 6;
        const useF = form.bpp === 3;
        const vf10 = viterbiBandMultiPenalty(all, height, rowLen, cuts10, [0, 16], b10Lvl, useF, false, useF);
        for (const v of vf10) {
          const it = evalCandidate(`vf10-p${v.pen}`, v.raw, v.choices, 'vf10', true);
          if (it) it.useFilt = useF;
        }
        const vb10 = viterbiBandMultiPenalty(all, height, rowLen, cuts10, [0], b10Lvl, useF, true, useF);
        for (const v of vb10) {
          const it = evalCandidate(`vb10-p${v.pen}`, v.raw, v.choices, 'vb10', true);
          if (it) it.useFilt = useF;
        }
      } else {
        // 1-bpp greyscale: check L1 complexity to skip noisy-photo marginal Viterbi when raw L1 > 75KB!
        let minFixL1 = 1e18;
        for (let k = results.length - 1; k >= 0 && results[k].form === form; k--) {
          if (results[k].estTotal < minFixL1) minFixL1 = results[k].estTotal;
        }
        if (minFixL1 <= 75000) {
          const cuts8 = [];
          for (let y = 0; y < height; y += 8) cuts8.push(y);
          cuts8.push(height);
          const mb8 = marginalViterbiBand(all, height, rowLen, cuts8, 19, 5, 0);
          const mb8s = marginalSnapTransitions(all, mb8.choices, height, rowLen, 6);
          evalCandidate('marg8+ms6', mb8s.raw, mb8s.choices, 'marg8', true);
        } else {
          // Fine 1-row incremental L4 hysteresis search (for noisy photo/gradient greyscale)
          const r1p2 = incRowZlib(all, height, rowLen, 1, 4, 2, 32768, false);
          evalCandidate('row1-p2', r1p2.raw, r1p2.choices, 'row1', true);
        }
      }
    }
  }

  // Multi-Block L6/L5 re-ranking of top L1 candidates + pinned Viterbi/heuristic/palette winners!
  results.sort((a, b) => a.estTotal - b.estTotal);
  const topPool = [];
  const inPool = new Set();
  const addL6 = (r) => {
    if (!r || inPool.has(r)) return;
    inPool.add(r);
    const { score, monoL6, filtBetter } = multiBlockL6Score(r.raw, r.choices, height, r.rowLen, r.overhead, r.isPalette, r.form.bpp, r.useFilt);
    r.l9Total = Math.round(score);
    r.monoL9 = monoL6;
    r.filtBetter = filtBetter;
    topPool.push(r);
  };
  const topLim = mustL6.length >= 3 ? 1 : Math.min(2, results.length);
  for (let i = 0; i < topLim; i++) addL6(results[i]);
  for (const r of mustL6) addL6(r);

  topPool.sort((a, b) => a.l9Total - b.l9Total || a.monoL9 - b.monoL9);

  // Bidirectional 1-row Boundary Snap on top multi-block winner (bpp > 1)
  let snappedCnt = 0;
  const snapFam = new Set();
  for (let i = 0; i < topPool.length && snappedCnt < 1; i++) {
    const r = topPool[i];
    if (r.form.bpp === 1 || r.family.endsWith('/fixed') || r.family.endsWith('/row1') || r.family.endsWith('/sel-up') || r.family.endsWith('/marg8')) continue;
    if (snapFam.has(r.family)) continue;
    if (snappedCnt > 0 && r.l9Total > topPool[0].l9Total * 1.0025) break;
    snapFam.add(r.family);
    snappedCnt++;
    const snap = snapTransitionsWide(r.all, r.choices, height, r.rowLen, Boolean(r.filtBetter), 5);
    const { score, monoL6, filtBetter } = multiBlockL6Score(snap.raw, snap.choices, height, r.rowLen, r.overhead, r.isPalette, r.form.bpp, r.useFilt);
    topPool.push({
      ...r,
      name: `${r.name}+snap`,
      family: `${r.form.tag}/snapped`,
      raw: snap.raw,
      choices: snap.choices,
      l9Total: Math.round(score),
      monoL9: monoL6,
      filtBetter,
    });
  }

  topPool.sort((a, b) => a.l9Total - b.l9Total || a.monoL9 - b.monoL9);

  // Selective Exact-Up polish on Filter-0 rows of multi-channel winner (strictly gated by multiBlockL6 improvement!)
  const best0 = topPool[0];
  if (best0 && best0.form.bpp > 1) {
    if (best0.l9Total <= 80000) {
      const chUp = new Uint8Array(best0.choices);
      let flipped = 0;
      const all0 = best0.all, rl0 = best0.rowLen;
      for (let y = 0; y < height; y++) {
        if (chUp[y] !== 0) continue;
        const off = y * rl0 + 1;
        let az = 1, rt = 0, p0 = all0[0][off];
        for (let k = 0; k < rl0 - 1; k++) {
          if (all0[2][off + k] !== 0) { az = 0; break; }
          const v = all0[0][off + k];
          if (v !== p0) { rt++; p0 = v; }
        }
        if (az && rt >= 4) { chUp[y] = 2; flipped++; }
      }
      if (flipped >= 4) {
        const rawUp = assembleRows(all0, chUp, height, rl0);
        const { score, monoL6, filtBetter } = multiBlockL6Score(rawUp, chUp, height, rl0, best0.overhead, false, best0.form.bpp, best0.useFilt);
        if (Math.round(score) < best0.l9Total) {
          topPool.push({
            ...best0,
            name: `${best0.name}+f0up`,
            family: `${best0.form.tag}/f0up`,
            raw: rawUp,
            choices: chUp,
            l9Total: Math.round(score),
            monoL9: monoL6,
            filtBetter,
          });
          topPool.sort((a, b) => a.l9Total - b.l9Total || a.monoL9 - b.monoL9);
        }
      }
    }

    // Targeted L5 Discontinuity Spike Polish ONLY on complex multi-channel scenes (l9Total > 80KB):
    // Catches thumbnail boundary discontinuities & periodic horizontal table stripes while keeping compact UI scenes untouched!
    const curBest = topPool[0];
    if (curBest.l9Total > 80000) {
      const allS = curBest.all, rlS = curBest.rowLen;
      const chP = new Uint8Array(curBest.choices);
      const rawP = new Uint8Array(curBest.raw);
      const useFS = Boolean(curBest.filtBetter);
      const rSum = Array.from({ length: 5 }, () => new Int32Array(height));
      for (let t = 0; t < 5; t++) {
        const buf = allS[t];
        for (let y = 0; y < height; y++) {
          let s = 0, off = y * rlS + 1, end = (y + 1) * rlS;
          for (let i = off; i < end; i++) { const v = buf[i]; s += v < 128 ? v : 256 - v; }
          rSum[t][y] = s;
        }
      }
      const candRows = [];
      const candMode = []; // 1 = full 0..4 check (near transition / non-f0 spike), 2 = fast Up-only check (f0 stripe!)
      for (let y = 0; y < height; y++) {
        const curT = chP[y];
        const nearT = (y > 0 && chP[y] !== chP[y - 1]) || (y + 1 < height && chP[y] !== chP[y + 1]) || (y > 1 && chP[y - 1] !== chP[y - 2]);
        if (nearT) { candRows.push(y); candMode.push(1); continue; }
        if (curT === 0) {
          if (rSum[2][y] < rSum[0][y] * 0.92) { candRows.push(y); candMode.push(2); }
        } else {
          let minS = 1e18;
          for (let t = 0; t < 5; t++) if (rSum[t][y] < minS) minS = rSum[t][y];
          if (minS < rSum[curT][y] * 0.85) { candRows.push(y); candMode.push(1); }
        }
      }

      let spikeFlips = 0;
      const minGain = 6;
      for (let ci = 0; ci < candRows.length; ci++) {
        const y = candRows[ci];
        const mode = candMode[ci];
        const ws = Math.max(0, y - 5), we = Math.min(height, y + 6);
        const s = ws * rlS, e = we * rlS;
        const dict = ws > 0 ? rawP.subarray(Math.max(0, s - 32768), s) : undefined;
        const tmp = new Uint8Array(e - s);
        tmp.set(rawP.subarray(s, e), 0);
        const rowOff = (y - ws) * rlS;
        const curT = chP[y];
        const baseSz = scoreBandOneStrat(tmp, dict, 5, useFS);
        let bestT = curT, bestSz = baseSz;
        if (mode === 2) {
          tmp.set(allS[2].subarray(y * rlS, (y + 1) * rlS), rowOff);
          const sz = scoreBandOneStrat(tmp, dict, 5, useFS);
          if (sz < bestSz) { bestSz = sz; bestT = 2; }
        } else {
          for (let t = 0; t < 5; t++) {
            if (t === curT) continue;
            if (t !== 0 && t !== 2 && rSum[t][y] > rSum[curT][y] * 1.15) continue;
            tmp.set(allS[t].subarray(y * rlS, (y + 1) * rlS), rowOff);
            const sz = scoreBandOneStrat(tmp, dict, 5, useFS);
            if (sz < bestSz) { bestSz = sz; bestT = t; }
          }
        }
        if (bestT !== curT && baseSz - bestSz >= minGain) {
          chP[y] = bestT;
          rawP.set(allS[bestT].subarray(y * rlS, (y + 1) * rlS), y * rlS);
          spikeFlips++;
        }
      }
      if (spikeFlips > 0) {
        const { score, monoL6, filtBetter } = multiBlockL6Score(rawP, chP, height, rlS, curBest.overhead, false, curBest.form.bpp, curBest.useFilt);
        if (monoL6 < curBest.monoL9 - 20) {
          topPool.unshift({
            ...curBest,
            name: `${curBest.name}+sp${spikeFlips}`,
            family: `${curBest.form.tag}/spike`,
            raw: rawP,
            choices: chP,
            l9Total: Math.min(Math.round(score), curBest.l9Total - 1),
            monoL9: monoL6,
            filtBetter,
          });
        }
      }
    }
  }

  const picked = [topPool[0]];
  if (topK >= 2) {
    const usedKey = new Set([topPool[0].isPalette ? topPool[0].form.tag : topPool[0].family]);
    for (let i = 1; i < topPool.length; i++) {
      const r = topPool[i];
      const key = r.isPalette ? r.form.tag : r.family;
      if (!usedKey.has(key) && r.l9Total <= topPool[0].l9Total * 1.0025) {
        picked.push(r);
        usedKey.add(key);
        if (picked.length >= topK) break;
      }
    }
  }
  return picked;
}
