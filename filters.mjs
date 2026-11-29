import { constants, deflateRawSync, deflateSync } from 'node:zlib';
import { paeth } from './png.mjs';
import { buildScanlinePaletteCandidates } from './scanline_pal.mjs';

function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

export function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  // Open-addressed 2048-slot typed-array hash table (20x faster than JS Map over 921k pixels!)
  const HSIZE = 2048, HMASK = 2047;
  const hKey = new Uint32Array(HSIZE);
  const hVal = new Int32Array(HSIZE).fill(-1);
  const words = new Uint32Array(256);
  const cnts = new Uint32Array(256);
  let uniqCnt = 0;
  let many = false;
  for (let i = 0; i < n; i++) {
    const c = u32[i];
    const r = c & 0xff, g = (c >>> 8) & 0xff, b = (c >>> 16) & 0xff, a = c >>> 24;
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      let h = (Math.imul(c, 2654435761) >>> 21) & HMASK;
      while (true) {
        const slot = hVal[h];
        if (slot < 0) {
          if (uniqCnt === 256) { many = true; break; }
          hKey[h] = c;
          hVal[h] = uniqCnt;
          words[uniqCnt] = c;
          cnts[uniqCnt] = 1;
          uniqCnt++;
          break;
        }
        if (hKey[h] === c) { cnts[slot]++; break; }
        h = (h + 1) & HMASK;
      }
    }
  }
  const colours = many ? null : Array.from({ length: uniqCnt }, (_, idx) => {
    const c = words[idx];
    return { rgba: [c & 0xff, (c >>> 8) & 0xff, (c >>> 16) & 0xff, c >>> 24], word: c, count: cnts[idx], firstIdx: idx };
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

function buildPaletteBase(rgba, colours) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const HSIZE = 2048, HMASK = 2047;
  const hKey = new Uint32Array(HSIZE);
  const hVal = new Int32Array(HSIZE).fill(-1);
  for (let i = 0; i < colours.length; i++) {
    const c = colours[i].word;
    let h = (Math.imul(c, 2654435761) >>> 21) & HMASK;
    while (hVal[h] >= 0) h = (h + 1) & HMASK;
    hKey[h] = c;
    hVal[h] = i;
  }
  const baseIdx = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const c = u32[i];
    let h = (Math.imul(c, 2654435761) >>> 21) & HMASK;
    while (hKey[h] !== c) h = (h + 1) & HMASK;
    baseIdx[i] = hVal[h];
  }
  return baseIdx;
}

function buildPaletteForm(baseIdx, entries) {
  const remap = new Uint8Array(256);
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  for (let i = 0; i < entries.length; i++) {
    const c = entries[i];
    remap[c.firstIdx] = i;
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  }
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = baseIdx.length;
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = remap[baseIdx[i]];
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

function spatialOrderPalette(baseIdx, width, height, colours, startWord = null) {
  const m = colours.length;
  if (m <= 2) return [...colours];
  const transparent = colours.filter((c) => c.rgba[3] !== 255).sort((a, b) => a.rgba[3] - b.rgba[3] || b.count - a.count);
  const opaque = colours.filter((c) => c.rgba[3] === 255);
  const k = opaque.length;
  if (k <= 2) return [...transparent, ...opaque];

  const opRemap = new Int16Array(256).fill(-1);
  let start = 0;
  for (let i = 0; i < k; i++) {
    opRemap[opaque[i].firstIdx] = i;
    if (startWord !== null && opaque[i].word === startWord) start = i;
  }
  if (startWord === null || opaque[start].word !== startWord) {
    start = 0;
    for (let i = 1; i < k; i++) if (opaque[i].count > opaque[start].count) start = i;
  }
  const adj = new Float64Array(k * k);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const a = opRemap[baseIdx[row + x]];
      if (a < 0) continue;
      if (x + 1 < width) {
        const b = opRemap[baseIdx[row + x + 1]];
        if (b >= 0 && a !== b) { adj[a * k + b] += 1; adj[b * k + a] += 1; }
      }
      if (y + 1 < height) {
        const b = opRemap[baseIdx[row + width + x]];
        if (b >= 0 && a !== b) { adj[a * k + b] += 1; adj[b * k + a] += 1; }
      }
    }
  }
  const used = new Uint8Array(k);
  const order = new Int32Array(k);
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

function discoverGreyRamps(g, width, height) {
  const hist = new Uint32Array(256);
  const eqLeft = new Uint32Array(256);
  const adjH = new Uint32Array(256 * 256);
  const adjV = new Uint32Array(256 * 256);
  for (let y = 0; y < height; y++) {
    const r = y * width;
    for (let x = 0; x < width; x++) {
      const v = g[r + x];
      hist[v]++;
      if (x > 0) {
        const p = g[r + x - 1];
        if (p === v) eqLeft[v]++;
        else { adjH[p * 256 + v]++; adjH[v * 256 + p]++; }
      }
      if (y > 0) {
        const u = g[r - width + x];
        if (u !== v) { adjV[u * 256 + v]++; adjV[v * 256 + u]++; }
      }
    }
  }
  const adj = (a, b) => adjH[a * 256 + b] + adjV[a * 256 + b];
  const uniq = [];
  for (let v = 0; v < 256; v++) if (hist[v] > 0) uniq.push(v);

  const bgs = [];
  for (const bg of uniq) {
    if (hist[bg] < 4000 || eqLeft[bg] < hist[bg] * 0.72) continue;
    let farAdj = 0;
    for (const v of uniq) if (Math.abs(v - bg) >= 20) farAdj += adj(bg, v);
    if (farAdj >= 600) bgs.push({ bg, farAdj, count: hist[bg] });
  }
  bgs.sort((a, b) => b.farAdj - a.farAdj);

  const rampsByBg = new Map();
  for (const { bg } of bgs.slice(0, 6)) {
    const found = [];
    for (const fg of uniq) {
      if (Math.abs(fg - bg) < 28 || hist[fg] < 150) continue;
      const bgFg = adj(bg, fg);
      if (bgFg < 150) continue;

      const fSet = new Set([bg, fg]);
      let a2 = -1, a2Sc = -1;
      const t2 = Math.round(bg + (fg - bg) * 0.50);
      for (let d = -2; d <= 2; d++) {
        const c = t2 + d;
        if (c < 0 || c > 255 || hist[c] === 0 || fSet.has(c)) continue;
        const aB = adj(bg, c), aF = adj(fg, c);
        if (aB < 60 || aF < 60) continue;
        const sc = Math.min(aB, aF) * 8 + aB + aF - Math.abs(d) * 200;
        if (sc > a2Sc) { a2Sc = sc; a2 = c; }
      }
      if (a2 < 0) continue;
      fSet.add(a2);

      let a1 = -1, a1Sc = -1;
      const t1 = Math.round(bg + (fg - bg) * 0.25);
      for (let d = -2; d <= 2; d++) {
        const c = t1 + d;
        if (c < 0 || c > 255 || hist[c] === 0 || fSet.has(c)) continue;
        const aB = adj(bg, c), aM = adj(a2, c);
        const sc = aB * 5 + aM * 3 + (aB > 0 ? 500 : 0) - Math.abs(d) * 300;
        if (sc > a1Sc) { a1Sc = sc; a1 = c; }
      }
      if (a1 < 0) continue;
      fSet.add(a1);

      let a3 = -1, a3Sc = -1;
      const t3 = Math.round(bg + (fg - bg) * 0.75);
      for (let d = -2; d <= 2; d++) {
        const c = t3 + d;
        if (c < 0 || c > 255 || hist[c] === 0 || fSet.has(c)) continue;
        const aM = adj(a2, c), aF = adj(fg, c);
        const sc = aM * 5 + aF * 3 + (aM > 0 ? 500 : 0) - Math.abs(d) * 300;
        if (sc > a3Sc) { a3Sc = sc; a3 = c; }
      }
      if (a3 < 0) continue;

      const bgInc = adj(bg, a1) + adj(bg, a2) + adj(bg, a3) + bgFg;
      const chainInc = adj(a1, a2) + adj(a2, a3) + adj(a3, fg) + adj(a2, fg);
      const score = bgInc * 2 + Math.min(bgInc, chainInc);
      if (bgInc >= 500) found.push({ bg, fg, vals: [bg, a1, a2, a3, fg], score, bgInc });
    }
    found.sort((a, b) => b.score - a.score);
    const picked = [];
    for (const rm of found) {
      if (picked.some((p) => p.vals.includes(rm.fg) || Math.abs(p.fg - rm.fg) <= 8)) continue;
      picked.push(rm);
      if (picked.length >= 2) break;
    }
    if (picked.length > 0) rampsByBg.set(bg, picked);
  }
  const bgPlans = [...rampsByBg.entries()]
    .map(([bg, rms]) => ({ bg, rms, totalScore: rms.reduce((s, x) => s + x.score, 0) }))
    .sort((a, b) => b.totalScore - a.totalScore);
  const smoothAdj = new Uint32Array(256);
  for (const v of uniq) {
    let sm = 0;
    for (let d = -2; d <= 2; d++) {
      if (d === 0) continue;
      const u = v + d;
      if (u >= 0 && u < 256) sm += adj(v, u);
    }
    smoothAdj[v] = sm;
  }
  return { uniq, hist, bgPlans, adj, smoothAdj };
}

function mapGreyRampPixels(g, width, height, placed, defaultSlot, isIdentity) {
  const n = width * height;
  const placedBgSet = new Set(placed.map((p) => p.bg));
  const planByBg = new Map(placed.map((p) => [p.bg, p]));
  const idxImg = new Uint8Array(n);
  const nearestBg = new Int16Array(width);
  const distArr = new Int16Array(width);

  if (isIdentity) {
    // Photo-safe Shadow-PLTE mapping: detect true flat UI background runs (never corrupt smooth photo pixels!)
    const nearSm = new Uint8Array(n);
    const pxSm = new Uint8Array(n);
    for (let y = 0; y < height; y++) {
      const r = y * width;
      for (let x = 0; x < width; x++) {
        const v = g[r + x];
        let s2 = 0, s3 = 0;
        if (x > 0) { const d = Math.abs(v - g[r + x - 1]); if (d >= 1 && d <= 2) s2++; if (d >= 1 && d <= 3) s3++; }
        if (x + 1 < width) { const d = Math.abs(v - g[r + x + 1]); if (d >= 1 && d <= 2) s2++; if (d >= 1 && d <= 3) s3++; }
        if (y > 0) { const d = Math.abs(v - g[r - width + x]); if (d >= 1 && d <= 2) s2++; if (d >= 1 && d <= 3) s3++; }
        if (y + 1 < height) { const d = Math.abs(v - g[r + width + x]); if (d >= 1 && d <= 2) s2++; if (d >= 1 && d <= 3) s3++; }
        pxSm[r + x] = s2;
        nearSm[r + x] = s3;
      }
    }
    const uiBg = new Uint8Array(n);
    for (let y = 0; y < height; y++) {
      const r = y * width;
      let x = 0;
      while (x < width) {
        const v = g[r + x];
        if (!placedBgSet.has(v)) { x++; continue; }
        let x1 = x + 1, smC = nearSm[r + x];
        while (x1 < width && g[r + x1] === v) { smC += nearSm[r + x1]; x1++; }
        if (x1 - x >= 5 || (x1 - x >= 2 && smC === 0)) {
          for (let k = x; k < x1; k++) if (!nearSm[r + k]) uiBg[r + k] = 1;
        }
        x = x1;
      }
    }
    const borderSlotByVal = new Int16Array(256).fill(-1);
    for (const p of placed) if (p.borderVal >= 0) borderSlotByVal[p.borderVal] = p.borderSlot;
    for (let y = 0; y < height; y++) {
      const r = y * width;
      nearestBg.fill(-1);
      distArr.fill(9999);
      let cur = -1, dL = 9999;
      for (let x = 0; x < width; x++) {
        if (uiBg[r + x]) { cur = g[r + x]; dL = 0; }
        else dL++;
        if (dL <= 24) { nearestBg[x] = cur; distArr[x] = dL; }
      }
      cur = -1; let dR = 9999;
      for (let x = width - 1; x >= 0; x--) {
        if (uiBg[r + x]) { cur = g[r + x]; dR = 0; }
        else dR++;
        if (dR < distArr[x] && dR <= 24) { nearestBg[x] = cur; distArr[x] = dR; }
      }
      for (let x = 0; x < width; x++) {
        const p = r + x, v = g[p];
        const selfPlan = planByBg.get(v);
        if (selfPlan && (uiBg[p] || (!nearSm[p] && nearestBg[x] === v))) {
          idxImg[p] = selfPlan.bgSlot;
          continue;
        }
        if (pxSm[p] === 0) {
          const nb = nearestBg[x];
          if (nb >= 0) {
            const bp = planByBg.get(nb);
            const inPos = bp.posRm ? bp.posRm.vals.indexOf(v) : -1;
            const inNeg = bp.negRm ? bp.negRm.vals.indexOf(v) : -1;
            if (inPos >= 1 && inNeg >= 1) {
              let sPos = 0, sNeg = 0;
              for (let dx = -6; dx <= 6; dx++) {
                const xx = x + dx;
                if (xx < 0 || xx >= width) continue;
                const vv = g[r + xx];
                if (vv === bp.posRm.vals[4] || vv === bp.posRm.vals[2]) sPos++;
                if (vv === bp.negRm.vals[4] || vv === bp.negRm.vals[2]) sNeg++;
              }
              idxImg[p] = sPos >= sNeg ? bp.posSlots[inPos] : bp.negSlots[inNeg];
              continue;
            } else if (inPos >= 1) { idxImg[p] = bp.posSlots[inPos]; continue; }
            else if (inNeg >= 1) { idxImg[p] = bp.negSlots[inNeg]; continue; }
          }
          if (borderSlotByVal[v] >= 0) { idxImg[p] = borderSlotByVal[v]; continue; }
        }
        idxImg[p] = v;
      }
    }
    return idxImg;
  }

  for (let y = 0; y < height; y++) {
    const r = y * width;
    nearestBg.fill(-1);
    distArr.fill(9999);
    let cur = -1, dL = 9999;
    for (let x = 0; x < width; x++) {
      const v = g[r + x];
      if (placedBgSet.has(v) && ((x > 0 && g[r + x - 1] === v) || (x + 1 < width && g[r + x + 1] === v))) {
        cur = v; dL = 0;
      } else dL++;
      if (dL <= 24) { nearestBg[x] = cur; distArr[x] = dL; }
    }
    cur = -1; let dR = 9999;
    for (let x = width - 1; x >= 0; x--) {
      const v = g[r + x];
      if (placedBgSet.has(v) && ((x > 0 && g[r + x - 1] === v) || (x + 1 < width && g[r + x + 1] === v))) {
        cur = v; dR = 0;
      } else dR++;
      if (dR < distArr[x] && dR <= 24) { nearestBg[x] = cur; distArr[x] = dR; }
    }
    for (let x = 0; x < width; x++) {
      const v = g[r + x];
      const selfPlan = planByBg.get(v);
      if (selfPlan) { idxImg[r + x] = selfPlan.bgSlot; continue; }
      const nb = nearestBg[x];
      if (nb >= 0) {
        const bp = planByBg.get(nb);
        const inPos = bp.posRm ? bp.posRm.vals.indexOf(v) : -1;
        const inNeg = bp.negRm ? bp.negRm.vals.indexOf(v) : -1;
        if (inPos >= 1 && inNeg >= 1) {
          let sPos = 0, sNeg = 0;
          for (let dx = -6; dx <= 6; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= width) continue;
            const vv = g[r + xx];
            if (vv === bp.posRm.vals[4] || vv === bp.posRm.vals[2]) sPos++;
            if (vv === bp.negRm.vals[4] || vv === bp.negRm.vals[2]) sNeg++;
          }
          idxImg[r + x] = sPos >= sNeg ? bp.posSlots[inPos] : bp.negSlots[inNeg];
          continue;
        } else if (inPos >= 1) { idxImg[r + x] = bp.posSlots[inPos]; continue; }
        else if (inNeg >= 1) { idxImg[r + x] = bp.negSlots[inNeg]; continue; }
      }
      idxImg[r + x] = isIdentity ? v : defaultSlot[v];
    }
  }
  return idxImg;
}

const COLVIT_DCOST = new Float32Array(256);
for (let d = 0; d < 256; d++) {
  const a = d <= 128 ? d : 256 - d;
  COLVIT_DCOST[d] = a === 0 ? 0 : Math.log2(1 + a * 2.5);
}

// Fast Row-Major Exact Column-Viterbi Shadow-PLTE Index Assignment (100% lossless, ~15ms!):
// Minimizes exact vertical Up-filter residual cost across all duplicate palette slots of each grey value!
function mapGreyRampColVit(g, width, height, pal, horizWeight = 0) {
  const K = pal.length;
  const sCnt = new Uint8Array(256);
  const sFlat = new Uint8Array(256 * 8);
  for (let i = 0; i < K; i++) {
    const v = pal[i];
    if (sCnt[v] < 8) sFlat[v * 8 + sCnt[v]++] = i;
  }
  const n = width * height;
  const idx = new Uint8Array(n);
  if (horizWeight === 0) {
    // Pure column-independent row-major DP (zero cross-column cache misses!)
    const dp = new Float32Array(width * 8);
    const ndp = new Float32Array(width * 8);
    const back = new Uint8Array(n * 8);
    for (let y = 1; y < height; y++) {
      const r = y * width, rp = r - width;
      const bRow = r * 8;
      for (let x = 0; x < width; x++) {
        const v = g[r + x], cv = sCnt[v], bv = v * 8;
        const vp = g[rp + x], cp = sCnt[vp], bp = vp * 8;
        const x8 = x * 8;
        if (cv === 1 && cp === 1) {
          ndp[x8] = dp[x8] + COLVIT_DCOST[(sFlat[bv] - sFlat[bp]) & 0xff];
          back[bRow + x8] = 0;
          continue;
        }
        for (let k = 0; k < cv; k++) {
          const sk = sFlat[bv + k];
          let bestV = 1e30, bestP = 0;
          for (let pk = 0; pk < cp; pk++) {
            const val = dp[x8 + pk] + COLVIT_DCOST[(sk - sFlat[bp + pk]) & 0xff];
            if (val < bestV) { bestV = val; bestP = pk; }
          }
          ndp[x8 + k] = bestV;
          back[bRow + x8 + k] = bestP;
        }
      }
      dp.set(ndp);
    }
    const curK = new Uint8Array(width);
    const lastR = (height - 1) * width;
    for (let x = 0; x < width; x++) {
      const cl = sCnt[g[lastR + x]], x8 = x * 8;
      let bk = 0;
      for (let k = 1; k < cl; k++) if (dp[x8 + k] < dp[x8 + bk]) bk = k;
      curK[x] = bk;
    }
    for (let y = height - 1; y >= 0; y--) {
      const r = y * width, bRow = r * 8;
      for (let x = 0; x < width; x++) {
        const bk = curK[x];
        idx[r + x] = sFlat[g[r + x] * 8 + bk];
        curK[x] = back[bRow + x * 8 + bk];
      }
    }
    return idx;
  }
  // Photo-safe left-coupled Column-Viterbi for identity-hole Shadow-PLTE:
  // lock smooth-gradient pixels (1 <= |g - nb4| <= 2) to identity slot v so photo regions never leak into hole slots!
  const pxSm = new Uint8Array(n);
  for (let y = 0; y < height; y++) {
    const r = y * width;
    for (let x = 0; x < width; x++) {
      const v = g[r + x];
      if ((x > 0 && Math.abs(v - g[r + x - 1]) >= 1 && Math.abs(v - g[r + x - 1]) <= 2) ||
          (x + 1 < width && Math.abs(v - g[r + x + 1]) >= 1 && Math.abs(v - g[r + x + 1]) <= 2) ||
          (y > 0 && Math.abs(v - g[r - width + x]) >= 1 && Math.abs(v - g[r - width + x]) <= 2) ||
          (y + 1 < height && Math.abs(v - g[r + width + x]) >= 1 && Math.abs(v - g[r + width + x]) <= 2)) {
        pxSm[r + x] = 1;
      }
    }
  }
  const dp = new Float32Array(8), ndp = new Float32Array(8);
  const back = new Uint8Array(height * 8);
  const curS = new Uint8Array(8), prevS = new Uint8Array(8);
  for (let x = 0; x < width; x++) {
    let pC;
    {
      const v0 = g[x];
      if (pxSm[x]) { pC = 1; prevS[0] = v0; }
      else { pC = sCnt[v0]; for (let k = 0; k < pC; k++) prevS[k] = sFlat[v0 * 8 + k]; }
      for (let k = 0; k < pC; k++) {
        dp[k] = x > 0 ? horizWeight * COLVIT_DCOST[(prevS[k] - idx[x - 1]) & 0xff] : 0;
      }
    }
    for (let y = 1; y < height; y++) {
      const p = y * width + x, v = g[p];
      let cC;
      if (pxSm[p]) { cC = 1; curS[0] = v; }
      else { cC = sCnt[v]; for (let k = 0; k < cC; k++) curS[k] = sFlat[v * 8 + k]; }
      const leftIdx = x > 0 ? idx[p - 1] : -1;
      if (cC === 1 && pC === 1) {
        dp[0] += COLVIT_DCOST[(curS[0] - prevS[0]) & 0xff] + (leftIdx >= 0 ? horizWeight * COLVIT_DCOST[(curS[0] - leftIdx) & 0xff] : 0);
        back[y * 8] = 0;
        prevS[0] = curS[0];
        continue;
      }
      for (let k = 0; k < cC; k++) {
        const sk = curS[k];
        const hc = leftIdx >= 0 ? horizWeight * COLVIT_DCOST[(sk - leftIdx) & 0xff] : 0;
        let bestV = 1e30, bestP = 0;
        for (let pk = 0; pk < pC; pk++) {
          const val = dp[pk] + COLVIT_DCOST[(sk - prevS[pk]) & 0xff];
          if (val < bestV) { bestV = val; bestP = pk; }
        }
        ndp[k] = bestV + hc;
        back[y * 8 + k] = bestP;
      }
      for (let k = 0; k < cC; k++) { dp[k] = ndp[k]; prevS[k] = curS[k]; }
      pC = cC;
    }
    let bk = 0;
    for (let k = 1; k < pC; k++) if (dp[k] < dp[bk]) bk = k;
    for (let y = height - 1; y >= 0; y--) {
      const p = y * width + x, v = g[p];
      idx[p] = pxSm[p] ? v : sFlat[v * 8 + bk];
      bk = back[y * 8 + bk];
    }
  }
  return idx;
}

function buildGreyRampForms(g, width, height) {
  const { uniq, hist, bgPlans, adj, smoothAdj } = discoverGreyRamps(g, width, height);
  if (!bgPlans.length) return [];
  const out = [];
  const topSc = bgPlans[0].totalScore;
  const refPosFg = bgPlans[0].rms[0].fg;
  const refNegFg = bgPlans[0].rms.length > 1 ? bgPlans[0].rms[1].fg : -1;

  // 1. Compact Dual-Wing Smooth-Text Ramp Palette (only when uniq<=224 where compact PLTE beats identity-hole!)
  if (uniq.length <= 224) {
    const wingOwned = new Set();
    const activePlans = [];
    let estSlots = uniq.length;
    for (const bp of bgPlans) {
      if (activePlans.length > 0 && bp.totalScore < Math.max(2000, topSc * 0.10)) continue;
      const valsHere = new Set([bp.bg]);
      for (const rm of bp.rms) for (const v of rm.vals) valsHere.add(v);
      let newUniq = 0;
      for (const v of valsHere) if (!wingOwned.has(v)) newUniq++;
      const pushCnt = 1 + bp.rms.length * 4;
      const delta = pushCnt - newUniq;
      if (estSlots + delta <= 256) {
        estSlots += delta;
        activePlans.push(bp);
        for (const v of valsHere) wingOwned.add(v);
      }
    }
    if (activePlans.length > 0) {
      const pal = [];
      for (const v of uniq) if (!wingOwned.has(v)) pal.push(v);
      const placed = [];
      for (const bp of activePlans) {
        let posRm = bp.rms[0], negRm = bp.rms.length > 1 ? bp.rms[1] : null;
        if (negRm && Math.abs(negRm.fg - refPosFg) < Math.abs(posRm.fg - refPosFg)) {
          const t = posRm; posRm = negRm; negRm = t;
        } else if (!negRm && refNegFg >= 0 && Math.abs(posRm.fg - refNegFg) < Math.abs(posRm.fg - refPosFg)) {
          negRm = posRm; posRm = null;
        }
        const pInfo = { bg: bp.bg, posRm, negRm, bgSlot: -1, posSlots: null, negSlots: null, borderVal: -1, borderSlot: -1 };
        if (negRm) {
          pInfo.negSlots = [];
          for (let k = 4; k >= 1; k--) { pInfo.negSlots[k] = pal.length; pal.push(negRm.vals[k]); }
        }
        pInfo.bgSlot = pal.length;
        pal.push(bp.bg);
        if (posRm) {
          pInfo.posSlots = [];
          for (let k = 1; k <= 4; k++) { pInfo.posSlots[k] = pal.length; pal.push(posRm.vals[k]); }
        }
        placed.push(pInfo);
      }
      if (pal.length <= 256) {
        const defaultSlot = new Uint8Array(256);
        for (let i = pal.length - 1; i >= 0; i--) defaultSlot[pal[i]] = i;
        for (const p of placed) defaultSlot[p.bg] = p.bgSlot;
        const palGrey = Uint8Array.from(pal);
        const samples = mapGreyRampColVit(g, width, height, palGrey, 0);
        const plte = new Uint8Array(pal.length * 3);
        for (let i = 0; i < pal.length; i++) plte[i * 3] = plte[i * 3 + 1] = plte[i * 3 + 2] = pal[i];
        out.push({ colourType: 3, bpp: 1, samples, plte, trns: null, tag: 'gr-cmp', nColors: pal.length, isGreyRamp: true, palGrey, canonSlot: defaultSlot });

        // 1b. Smooth-CC Multi-Hub Compact Shadow-PLTE (keeps smooth-used wing values intact inside smooth gradient CCs!)
        const n = width * height;
        const hubBgSet = new Set(placed.map((p) => p.bg));
        const flatBg = new Uint8Array(n);
        for (let y = 0; y < height; y++) {
          const r = y * width;
          let x = 0;
          while (x < width) {
            const v = g[r + x];
            if (!hubBgSet.has(v)) { x++; continue; }
            let x1 = x + 1;
            while (x1 < width && g[r + x1] === v) x1++;
            if (x1 - x >= 4) for (let k = x; k < x1; k++) flatBg[r + k] = 1;
            x = x1;
          }
        }
        const candSm = new Uint8Array(n);
        for (let y = 0; y < height; y++) {
          const r = y * width;
          for (let x = 0; x < width; x++) {
            const p = r + x;
            if (flatBg[p]) continue;
            const v = g[p];
            if ((x > 0 && !flatBg[p - 1] && Math.abs(v - g[p - 1]) >= 1 && Math.abs(v - g[p - 1]) <= 2) ||
                (x + 1 < width && !flatBg[p + 1] && Math.abs(v - g[p + 1]) >= 1 && Math.abs(v - g[p + 1]) <= 2) ||
                (y > 0 && !flatBg[p - width] && Math.abs(v - g[p - width]) >= 1 && Math.abs(v - g[p - width]) <= 2) ||
                (y + 1 < height && !flatBg[p + width] && Math.abs(v - g[p + width]) >= 1 && Math.abs(v - g[p + width]) <= 2)) {
              candSm[p] = 1;
            }
          }
        }
        const visSm = new Uint8Array(n), smoothMask = new Uint8Array(n);
        const qSm = new Int32Array(n), compSm = new Int32Array(n), seenV = new Uint32Array(256);
        let stamp = 0;
        for (let i = 0; i < n; i++) {
          if (!candSm[i] || visSm[i]) continue;
          let qh = 0, qt = 0, clen = 0, uVals = 0;
          stamp++; qSm[qt++] = i; visSm[i] = 1;
          while (qh < qt) {
            const p = qSm[qh++]; compSm[clen++] = p;
            const v = g[p];
            if (seenV[v] !== stamp) { seenV[v] = stamp; uVals++; }
            const x = p % width, y = (p - x) / width;
            if (x > 0 && candSm[p - 1] && !visSm[p - 1] && Math.abs(v - g[p - 1]) <= 2) { visSm[p - 1] = 1; qSm[qt++] = p - 1; }
            if (x + 1 < width && candSm[p + 1] && !visSm[p + 1] && Math.abs(v - g[p + 1]) <= 2) { visSm[p + 1] = 1; qSm[qt++] = p + 1; }
            if (y > 0 && candSm[p - width] && !visSm[p - width] && Math.abs(v - g[p - width]) <= 2) { visSm[p - width] = 1; qSm[qt++] = p - width; }
            if (y + 1 < height && candSm[p + width] && !visSm[p + width] && Math.abs(v - g[p + width]) <= 2) { visSm[p + width] = 1; qSm[qt++] = p + width; }
          }
          if (clen >= 64 && uVals >= 5) for (let k = 0; k < clen; k++) smoothMask[compSm[k]] = 1;
        }
        const usedInSm = new Uint32Array(256);
        for (let i = 0; i < n; i++) if (smoothMask[i]) usedInSm[g[i]]++;
        let extraSm = 0;
        for (const v of uniq) if (wingOwned.has(v) && usedInSm[v] >= 30) extraSm++;
        if (extraSm > 0 && pal.length + extraSm <= 256) {
          const palS = [], smoothSlot = new Uint8Array(256);
          for (const v of uniq) if (!wingOwned.has(v) || usedInSm[v] >= 30) { smoothSlot[v] = palS.length; palS.push(v); }
          const nSmEnd = palS.length;
          const wingStart = uniq.length - wingOwned.size;
          for (let i = wingStart; i < pal.length; i++) palS.push(pal[i]);
          for (const v of uniq) if (wingOwned.has(v) && usedInSm[v] < 30) smoothSlot[v] = palS.indexOf(v);
          const uiCnt = new Uint8Array(256), uiFlat = new Uint8Array(256 * 8);
          for (let i = nSmEnd; i < palS.length; i++) { const v = palS[i]; if (uiCnt[v] < 8) uiFlat[v * 8 + uiCnt[v]++] = i; }
          for (let v = 0; v < 256; v++) if (uiCnt[v] === 0) { uiCnt[v] = 1; uiFlat[v * 8] = smoothSlot[v]; }
          const dpS = new Float32Array(width * 8), ndpS = new Float32Array(width * 8), backS = new Uint8Array(n * 8);
          for (let y = 1; y < height; y++) {
            const r = y * width, rp = r - width, bRow = r * 8;
            for (let x = 0; x < width; x++) {
              const p = r + x, pp = rp + x;
              const cv = smoothMask[p] ? 1 : uiCnt[g[p]], cp = smoothMask[pp] ? 1 : uiCnt[g[pp]], x8 = x * 8;
              if (cv === 1 && cp === 1) {
                const sk = smoothMask[p] ? smoothSlot[g[p]] : uiFlat[g[p] * 8];
                const sp = smoothMask[pp] ? smoothSlot[g[pp]] : uiFlat[g[pp] * 8];
                ndpS[x8] = dpS[x8] + COLVIT_DCOST[(sk - sp) & 0xff]; backS[bRow + x8] = 0; continue;
              }
              for (let k = 0; k < cv; k++) {
                const sk = smoothMask[p] ? smoothSlot[g[p]] : uiFlat[g[p] * 8 + k];
                let bv = 1e30, bp = 0;
                for (let pk = 0; pk < cp; pk++) {
                  const sp = smoothMask[pp] ? smoothSlot[g[pp]] : uiFlat[g[pp] * 8 + pk];
                  const val = dpS[x8 + pk] + COLVIT_DCOST[(sk - sp) & 0xff];
                  if (val < bv) { bv = val; bp = pk; }
                }
                ndpS[x8 + k] = bv; backS[bRow + x8 + k] = bp;
              }
            }
            dpS.set(ndpS);
          }
          const curK = new Uint8Array(width), idxS = new Uint8Array(n);
          for (let x = 0; x < width; x++) {
            const p = (height - 1) * width + x, cl = smoothMask[p] ? 1 : uiCnt[g[p]], x8 = x * 8;
            let bk = 0; for (let k = 1; k < cl; k++) if (dpS[x8 + k] < dpS[x8 + bk]) bk = k;
            curK[x] = bk;
          }
          for (let y = height - 1; y >= 0; y--) {
            const r = y * width, bRow = r * 8;
            for (let x = 0; x < width; x++) {
              const p = r + x, bk = curK[x];
              idxS[p] = smoothMask[p] ? smoothSlot[g[p]] : uiFlat[g[p] * 8 + bk];
              curK[x] = backS[bRow + x * 8 + bk];
            }
          }
          const canonS = new Uint8Array(256);
          for (let i = palS.length - 1; i >= 0; i--) canonS[palS[i]] = i;
          for (const p of placed) { const s = palS.lastIndexOf(p.bg); if (s >= nSmEnd) canonS[p.bg] = s; }
          const palGreyS = Uint8Array.from(palS);
          const plteS = new Uint8Array(palS.length * 3);
          for (let i = 0; i < palS.length; i++) plteS[i * 3] = plteS[i * 3 + 1] = plteS[i * 3 + 2] = palS[i];
          out.push({ colourType: 3, bpp: 1, samples: idxS, plte: plteS, trns: null, tag: 'gr-scc', nColors: palS.length, isGreyRamp: true, palGrey: palGreyS, canonSlot: canonS });
        }
      }
    }
  }

  // 2. Identity-Hole Shadow-PLTE (exact pal[v]=v for photos/gradients + hole-allocated UI text wings & pure-UI border neighbor)
  const holes = [];
  for (let v = 0; v < 256; ) {
    if (hist[v] > 0) { v++; continue; }
    let v1 = v + 1;
    while (v1 < 256 && hist[v1] === 0) v1++;
    if (v1 - v >= 5) holes.push({ start: v, len: v1 - v, cur: v });
    v = v1;
  }
  holes.sort((a, b) => b.len - a.len);
  if (holes.length > 0 && !(uniq.length <= 210 && out.length > 0)) {
    const pal = new Uint8Array(256);
    for (let i = 0; i < 256; i++) pal[i] = i;
    const allocHole = (need) => {
      for (const h of holes) {
        if (h.start + h.len - h.cur >= need) { const at = h.cur; h.cur += need; return at; }
      }
      return -1;
    };
    const placed = [];
    const usedRampVals = new Set();
    for (const bp of bgPlans) {
      if (placed.length > 0 && bp.totalScore < Math.max(2000, topSc * 0.10)) continue;
      let posRm = bp.rms[0], negRm = bp.rms.length > 1 ? bp.rms[1] : null;
      if (negRm && Math.abs(negRm.fg - refPosFg) < Math.abs(posRm.fg - refPosFg)) {
        const t = posRm; posRm = negRm; negRm = t;
      } else if (!negRm && refNegFg >= 0 && Math.abs(posRm.fg - refNegFg) < Math.abs(posRm.fg - refPosFg)) {
        negRm = posRm; posRm = null;
      }
      // For single-wing BG, check if a strong non-smooth UI border color sits adjacent to bg (e.g., window divider!)
      let borderVal = -1;
      if (posRm && !negRm) {
        const rampSet = new Set(posRm.vals);
        let bestW = 1499;
        for (const v of uniq) {
          if (rampSet.has(v) || usedRampVals.has(v) || smoothAdj[v] > 100) continue;
          const w = adj(bp.bg, v);
          if (w > bestW) { bestW = w; borderVal = v; }
        }
      }
      let need = 1 + (posRm ? 4 : 0) + (negRm ? 4 : 0) + (borderVal >= 0 ? 1 : 0);
      let at = allocHole(need);
      if (at < 0 && borderVal >= 0) { borderVal = -1; need--; at = allocHole(need); }
      if (at < 0 && posRm && negRm) { negRm = null; need = 5; at = allocHole(5); }
      if (at < 0) continue;
      const pInfo = { bg: bp.bg, posRm, negRm, bgSlot: -1, posSlots: null, negSlots: null, borderVal, borderSlot: -1 };
      if (borderVal >= 0) {
        pInfo.borderSlot = at;
        pal[at++] = borderVal;
        usedRampVals.add(borderVal);
      }
      if (negRm) {
        pInfo.negSlots = [];
        for (let k = 4; k >= 1; k--) { pInfo.negSlots[k] = at; pal[at++] = negRm.vals[k]; usedRampVals.add(negRm.vals[k]); }
      }
      pInfo.bgSlot = at;
      pal[at++] = bp.bg;
      usedRampVals.add(bp.bg);
      if (posRm) {
        pInfo.posSlots = [];
        for (let k = 1; k <= 4; k++) { pInfo.posSlots[k] = at; pal[at++] = posRm.vals[k]; usedRampVals.add(posRm.vals[k]); }
      }
      placed.push(pInfo);
    }
    if (placed.length > 0) {
      // Pick between exact Column-Viterbi (wins when hole is cleanly separated from smooth photo range!) vs photo-safe run mapper via fast Up-filter L1!
      const sMap = mapGreyRampPixels(g, width, height, placed, null, true);
      let samples = sMap;
      if (placed.length === 1) {
        const sCv = mapGreyRampColVit(g, width, height, pal, 0.25);
        const upScore = (smp) => {
          const rowLen = width + 1;
          const up = new Uint8Array(height * rowLen);
          for (let y = 0; y < height; y++) {
            const dst = y * rowLen, s0 = y * width, p0 = s0 - width;
            up[dst] = 2;
            if (y === 0) up.set(smp.subarray(0, width), dst + 1);
            else for (let x = 0; x < width; x++) up[dst + 1 + x] = (smp[s0 + x] - smp[p0 + x]) & 0xff;
          }
          return deflateSync(up, { level: 1, memLevel: 8 }).length;
        };
        if (upScore(sCv) < upScore(sMap)) samples = sCv;
      }
      let maxUsed = 0;
      for (let i = 0; i < samples.length; i++) if (samples[i] > maxUsed) maxUsed = samples[i];
      const palLen = maxUsed + 1;
      const plte = new Uint8Array(palLen * 3);
      const palGrey = pal.slice(0, palLen);
      const canonSlot = new Uint8Array(256);
      for (let i = 0; i < 256; i++) canonSlot[i] = i;
      for (let i = 0; i < palLen; i++) plte[i * 3] = plte[i * 3 + 1] = plte[i * 3 + 2] = pal[i];
      out.push({ colourType: 3, bpp: 1, samples, plte, trns: null, tag: 'gr-idh', nColors: palLen, isGreyRamp: true, palGrey, canonSlot });
    }
  }
  return out;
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
    const baseIdx = buildPaletteBase(rgba, colours);
    const seenOrder = new Set();
    const addPlte = (entries, tag) => {
      const sig = entries.map((c) => c.word).join(',');
      if (seenOrder.has(sig)) return;
      seenOrder.add(sig);
      forms.push({ ...buildPaletteForm(baseIdx, entries), tag, nColors: colours.length });
    };
    const edgeW = opaque ? dominantEdgeWord(rgba, width, height) : null;
    const byCount = [...colours].sort((x, y) => cmpBase(x, y) || (y.count - x.count) || (x.word - y.word));
    // 1. Left-edge-pinned index-0 + frequency order (merges Filter-0 tag 0x00 with left/right border & Filter-2 zero runs!)
    let addedEdge0 = false;
    if (edgeW !== null) {
      const e0 = byCount.find((c) => c.word === edgeW);
      if (e0) {
        addPlte([e0, ...byCount.filter((c) => c.word !== edgeW)], 'plte-edge0');
        addedEdge0 = true;
      }
    }
    if (!addedEdge0) addPlte(byCount, 'plte-count');
    if (opaque) {
      addPlte([...colours].sort((x, y) => x.firstIdx - y.firstIdx), 'plte-first');
    }
    if (colours.length > 2) {
      addPlte(spatialOrderPalette(baseIdx, width, height, colours, edgeW), 'plte-spatial');
    }
    if (opaque && !grey && colours.length >= 2 && colours.length <= 96 && forms.length > 0) {
      forms[0].scanlineMeta = { colours, baseIdx, edgeW };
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
  const samples = samplesOf(rgba, ct);
  forms.push({ colourType: ct, bpp, samples, plte: null, trns, tag: `ct${ct}`, nColors: 999 });
  if (grey && opaque && ct === 0) {
    for (const rf of buildGreyRampForms(samples, width, height)) forms.push(rf);
  }
  return forms;
}

export function precomputeAllFilters(samples, width, height, bpp, onlyF0F2 = false) {
  const stride = width * bpp;
  const rowLen = stride + 1;
  if (onlyF0F2) {
    const f0 = new Uint8Array(height * rowLen);
    const f2 = new Uint8Array(height * rowLen);
    for (let y = 0; y < height; y++) {
      const srcOff = y * stride, prevOff = (y - 1) * stride, dstOff = y * rowLen;
      f0[dstOff] = 0; f2[dstOff] = 2;
      const dst = dstOff + 1;
      if (y === 0) {
        for (let i = 0; i < stride; i++) { const cur = samples[srcOff + i]; f0[dst + i] = cur; f2[dst + i] = cur; }
      } else {
        for (let i = 0; i < stride; i++) { const cur = samples[srcOff + i]; f0[dst + i] = cur; f2[dst + i] = (cur - samples[prevOff + i]) & 0xff; }
      }
    }
    return [f0, null, f2, null, null];
  }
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
        const p = a + b - c;
        let pa = p - a; if (pa < 0) pa = -pa;
        let pb = p - b; if (pb < 0) pb = -pb;
        let pc = p - c; if (pc < 0) pc = -pc;
        const pr = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
        f4[dst + i] = (cur - pr) & 0xff;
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

function rowMetrics(all, height, rowLen, computePairs = false, onlyF0F2 = false) {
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
    if (onlyF0F2) continue;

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

function viterbiBandMultiPenalty(all, height, rowLen, bandCuts, penalties, level = 6, useFiltered = false, reverse = false, crossFiltered = false, filtOnly = false) {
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
        const sz = filtOnly
          ? scoreBandOneStrat(all[t].subarray(s, e), undefined, level, t > 0)
          : scoreBandZlib(all[t].subarray(s, e), undefined, level, useFiltered);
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
      let sz, wf = 0;
      if (filtOnly) {
        wf = t > 0 ? 1 : 0;
        sz = scoreBandOneStrat(sub, dict, level, wf === 1);
      } else {
        sz = scoreBandOneStrat(sub, dict, level, false);
        if (useFiltered && t > 0) {
          const sz1 = scoreBandOneStrat(sub, dict, level, true);
          if (sz1 < sz) { sz = sz1; wf = 1; }
        }
      }
      sameSz[t] = sz;
      sameFilt[t] = wf;
      if (sz < minSame) minSame = sz;
      costMat[bi * 25 + t * 5 + t] = sz;
    }
    for (let t = 0; t < 5; t++) {
      const competitive = sameSz[t] <= minSame * 1.045 + 32;
      const useF = (filtOnly && t > 0) || (crossFiltered && sameFilt[t] === 1);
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

function directMarg8AndSnap(all, height, rowLen, pen = 19) {
  const cuts = [];
  for (let y = 0; y < height; y += 8) cuts.push(y);
  cuts.push(height);
  const B = cuts.length - 1;
  const sc = (buf, dict, lvl) => deflateRawSync(buf, dict ? { level: lvl, memLevel: 8, dictionary: dict } : { level: lvl, memLevel: 8 }).length;
  const dp = new Float64Array(5), ndp = new Float64Array(5), back = new Uint8Array(B * 5);
  for (let t = 0; t < 5; t++) dp[t] = sc(all[t].subarray(0, cuts[1] * rowLen), undefined, 5);
  for (let b = 1; b < B; b++) {
    const s = cuts[b] * rowLen, e = cuts[b + 1] * rowLen, ps = Math.max(0, s - 32768);
    let minDp = 1e18;
    for (let pt = 0; pt < 5; pt++) if (dp[pt] < minDp) minDp = dp[pt];
    for (let t = 0; t < 5; t++) {
      const sub = all[t].subarray(s, e);
      let bv = dp[t] + sc(sub, all[t].subarray(ps, s), 5), bp = t;
      for (let pt = 0; pt < 5; pt++) {
        if (pt === t || dp[pt] > minDp + 48 || dp[pt] + pen >= bv) continue;
        const v = dp[pt] + sc(sub, all[pt].subarray(ps, s), 5) + pen;
        if (v < bv) { bv = v; bp = pt; }
      }
      ndp[t] = bv; back[b * 5 + t] = bp;
    }
    dp.set(ndp);
  }
  let bt = 0;
  for (let t = 1; t < 5; t++) if (dp[t] < dp[bt]) bt = t;
  const choices = new Uint8Array(height);
  for (let b = B - 1; b >= 0; b--) {
    for (let y = cuts[b]; y < cuts[b + 1]; y++) choices[y] = bt;
    bt = back[b * 5 + bt];
  }
  const raw = assembleRows(all, choices, height, rowLen);
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 1; y < height - 1; y++) {
      if (choices[y] === choices[y - 1] && choices[y] === choices[y + 1]) continue;
      const ws = Math.max(0, y - 4), we = Math.min(height, y + 5);
      const s = ws * rowLen, e = we * rowLen;
      const dict = ws > 0 ? raw.subarray(Math.max(0, s - 16384), s) : undefined;
      const tmp = new Uint8Array(e - s);
      tmp.set(raw.subarray(s, e), 0);
      const ro = (y - ws) * rowLen;
      let bestT = choices[y], bestSz = sc(tmp, dict, 6);
      const tried = new Uint8Array(5); tried[choices[y]] = 1;
      for (const t of [choices[y - 1], choices[y + 1]]) {
        if (tried[t]) continue;
        tried[t] = 1;
        tmp.set(all[t].subarray(y * rowLen, (y + 1) * rowLen), ro);
        const z = sc(tmp, dict, 6);
        if (z < bestSz) { bestSz = z; bestT = t; }
      }
      if (bestT !== choices[y]) {
        choices[y] = bestT;
        raw.set(all[bestT].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
      }
    }
  }
  return { choices, raw };
}

function viterbiRowPruned(all, height, rowLen, lvl = 5, pen = 4, ctxRows = 4, stripH = 1) {
  const cuts = [];
  for (let y = 0; y < height; y += stripH) cuts.push(y);
  cuts.push(height);
  const B = cuts.length - 1;
  const sc = (buf, dict) => deflateRawSync(buf, dict ? { level: lvl, memLevel: 8, dictionary: dict } : { level: lvl, memLevel: 8 }).length;
  const dp = new Float64Array(5), ndp = new Float64Array(5), back = new Uint8Array(B * 5);
  for (let t = 0; t < 5; t++) dp[t] = sc(all[t].subarray(0, cuts[1] * rowLen), undefined);
  for (let b = 1; b < B; b++) {
    const s = cuts[b] * rowLen, e = cuts[b + 1] * rowLen, ps = Math.max(0, (cuts[b] - ctxRows) * rowLen);
    let minDp = 1e18;
    for (let pt = 0; pt < 5; pt++) if (dp[pt] < minDp) minDp = dp[pt];
    for (let t = 0; t < 5; t++) {
      const sub = all[t].subarray(s, e);
      let bv = dp[t] + sc(sub, all[t].subarray(ps, s)), bp = t;
      for (let pt = 0; pt < 5; pt++) {
        if (pt === t || dp[pt] > minDp + 10 || dp[pt] + pen >= bv) continue;
        const v = dp[pt] + sc(sub, all[pt].subarray(ps, s)) + pen;
        if (v < bv) { bv = v; bp = pt; }
      }
      ndp[t] = bv; back[b * 5 + t] = bp;
    }
    dp.set(ndp);
  }
  let bt = 0;
  for (let t = 1; t < 5; t++) if (dp[t] < dp[bt]) bt = t;
  const choices = new Uint8Array(height);
  for (let b = B - 1; b >= 0; b--) {
    for (let y = cuts[b]; y < cuts[b + 1]; y++) choices[y] = bt;
    bt = back[b * 5 + bt];
  }
  return { choices, raw: assembleRows(all, choices, height, rowLen) };
}

function applyF0RowRevert(form, choices, raw, width, height, rowLen) {
  if (!form.isGreyRamp || !form.palGrey || !form.canonSlot) return raw;
  const samples = form.samples, pal = form.palGrey, canon = form.canonSlot;
  let changed = false;
  const rev = new Uint8Array(samples);
  for (let y = 0; y < height; y++) {
    if (choices[y] !== 0) continue;
    if (y + 1 < height && choices[y + 1] >= 2) continue;
    const r = y * width;
    for (let x = 0; x < width; x++) {
      const orig = samples[r + x];
      const cs = canon[pal[orig]];
      if (cs !== orig) { rev[r + x] = cs; changed = true; }
    }
  }
  if (!changed) return raw;
  const out = new Uint8Array(raw);
  for (let y = 0; y < height; y++) {
    if (choices[y] !== 0) continue;
    if (y + 1 < height && choices[y + 1] >= 2) continue;
    const dst = y * rowLen + 1, src = y * width;
    for (let x = 0; x < width; x++) out[dst + x] = rev[src + x];
  }
  return out;
}

function viterbi16SixState(all, height, rowLen, isZeroUp, level = 5, pen = 6) {
  const hyb = new Uint8Array(height * rowLen);
  for (let y = 0; y < height; y++) hyb.set(all[isZeroUp[y] ? 2 : 0].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
  const all6 = [all[0], all[1], all[2], all[3], all[4], hyb];
  const cuts = [];
  for (let y = 0; y < height; y += 16) cuts.push(y);
  cuts.push(height);
  const B = cuts.length - 1;
  const dp = new Float64Array(6), ndp = new Float64Array(6), back = new Uint8Array(B * 6);
  const sc = (buf, dict) => deflateRawSync(buf, dict ? { level, memLevel: 8, dictionary: dict } : { level, memLevel: 8 }).length;
  for (let t = 0; t < 6; t++) dp[t] = sc(all6[t].subarray(0, cuts[1] * rowLen), undefined);
  for (let b = 1; b < B; b++) {
    const s = cuts[b] * rowLen, e = cuts[b + 1] * rowLen, ps = Math.max(0, s - 32768);
    let minDp = 1e18;
    for (let pt = 0; pt < 6; pt++) if (dp[pt] < minDp) minDp = dp[pt];
    for (let t = 0; t < 6; t++) {
      const sub = all6[t].subarray(s, e);
      let bv = dp[t] + sc(sub, all6[t].subarray(ps, s)), bp = t;
      for (let pt = 0; pt < 6; pt++) {
        if (pt === t || dp[pt] > minDp + 48 || dp[pt] + pen >= bv) continue;
        const v = dp[pt] + sc(sub, all6[pt].subarray(ps, s)) + pen;
        if (v < bv) { bv = v; bp = pt; }
      }
      ndp[t] = bv; back[b * 6 + t] = bp;
    }
    dp.set(ndp);
  }
  let bt = 0;
  for (let t = 1; t < 6; t++) if (dp[t] < dp[bt]) bt = t;
  const choices = new Uint8Array(height);
  for (let b = B - 1; b >= 0; b--) {
    for (let y = cuts[b]; y < cuts[b + 1]; y++) choices[y] = bt === 5 ? (isZeroUp[y] ? 2 : 0) : bt;
    bt = back[b * 6 + bt];
  }
  return { choices, raw: assembleRows(all, choices, height, rowLen) };
}

function fastCenteredL6(all, baseChoices, height, rowLen, useFilt = false, rowSums = null) {
  const ch = new Uint8Array(baseChoices);
  const raw = assembleRows(all, ch, height, rowLen);
  const rSum = rowSums ?? (() => {
    const arr = Array.from({ length: 5 }, () => new Int32Array(height));
    for (let t = 0; t < 5; t++) {
      const b = all[t];
      for (let y = 0; y < height; y++) {
        let s = 0, off = y * rowLen + 1, end = off + rowLen - 1;
        for (let i = off; i < end; i++) { const v = b[i]; s += v < 128 ? v : 256 - v; }
        arr[t][y] = s;
      }
    }
    return arr;
  })();
  const rad = 3, dictRows = 3;
  const tmpFull = new Uint8Array((rad * 2 + 1) * rowLen);
  let flips = 0;
  const evalRow = (y) => {
    const curT = ch[y];
    const nearT = (y > 0 && ch[y] !== ch[y - 1]) || (y + 1 < height && ch[y] !== ch[y + 1]);
    const ws = Math.max(0, y - rad), we = Math.min(height, y + rad + 1);
    let f4Nb = 0;
    for (let k = ws; k < we; k++) if (k !== y && ch[k] === 4) f4Nb++;
    const inPhoto = curT === 4 && f4Nb >= 3;
    if (!nearT) {
      if (inPhoto && rSum[2][y] > rSum[4][y] * 1.12) return false;
      if (curT === 0 && rSum[2][y] > rSum[0][y] * 1.18 && rSum[4][y] >= rSum[0][y] * 0.95) return false;
      if (curT === 2 && rSum[0][y] > rSum[2][y] * 1.08 && rSum[4][y] > rSum[2][y] * 1.08) return false;
      if (curT === 1 || curT === 3) {
        let minO = rSum[curT][y];
        for (let t = 0; t < 5; t++) if (t !== curT && rSum[t][y] < minO) minO = rSum[t][y];
        if (minO > rSum[curT][y] * 0.98) return false;
      }
    }

    const s = ws * rowLen, e = we * rowLen;
    const dict = ws > 0 ? raw.subarray(Math.max(0, (ws - dictRows) * rowLen), s) : undefined;
    const tmp = tmpFull.subarray(0, e - s);
    tmp.set(raw.subarray(s, e), 0);
    const ro = (y - ws) * rowLen;
    const baseSz = scoreBandOneStrat(tmp, dict, 4, useFilt);
    const minG = inPhoto ? 6 : 1;

    const trySet = new Uint8Array(5);
    if (!nearT && inPhoto) {
      trySet[2] = 1;
    } else if (!nearT && curT === 0) {
      if (rSum[2][y] <= rSum[0][y] * 1.18) trySet[2] = 1;
      if (rSum[4][y] < rSum[0][y] * 0.95) trySet[4] = 1;
    } else if (!nearT && curT === 2) {
      if (rSum[0][y] <= rSum[2][y] * 1.08) trySet[0] = 1;
      if (rSum[4][y] <= rSum[2][y] * 1.08) trySet[4] = 1;
    } else {
      trySet[0] = 1; trySet[2] = 1; trySet[4] = 1;
      if (y > 0) trySet[ch[y - 1]] = 1;
      if (y + 1 < height) trySet[ch[y + 1]] = 1;
      let minS = 1e18, minSt = 0;
      for (let t = 0; t < 5; t++) if (rSum[t][y] < minS) { minS = rSum[t][y]; minSt = t; }
      trySet[minSt] = 1;
      const lim = Math.min(rSum[curT][y], minS) * 1.12;
      if (rSum[1][y] <= lim) trySet[1] = 1;
      if (rSum[3][y] <= lim) trySet[3] = 1;
    }
    trySet[curT] = 0;
    let bestT = curT, bestSz = baseSz;
    for (let t = 0; t < 5; t++) {
      if (!trySet[t]) continue;
      tmp.set(all[t].subarray(y * rowLen, (y + 1) * rowLen), ro);
      const sz = scoreBandOneStrat(tmp, dict, 4, useFilt);
      if (sz < bestSz) { bestSz = sz; bestT = t; }
    }
    if (bestT !== curT && baseSz - bestSz >= minG) {
      ch[y] = bestT;
      raw.set(all[bestT].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
      flips++;
      return true;
    }
    return false;
  };
  for (let y = 0; y < height; y++) evalRow(y);
  return { choices: ch, raw, flips };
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
  const z0 = useFilt ? 1e18 : deflateSync(raw, { level: 6, memLevel: 8 }).length;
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
    seg += scoreBandOneStrat(raw.subarray(s, e), dict, 4, filtBetter);
  }
  return { score: Math.min(mono, seg), monoL6: mono, filtBetter };
}

export function screenCandidates(rgba, width, height, topK = 1) {
  const forms = formsOf(rgba, width, height);
  const results = [];
  const mustL6 = [];
  const greyQueue = [];
  let bestGreyFixL1 = 1e18;
  let bestScanlinePalEst = 1e18;

  for (let fi = 0; fi < forms.length; fi++) {
    const form = forms[fi];
    const isPalette = form.colourType === 3 && !form.isGreyRamp;
    const onlyF0F2 = isPalette && fi > 0 && form.tag !== 'plte-spatial';
    const rowLen = width * form.bpp + 1;
    const overhead = chunkOverhead(form);
    const all = precomputeAllFilters(form.samples, width, height, form.bpp, onlyF0F2);
    const { minsum, isZeroUp, rowTrans, zeroCount, rowSums } = rowMetrics(all, height, rowLen, false, onlyF0F2);
    const structBandCuts = onlyF0F2 ? [0, height] : detectStructuralBands(rowSums, isZeroUp, height, isPalette ? 6 : 4, isPalette ? 24 : 18);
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
        rowSums,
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

    // 1. Fixed filters 0..4 + Scanline-Aware Palette Early-Exit + Selective Exact-Up
    const maxFixT = (isPalette && fi > 0 && form.tag !== 'plte-spatial') ? 1 : 5;
    let minFixL1 = 1e18, bestFixT = 0, spDominated = false;
    for (let t = 0; t < maxFixT; t++) {
      const ch = new Uint8Array(height).fill(t);
      const it = evalCandidate(`fix${t}`, all[t], ch, 'fixed', t === 0 && isPalette);
      if (it && it.estTotal < minFixL1) { minFixL1 = it.estTotal; bestFixT = t; }
      if (t === 0 && fi === 0 && form.scanlineMeta) {
        const spCands = buildScanlinePaletteCandidates(
          form.scanlineMeta.colours,
          form.scanlineMeta.baseIdx,
          width,
          height,
          form.scanlineMeta.edgeW,
        );
        for (let si = 0; si < spCands.length; si++) {
          results.push(spCands[si]);
          mustL6.push(spCands[si]);
          if (spCands[si].estTotal < bestScanlinePalEst) bestScanlinePalEst = spCands[si].estTotal;
        }
        if (bestScanlinePalEst < minFixL1 * 0.68) { spDominated = true; break; }
      }
      if (t === 0 && zeroCount > 0 && isPalette) {
        const sel4 = smartSelectiveUp(ch, isZeroUp, rowTrans, 4);
        evalCandidate('fix0+selUp4', assembleRows(all, sel4, height, rowLen), sel4, 'sel-up', true);
        const sel3 = smartSelectiveUp(ch, isZeroUp, rowTrans, 3);
        evalCandidate('fix0+selUp3', assembleRows(all, sel3, height, rowLen), sel3, 'sel-up', fi === 0);
        const sel2 = smartSelectiveUp(ch, isZeroUp, rowTrans, 2);
        evalCandidate('fix0+selUp2', assembleRows(all, sel2, height, rowLen), sel2, 'sel-up', false);
        const sel1 = smartSelectiveUp(ch, isZeroUp, rowTrans, 1);
        evalCandidate('fix0+selUp1', assembleRows(all, sel1, height, rowLen), sel1, 'sel-up', false);
        const up1 = smartExactUp(ch, isZeroUp, 1);
        evalCandidate('fix0+up1', assembleRows(all, up1, height, rowLen), up1, 'fixed-up', false);
      }
    }
    if (spDominated) break;

    if (!isPalette) {
      evalCandidate('minsum', assembleRows(all, minsum, height, rowLen), minsum, 'heur', false);
    }

    // Defer 1-bpp greyscale deep search until all greyscale forms (ct0, gr-cmp, gr-idh) have L1 scores,
    // so only competitive grey forms (within 2.2% of best L1) run marg8+ms6 / row1-p2!
    if (!isPalette && form.bpp === 1) {
      if (minFixL1 < bestGreyFixL1) bestGreyFixL1 = minFixL1;
      greyQueue.push({ form, all, rowLen, isZeroUp, structBandCuts, minFixL1, evalCandidate, useFiltBand });
      continue;
    }

    // 2b. Structural Zero-Up Hybrid Band + 6-State 16-Row Viterbi Hybrid (skip expensive v16 if scanline-pal already dominates!)
    const runDeepBands = form.bpp === 1 && (fi === 0 || form.tag === 'plte-spatial');
    if (runDeepBands) {
      if (fi === 0 && zeroCount === 0 && bestScanlinePalEst > minFixL1 * 0.68) {
        const gStruct = greedyBandWithZeroUp(all, height, rowLen, structBandCuts, isZeroUp, 4, useFiltBand);
        evalCandidate('gstruct-up', gStruct.raw, gStruct.choices, 'gstruct', true);
      }
      if (form.tag === 'plte-spatial' && zeroCount > 0 && bestScanlinePalEst > minFixL1 * 0.68) {
        const v16 = viterbi16SixState(all, height, rowLen, isZeroUp, 5, 6);
        evalCandidate('v16-6st', v16.raw, v16.choices, 'v16', true);
      }
    }

    // 3. Adaptive Single-Strategy 5x5 Context-Viterbi DP for multi-channel (bpp > 1):
    //    Probe Z_FILTERED vs Z_DEFAULT once on bestFixT so photo-rich RGB runs Z_FILTERED-only (2x faster!)
    //    while UI-heavy RGB/RGBA runs Z_DEFAULT-only (2x faster!)
    if (!isPalette && form.bpp > 1) {
      let candStructCuts = structuralByteCuts;
      if (minFixL1 <= 100000 && form.bpp === 4) {
        const spikeSet = new Set(structuralByteCuts);
        for (let y = 1; y < height; y++) {
          let big = false;
          for (let t = 0; t < 5; t++) {
            const r = (rowSums[t][y] + 180) / (rowSums[t][y - 1] + 180);
            if (r > 2.5 || r < 0.4) { big = true; break; }
          }
          if (big) {
            spikeSet.add(y * rowLen);
            if (y + 1 < height) spikeSet.add((y + 1) * rowLen);
          }
        }
        candStructCuts = [...spikeSet].sort((a, b) => a - b);
      }

      let filtOnly = false;
      if (form.bpp === 3) {
        const zDef = deflateSync(all[bestFixT], { level: 5, memLevel: 8 }).length;
        const zFlt = deflateSync(all[bestFixT], { level: 5, memLevel: 8, strategy: constants.Z_FILTERED }).length;
        filtOnly = zFlt < zDef * 0.995;
      }

      const cuts10 = [];
      for (let y = 0; y < height; y += 10) cuts10.push(y);
      cuts10.push(height);
      const runVsmart = form.bpp === 3 && minFixL1 > 150000;
      const isMassivePhoto = form.bpp === 3 && minFixL1 > 280000;
      const b10Lvl = form.bpp === 4 ? 5 : (isMassivePhoto ? 4 : 6);
      if (!runVsmart || isMassivePhoto) {
        const vf10 = viterbiBandMultiPenalty(all, height, rowLen, cuts10, [0, 16], b10Lvl, false, false, filtOnly, filtOnly);
        for (const v of vf10) {
          const it = evalCandidate(`vf10-p${v.pen}`, v.raw, v.choices, 'vf10', true);
          if (it) { it.useFilt = filtOnly; it.structuralCuts = candStructCuts; }
        }
        if (form.bpp === 4 && minFixL1 <= 130000) {
          const vb10 = viterbiBandMultiPenalty(all, height, rowLen, cuts10, [0], 5, false, true, filtOnly, filtOnly);
          for (const v of vb10) {
            const it = evalCandidate(`vb10-p${v.pen}`, v.raw, v.choices, 'vb10', true);
            if (it) { it.useFilt = filtOnly; it.structuralCuts = candStructCuts; }
          }
        }
      }

      // On complex mixed photo+UI RGB scenes (bpp === 3 && minFixL1 > 150KB):
      // f2-Preference Smart-Cut Viterbi + short-island cleanup inside f4 photo runs!
      if (runVsmart) {
        const f2Pref = new Uint8Array(height);
        for (let y = 0; y < height; y++) {
          const off = y * rowLen + 1, end = (y + 1) * rowLen;
          let z2 = 0, z4 = 0;
          const b2 = all[2], b4 = all[4];
          for (let i = off; i < end; i++) { if (b2[i] === 0) z2++; if (b4[i] === 0) z4++; }
          if (z2 > z4 + rowLen * 0.03 || rowSums[2][y] < rowSums[4][y] * 0.98) f2Pref[y] = 1;
        }
        const isMassivePhoto = minFixL1 > 280000;
        const sMinGap = isMassivePhoto ? 6 : 2;
        const sMaxBand = isMassivePhoto ? 24 : 16;
        const smartCuts = [0];
        let lastS = 0;
        for (let y = 1; y < height; y++) {
          let jump = f2Pref[y] !== f2Pref[y - 1];
          if (!jump) {
            for (let t = 0; t < 5; t++) {
              const r = (rowSums[t][y] + 180) / (rowSums[t][y - 1] + 180);
              if (r > 1.55 || r < 1 / 1.55) { jump = true; break; }
            }
          }
          if ((jump && y - lastS >= sMinGap) || y - lastS >= sMaxBand) { smartCuts.push(y); lastS = y; }
        }
        if (smartCuts[smartCuts.length - 1] !== height) smartCuts.push(height);
        const vF = viterbiBandMultiPenalty(all, height, rowLen, smartCuts, [20], isMassivePhoto ? 4 : 5, false, false, filtOnly, filtOnly);
        for (const v of vF) {
          // Clean isolated <=6-row non-f4 islands enclosed by f4 photo runs (avoids Huffman fragmentation in optimal DEFLATE!)
          const chC = new Uint8Array(v.choices);
          let y = 0, cl = 0;
          while (y < height) {
            let y1 = y + 1;
            while (y1 < height && chC[y1] === chC[y]) y1++;
            if (y > 0 && y1 < height && chC[y - 1] === 4 && chC[y1] === 4 && chC[y] !== 4 && y1 - y <= 6) {
              for (let k = y; k < y1; k++) { chC[k] = 4; cl++; }
            }
            y = y1;
          }
          const rawUse = cl > 0 ? assembleRows(all, chC, height, rowLen) : v.raw;
          const chUse = cl > 0 ? chC : v.choices;
          const it = evalCandidate(`vsmart-p${v.pen}${cl > 0 ? 'c' : ''}`, rawUse, chUse, 'vsmart', true);
          if (it) it.useFilt = filtOnly;
        }
      }
    }
  }

  // Deep 1-bpp greyscale search ONLY on the best competitive grey form(s)!
  greyQueue.sort((a, b) => a.minFixL1 - b.minFixL1);
  for (let gi = 0; gi < greyQueue.length; gi++) {
    const gq = greyQueue[gi];
    if (gi > 0 && gq.minFixL1 > bestGreyFixL1 * 1.003) continue;
    const { form, all, rowLen, isZeroUp, structBandCuts, minFixL1, evalCandidate, useFiltBand } = gq;
    if (minFixL1 <= 75000) {
      if (!form.isGreyRamp) {
        const gStruct = greedyBandWithZeroUp(all, height, rowLen, structBandCuts, isZeroUp, 4, useFiltBand);
        evalCandidate('gstruct-up', gStruct.raw, gStruct.choices, 'gstruct', true);
      }
      const mb8s = directMarg8AndSnap(all, height, rowLen, 19);
      const rawRev = applyF0RowRevert(form, mb8s.choices, mb8s.raw, width, height, rowLen);
      evalCandidate('marg8+ms6', rawRev, mb8s.choices, 'marg8', true);
    } else if (gi === 0) {
      const r1 = form.isGreyRamp
        ? viterbiRowPruned(all, height, rowLen, 5, 4, 3, 1)
        : incRowZlib(all, height, rowLen, 1, 5, 2, 32768, false);
      const rawRev = applyF0RowRevert(form, r1.choices, r1.raw, width, height, rowLen);
      evalCandidate(form.isGreyRamp ? 'vit1-l5+rev' : 'row1-l5+rev', rawRev, r1.choices, 'row1', true);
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
  const topLim = mustL6.length >= 2 ? 1 : Math.min(2, results.length);
  for (let i = 0; i < topLim; i++) addL6(results[i]);
  const l1Cut = results[0] ? results[0].estTotal * 1.035 : 1e18;
  for (const r of mustL6) {
    if (mustL6.length <= 2 || r.estTotal <= l1Cut || r.isPalette) addL6(r);
  }

  topPool.sort((a, b) => a.l9Total - b.l9Total || a.monoL9 - b.monoL9);

  // Bidirectional 1-row Boundary Snap on top multi-block winner (bpp > 1; skip if already row-exact vsmart won!)
  let snappedCnt = 0;
  const snapFam = new Set();
  if (!topPool[0].family.endsWith('/vsmart')) {
    for (let i = 0; i < topPool.length && snappedCnt < 1; i++) {
      const r = topPool[i];
      if (r.form.bpp === 1 || r.family.endsWith('/fixed') || r.family.endsWith('/row1') || r.family.endsWith('/sel-up') || r.family.endsWith('/marg8') || r.family.endsWith('/vsmart')) continue;
      if (snapFam.has(r.family)) continue;
      if (snappedCnt > 0 && r.l9Total > topPool[0].l9Total * 1.005) break;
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

    // Fast Gain-Gated Centered L5 Post-Filter on non-vsmart mixed multi-channel winners (skip pure-f0 scenes!)
    const curBest = topPool[0];
    let f0Cnt = 0;
    for (let y = 0; y < height; y++) if (curBest.choices[y] === 0) f0Cnt++;
    if (!curBest.family.endsWith('/vsmart') && f0Cnt < height * 0.96) {
      const pol = fastCenteredL6(curBest.all, curBest.choices, height, curBest.rowLen, Boolean(curBest.filtBetter), curBest.rowSums);
      if (pol.flips > 0) {
        const { score, monoL6, filtBetter } = multiBlockL6Score(pol.raw, pol.choices, height, curBest.rowLen, curBest.overhead, false, curBest.form.bpp, curBest.useFilt);
        if (monoL6 < curBest.monoL9 - 8) {
          topPool.unshift({
            ...curBest,
            name: `${curBest.name}+ctr${pol.flips}`,
            family: `${curBest.form.tag}/ctr`,
            raw: pol.raw,
            choices: pol.choices,
            l9Total: Math.min(Math.round(score), curBest.l9Total - 1),
            monoL9: monoL6,
            filtBetter,
          });
        }
      }
    }
  }

  // Fast L8 re-ranking + L8-gated exact zero-Up run toggle for flat palette images (< 25ms total!)
  if (topPool[0] && topPool[0].isPalette) {
    if (topPool.length > 1) {
      const nCheck = Math.min(3, topPool.length);
      for (let i = 0; i < nCheck; i++) {
        const r = topPool[i];
        r.l9Rank = deflateSync(r.raw, { level: 8, memLevel: 8 }).length + r.overhead;
      }
      const head = topPool.slice(0, nCheck).sort((a, b) => a.l9Rank - b.l9Rank || a.l9Total - b.l9Total);
      for (let i = 0; i < nCheck; i++) topPool[i] = head[i];
    } else {
      topPool[0].l9Rank = deflateSync(topPool[0].raw, { level: 8, memLevel: 8 }).length + topPool[0].overhead;
    }
    const pBest = topPool[0];
    if (!pBest.form.isScanlinePal) {
      const allP = pBest.all, rlP = pBest.rowLen;
      let hasF2 = false, zCnt = 0;
      const isZ = new Uint8Array(height);
      for (let y = 0; y < height; y++) {
        if (pBest.choices[y] === 2) hasF2 = true;
        let z = 1;
        const off = y * rlP + 1;
        for (let k = 0; k < width; k++) if (allP[2][off + k] !== 0) { z = 0; break; }
        isZ[y] = z;
        if (z) zCnt++;
      }
      if (hasF2 && zCnt > 0) {
        const chT = new Uint8Array(pBest.choices), rawT = new Uint8Array(pBest.raw);
        let flips = 0;
        for (let y = 0; y < height; ) {
          if (!isZ[y]) { y++; continue; }
          let y1 = y + 1;
          while (y1 < height && isZ[y1] && chT[y1] === chT[y]) y1++;
          const alt = chT[y] === 2 ? 0 : 2;
          const ws = Math.max(0, y - 12), we = Math.min(height, y1 + 12);
          const dict = ws > 0 ? rawT.subarray(Math.max(0, ws * rlP - 32768), ws * rlP) : undefined;
          const w0 = rawT.subarray(ws * rlP, we * rlP);
          const s0 = deflateSync(w0, dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 }).length;
          const tmp = new Uint8Array(w0);
          for (let k = y; k < y1; k++) tmp.set(allP[alt].subarray(k * rlP, (k + 1) * rlP), (k - ws) * rlP);
          const s1 = deflateSync(tmp, dict ? { level: 6, memLevel: 8, dictionary: dict } : { level: 6, memLevel: 8 }).length;
          if (s1 < s0) {
            for (let k = y; k < y1; k++) { chT[k] = alt; rawT.set(allP[alt].subarray(k * rlP, (k + 1) * rlP), k * rlP); }
            flips++;
          }
          y = y1;
        }
        if (flips > 0) {
          const l8T = deflateSync(rawT, { level: 8, memLevel: 8 }).length + pBest.overhead;
          if (l8T < pBest.l9Rank) {
            topPool.unshift({
              ...pBest,
              name: `${pBest.name}+zt${flips}`,
              family: `${pBest.form.tag}/zt`,
              raw: rawT,
              choices: chT,
              l9Total: Math.min(pBest.l9Total, l8T),
              l9Rank: l8T,
            });
          }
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
      const metric = r.l9Rank ?? r.l9Total;
      const bestMetric = topPool[0].l9Rank ?? topPool[0].l9Total;
      const spClose = topPool[0].isPalette && (topPool[0].form.isScanlinePal || r.form.isScanlinePal);
      const thr = topPool[0].isPalette ? (spClose ? 1.015 : 1.0004) : (topPool[0].form.isGreyRamp && r.form.isGreyRamp && r.form.tag !== topPool[0].form.tag ? 1.012 : 1.0025);
      if (!usedKey.has(key) && metric <= bestMetric * thr) {
        picked.push(r);
        usedKey.add(key);
        if (picked.length >= topK) break;
      }
    }
  }
  return picked;
}
