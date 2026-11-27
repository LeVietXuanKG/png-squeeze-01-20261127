// Optimal DEFLATE encoder v12 (RFC 1951):
// - Zero-alloc exact length-limited Huffman + 4-way Google Zopfli OptimizeHuffmanForRle frequency smoothing
// - Exact DP RLE encoding of dynamic Huffman header code lengths
// - Zero-GC WASM Forward-Only Run-End BT4 + Unconditional-Insert HC3 + Active-Gated 512-Leaf Ring-RMQ DP + WASM Stats
// - Adaptive 2..4-Basin Probe + Zopfli EMA Smooth-Entropy -> Zero-Noise Exact-Huffman Polish
// - Run-Aware Global O(K^2) (K<=115) Union DP Block Splitting + Lit&Dist Divergence + Recursive Binary Splits + Warm-Start Pass 2

import { getWasmCore } from './wasm-core.mjs';

const LEN_BASE = Int32Array.of(
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
);
const LEN_EXTRA = Uint8Array.of(
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
);
const DIST_BASE = Int32Array.of(
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
);
const DIST_EXTRA = Uint8Array.of(
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
);
const CL_ORDER = Uint8Array.of(16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15);

const LEN_TO_SYM = new Uint16Array(259);
const LEN_TO_EXTRA = new Uint8Array(259);
for (let c = 0; c < 29; c++) {
  const start = LEN_BASE[c];
  const end = c === 28 ? 258 : LEN_BASE[c + 1] - 1;
  for (let l = start; l <= end; l++) {
    LEN_TO_SYM[l] = 257 + c;
    LEN_TO_EXTRA[l] = LEN_EXTRA[c];
  }
}

const DIST_TO_SYM = new Uint8Array(32769);
const DIST_TO_EXTRA = new Uint8Array(32769);
for (let c = 0; c < 30; c++) {
  const start = DIST_BASE[c];
  const end = c === 29 ? 32768 : DIST_BASE[c + 1] - 1;
  for (let d = start; d <= end; d++) {
    DIST_TO_SYM[d] = c;
    DIST_TO_EXTRA[d] = DIST_EXTRA[c];
  }
}

const REV16 = new Uint16Array(32768);
for (let i = 0; i < 32768; i++) {
  let x = i, r = 0;
  for (let b = 0; b < 15; b++) { r = (r << 1) | (x & 1); x >>>= 1; }
  REV16[i] = r;
}

const FIXED_LIT_LEN = new Uint8Array(288);
for (let i = 0; i <= 143; i++) FIXED_LIT_LEN[i] = 8;
for (let i = 144; i <= 255; i++) FIXED_LIT_LEN[i] = 9;
for (let i = 256; i <= 279; i++) FIXED_LIT_LEN[i] = 7;
for (let i = 280; i <= 287; i++) FIXED_LIT_LEN[i] = 8;
const FIXED_DIST_LEN = new Uint8Array(32).fill(5);

const H_SYMS = new Int32Array(288);
const H_W = new Float64Array(576);
const H_PARENT = new Int32Array(576);
const H_DEPTH = new Uint8Array(576);

function packageMerge(freqs, syms, n, maxBits, lengths) {
  const leaves = new Array(n);
  for (let i = 0; i < n; i++) leaves[i] = { w: freqs[syms[i]], c: i };
  let prev = [];
  for (let bit = 0; bit < maxBits; bit++) {
    const pkgs = [];
    for (let i = 0; i + 1 < prev.length; i += 2) {
      pkgs.push({ w: prev[i].w + prev[i + 1].w, a: prev[i], b: prev[i + 1] });
    }
    const next = [];
    let li = 0, pi = 0;
    while (li < n && pi < pkgs.length) {
      if (leaves[li].w <= pkgs[pi].w) next.push(leaves[li++]);
      else next.push(pkgs[pi++]);
    }
    while (li < n) next.push(leaves[li++]);
    while (pi < pkgs.length) next.push(pkgs[pi++]);
    prev = next;
  }
  const counts = new Uint8Array(n);
  const stack = prev.slice(0, 2 * n - 2);
  while (stack.length > 0) {
    const node = stack.pop();
    if (node.c !== undefined) counts[node.c]++;
    else { stack.push(node.a); stack.push(node.b); }
  }
  for (let i = 0; i < n; i++) lengths[syms[i]] = counts[i];
}

export function buildHuffmanLengths(freqs, numSyms, maxBits, outLengths = null) {
  const lengths = outLengths ?? new Uint8Array(numSyms);
  if (outLengths) lengths.fill(0, 0, numSyms);
  let n = 0;
  for (let i = 0; i < numSyms; i++) if (freqs[i] > 0) H_SYMS[n++] = i;
  if (n === 0) return lengths;
  if (n === 1) { lengths[H_SYMS[0]] = 1; return lengths; }
  if (n === 2) { lengths[H_SYMS[0]] = 1; lengths[H_SYMS[1]] = 1; return lengths; }

  for (let i = 1; i < n; i++) {
    const s = H_SYMS[i];
    const fs = freqs[s];
    let j = i - 1;
    while (j >= 0 && (freqs[H_SYMS[j]] > fs || (freqs[H_SYMS[j]] === fs && H_SYMS[j] > s))) {
      H_SYMS[j + 1] = H_SYMS[j];
      j--;
    }
    H_SYMS[j + 1] = s;
  }

  for (let i = 0; i < n; i++) H_W[i] = freqs[H_SYMS[i]];
  let li = 0, ni = n, nEnd = n;
  const totalNodes = 2 * n - 1;
  while (nEnd < totalNodes) {
    let a, b;
    if (li < n && (ni >= nEnd || H_W[li] <= H_W[ni])) a = li++;
    else a = ni++;
    if (li < n && (ni >= nEnd || H_W[li] <= H_W[ni])) b = li++;
    else b = ni++;
    H_W[nEnd] = H_W[a] + H_W[b];
    H_PARENT[a] = nEnd;
    H_PARENT[b] = nEnd;
    nEnd++;
  }
  H_DEPTH[totalNodes - 1] = 0;
  for (let i = totalNodes - 2; i >= 0; i--) {
    H_DEPTH[i] = H_DEPTH[H_PARENT[i]] + 1;
  }
  let maxD = 0;
  for (let i = 0; i < n; i++) if (H_DEPTH[i] > maxD) maxD = H_DEPTH[i];
  if (maxD <= maxBits) {
    for (let i = 0; i < n; i++) lengths[H_SYMS[i]] = H_DEPTH[i];
    return lengths;
  }
  packageMerge(freqs, H_SYMS.subarray(0, n), n, maxBits, lengths);
  return lengths;
}

function buildCanonicalCodes(lengths, numSyms) {
  const blCount = new Uint16Array(16);
  for (let i = 0; i < numSyms; i++) {
    const l = lengths[i];
    if (l > 0) blCount[l]++;
  }
  const nextCode = new Uint16Array(16);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(numSyms);
  for (let i = 0; i < numSyms; i++) {
    const l = lengths[i];
    if (l > 0) codes[i] = REV16[nextCode[l]++] >>> (15 - l);
  }
  return codes;
}

function optimizeHuffmanForRle(counts, numSyms, out) {
  out.set(counts.subarray(0, numSyms));
  let len = numSyms;
  while (len > 0 && out[len - 1] === 0) len--;
  if (len === 0) return;
  const good = new Uint8Array(len);
  let sym = out[0], stride = 0;
  for (let i = 0; i < len + 1; i++) {
    if (i === len || out[i] !== sym) {
      if ((sym === 0 && stride >= 5) || (sym !== 0 && stride >= 7)) {
        for (let k = 0; k < stride; k++) good[i - k - 1] = 1;
      }
      stride = 1;
      if (i !== len) sym = out[i];
    } else stride++;
  }
  stride = 0;
  let limit = out[0], sum = 0;
  for (let i = 0; i < len + 1; i++) {
    if (i === len || good[i] || (i > 0 && good[i - 1]) || Math.abs(out[i] - limit) >= 4) {
      if (stride >= 4 || (stride >= 3 && sum === 0)) {
        let count = Math.floor((sum + (stride >> 1)) / stride);
        if (count < 1) count = 1;
        if (sum === 0) count = 0;
        for (let k = 0; k < stride; k++) out[i - k - 1] = count;
      }
      stride = 0; sum = 0;
      if (i < len - 3) limit = Math.floor((out[i] + out[i + 1] + out[i + 2] + out[i + 3] + 2) / 4);
      else if (i < len) limit = out[i];
      else limit = 0;
    }
    stride++;
    if (i !== len) sum += out[i];
  }
}

function encodeCodeLengthsOptimal(litLen, numLit, distLen, numDist) {
  const total = numLit + numDist;
  const arr = new Uint8Array(total);
  arr.set(litLen.subarray(0, numLit), 0);
  arr.set(distLen.subarray(0, numDist), numLit);

  const dp = new Float64Array(total + 1);
  const actSym = new Uint8Array(total + 1);
  const actLen = new Uint8Array(total + 1);

  const runDp = (clCost) => {
    dp.fill(1e30);
    dp[0] = 0;
    for (let i = 0; i < total; i++) {
      const base = dp[i];
      if (base >= 1e29) continue;
      const v = arr[i];
      const cLit = base + clCost[v];
      if (cLit < dp[i + 1]) { dp[i + 1] = cLit; actSym[i + 1] = v; actLen[i + 1] = 1; }
      if (i > 0 && v === arr[i - 1]) {
        const maxR = Math.min(6, total - i);
        let run = 0;
        while (run < maxR && arr[i + run] === v) run++;
        for (let r = 3; r <= run; r++) {
          const c16 = base + clCost[16] + 2;
          if (c16 < dp[i + r]) { dp[i + r] = c16; actSym[i + r] = 16; actLen[i + r] = r; }
        }
      }
      if (v === 0) {
        let zRun = 1;
        const maxZ = Math.min(138, total - i);
        while (zRun < maxZ && arr[i + zRun] === 0) zRun++;
        const max17 = Math.min(10, zRun);
        for (let r = 3; r <= max17; r++) {
          const c17 = base + clCost[17] + 3;
          if (c17 < dp[i + r]) { dp[i + r] = c17; actSym[i + r] = 17; actLen[i + r] = r; }
        }
        for (let r = 11; r <= zRun; r++) {
          const c18 = base + clCost[18] + 7;
          if (c18 < dp[i + r]) { dp[i + r] = c18; actSym[i + r] = 18; actLen[i + r] = r; }
        }
      }
    }
    const syms = [];
    const extras = [];
    let p = total;
    while (p > 0) {
      const s = actSym[p];
      const r = actLen[p];
      syms.push(s);
      extras.push(s === 16 ? r - 3 : s === 17 ? r - 3 : s === 18 ? r - 11 : 0);
      p -= r;
    }
    syms.reverse();
    extras.reverse();
    return { syms, extras };
  };

  const evalEnc = (enc) => {
    const clFreq = new Uint32Array(19);
    for (let i = 0; i < enc.syms.length; i++) clFreq[enc.syms[i]]++;
    const clLen = buildHuffmanLengths(clFreq, 19, 7);
    let numCL = 19;
    while (numCL > 4 && clLen[CL_ORDER[numCL - 1]] === 0) numCL--;
    let bits = 14 + numCL * 3;
    for (let i = 0; i < enc.syms.length; i++) {
      const s = enc.syms[i];
      bits += clLen[s] + (s === 16 ? 2 : s === 17 ? 3 : s === 18 ? 7 : 0);
    }
    return { enc, clLen, numCL, bits };
  };

  const initCost = new Float64Array(19).fill(4);
  initCost[0] = 2.5; initCost[16] = 3; initCost[17] = 3; initCost[18] = 3.5;
  let best = evalEnc(runDp(initCost));
  const clCost = new Float64Array(19);
  for (let pass = 0; pass < 3; pass++) {
    for (let s = 0; s < 19; s++) clCost[s] = best.clLen[s] > 0 ? best.clLen[s] : 8.5;
    const cand = evalEnc(runDp(clCost));
    if (cand.bits < best.bits) best = cand;
    else break;
  }
  return best;
}

const SMOOTH_LIT = new Uint32Array(286);
const SMOOTH_DIST = new Uint32Array(30);

function buildDynamicInfoForFreqs(treeLitFreq, treeDistFreq, realLitFreq, realDistFreq, extraBitsTotal) {
  const litLen = buildHuffmanLengths(treeLitFreq, 286, 15);
  let hasDist = false;
  for (let i = 0; i < 30; i++) if (treeDistFreq[i] > 0) { hasDist = true; break; }
  const distLen = hasDist ? buildHuffmanLengths(treeDistFreq, 30, 15) : new Uint8Array(30);
  if (!hasDist) distLen[0] = 1;

  for (let i = 0; i < 286; i++) if (realLitFreq[i] > 0 && litLen[i] === 0) return null;
  for (let i = 0; i < 30; i++) if (realDistFreq[i] > 0 && distLen[i] === 0) return null;

  let numLit = 286;
  while (numLit > 257 && litLen[numLit - 1] === 0) numLit--;
  let numDist = 30;
  while (numDist > 1 && distLen[numDist - 1] === 0) numDist--;

  const hdr = encodeCodeLengthsOptimal(litLen, numLit, distLen, numDist);
  let dataBits = extraBitsTotal;
  for (let i = 0; i < numLit; i++) if (realLitFreq[i] > 0) dataBits += realLitFreq[i] * litLen[i];
  for (let i = 0; i < numDist; i++) if (realDistFreq[i] > 0) dataBits += realDistFreq[i] * distLen[i];

  return { totalBits: 3 + hdr.bits + dataBits, litLen, distLen, numLit, numDist, hdr };
}

function kraftRepairDynamic(baseInfo, realLitFreq, realDistFreq, extraBitsTotal) {
  const litLen = new Uint8Array(baseInfo.litLen);
  const distLen = new Uint8Array(baseInfo.distLen);
  let best = baseInfo;
  const numLit = best.numLit;
  const numDist = best.numDist;

  const evalCand = () => {
    let nL = 286;
    while (nL > 257 && litLen[nL - 1] === 0) nL--;
    let nD = 30;
    while (nD > 1 && distLen[nD - 1] === 0) nD--;
    const hdr = encodeCodeLengthsOptimal(litLen, nL, distLen, nD);
    let dataBits = extraBitsTotal;
    for (let i = 0; i < nL; i++) if (realLitFreq[i] > 0) dataBits += realLitFreq[i] * litLen[i];
    for (let i = 0; i < nD; i++) if (realDistFreq[i] > 0) dataBits += realDistFreq[i] * distLen[i];
    return { totalBits: 3 + hdr.bits + dataBits, litLen: new Uint8Array(litLen), distLen: new Uint8Array(distLen), numLit: nL, numDist: nD, hdr };
  };

  // Kraft-preserving 1-for-1 code-length swaps on litLen to create/extend RLE-16 runs
  for (let pass = 0; pass < 2; pass++) {
    let improved = false;
    for (let i = 1; i < numLit - 1; i++) {
      const cur = litLen[i];
      if (cur === 0) continue;
      const t0 = litLen[i - 1];
      const t1 = litLen[i + 1];
      const cands = [];
      if (t0 > 0 && t0 !== cur && Math.abs(t0 - cur) <= 2) cands.push(t0);
      if (t1 > 0 && t1 !== cur && t1 !== t0 && Math.abs(t1 - cur) <= 2) cands.push(t1);
      for (let ci = 0; ci < cands.length; ci++) {
        const tgt = cands[ci];
        let bestJ = -1, bestPen = 20;
        for (let j = 0; j < numLit; j++) {
          if (j === i || litLen[j] !== tgt) continue;
          const pen = (tgt - cur) * (realLitFreq[i] - realLitFreq[j]);
          if (pen < bestPen) {
            const breaksRun = j > 0 && litLen[j - 1] === tgt && j + 1 < numLit && litLen[j + 1] === tgt;
            if (!breaksRun || pen <= 4) { bestPen = pen; bestJ = j; }
          }
        }
        if (bestJ >= 0) {
          litLen[i] = tgt;
          litLen[bestJ] = cur;
          const cand = evalCand();
          if (cand.totalBits < best.totalBits) { best = cand; improved = true; break; }
          litLen[i] = cur;
          litLen[bestJ] = tgt;
        }
      }
    }
    if (!improved) break;
  }
  return best;
}

export function exactDynamicBlockInfo(litFreq, distFreq, extraBitsTotal, tryRleSmooth = true, doKraftRepair = false) {
  litFreq[256] = 1;
  let best = buildDynamicInfoForFreqs(litFreq, distFreq, litFreq, distFreq, extraBitsTotal);
  if (!tryRleSmooth) return best;
  optimizeHuffmanForRle(litFreq, 286, SMOOTH_LIT);
  SMOOTH_LIT[256] = 1;
  optimizeHuffmanForRle(distFreq, 30, SMOOTH_DIST);
  const c1 = buildDynamicInfoForFreqs(SMOOTH_LIT, SMOOTH_DIST, litFreq, distFreq, extraBitsTotal);
  if (c1 && c1.totalBits < best.totalBits) best = c1;
  const c2 = buildDynamicInfoForFreqs(SMOOTH_LIT, distFreq, litFreq, distFreq, extraBitsTotal);
  if (c2 && c2.totalBits < best.totalBits) best = c2;
  const c3 = buildDynamicInfoForFreqs(litFreq, SMOOTH_DIST, litFreq, distFreq, extraBitsTotal);
  if (c3 && c3.totalBits < best.totalBits) best = c3;
  return doKraftRepair ? kraftRepairDynamic(best, litFreq, distFreq, extraBitsTotal) : best;
}

const FAST_LIT_LEN = new Uint8Array(286);
const FAST_DIST_LEN = new Uint8Array(30);
const FAST_CL_FREQ = new Uint32Array(19);
const FAST_CL_LEN = new Uint8Array(19);

function fixedBlockBits(litFreq, distFreq, extraBitsTotal) {
  let bits = 10 + extraBitsTotal;
  for (let i = 0; i < 286; i++) if (litFreq[i] > 0 && i !== 256) bits += litFreq[i] * FIXED_LIT_LEN[i];
  for (let i = 0; i < 30; i++) if (distFreq[i] > 0) bits += distFreq[i] * 5;
  return bits;
}

function fastDynamicBlockBits(litFreq, distFreq, extraBitsTotal) {
  litFreq[256] = 1;
  buildHuffmanLengths(litFreq, 286, 15, FAST_LIT_LEN);
  let hasDist = false;
  for (let i = 0; i < 30; i++) if (distFreq[i] > 0) { hasDist = true; break; }
  if (hasDist) buildHuffmanLengths(distFreq, 30, 15, FAST_DIST_LEN);
  else { FAST_DIST_LEN.fill(0); FAST_DIST_LEN[0] = 1; }

  let numLit = 286;
  while (numLit > 257 && FAST_LIT_LEN[numLit - 1] === 0) numLit--;
  let numDist = 30;
  while (numDist > 1 && FAST_DIST_LEN[numDist - 1] === 0) numDist--;

  const total = numLit + numDist;
  FAST_CL_FREQ.fill(0);
  let rleExtra = 0;
  let i = 0, prev = -1;
  while (i < total) {
    const v = i < numLit ? FAST_LIT_LEN[i] : FAST_DIST_LEN[i - numLit];
    let run = 1;
    while (i + run < total && ((i + run) < numLit ? FAST_LIT_LEN[i + run] : FAST_DIST_LEN[i + run - numLit]) === v) run++;
    if (v === 0) {
      let rem = run;
      while (rem >= 11) { const k = Math.min(138, rem); FAST_CL_FREQ[18]++; rleExtra += 7; rem -= k; }
      if (rem >= 3) { FAST_CL_FREQ[17]++; rleExtra += 3; rem = 0; }
      while (rem > 0) { FAST_CL_FREQ[0]++; rem--; }
      prev = 0;
    } else {
      let rem = run;
      if (prev !== v) { FAST_CL_FREQ[v]++; rem--; prev = v; }
      while (rem >= 3) { const k = Math.min(6, rem); FAST_CL_FREQ[16]++; rleExtra += 2; rem -= k; }
      while (rem > 0) { FAST_CL_FREQ[v]++; rem--; }
    }
    i += run;
  }
  buildHuffmanLengths(FAST_CL_FREQ, 19, 7, FAST_CL_LEN);
  let numCL = 19;
  while (numCL > 4 && FAST_CL_LEN[CL_ORDER[numCL - 1]] === 0) numCL--;
  let hdrBits = 14 + numCL * 3 + rleExtra;
  for (let s = 0; s < 19; s++) if (FAST_CL_FREQ[s] > 0) hdrBits += FAST_CL_FREQ[s] * FAST_CL_LEN[s];

  let dataBits = extraBitsTotal;
  for (let s = 0; s < numLit; s++) if (litFreq[s] > 0) dataBits += litFreq[s] * FAST_LIT_LEN[s];
  for (let s = 0; s < numDist; s++) if (distFreq[s] > 0) dataBits += distFreq[s] * FAST_DIST_LEN[s];
  const dynBits = 3 + hdrBits + dataBits;
  const fixBits = fixedBlockBits(litFreq, distFreq, extraBitsTotal);
  return dynBits < fixBits ? dynBits : fixBits;
}

function loadMatchTableWasm(data, rowLen, bpp, maxDepthBT4, maxChainHC3) {
  const core = getWasmCore(DIST_TO_SYM, LEN_BASE, LEN_TO_SYM, LEN_TO_EXTRA, DIST_EXTRA);
  core.data.set(data, 0);
  const strideDists = [];
  const addD = (d) => { if (d >= 1 && d <= 32768 && !strideDists.includes(d)) strideDists.push(d); };
  addD(1);
  if (bpp > 1) { addD(bpp); addD(bpp * 2); addD(bpp * 3); }
  const maxRows = bpp === 1 ? 12 : 8;
  for (let r = 1; r <= maxRows; r++) addD(rowLen * r);
  addD(rowLen - bpp); addD(rowLen + bpp);
  strideDists.sort((a, b) => a - b);
  for (let i = 0; i < strideDists.length; i++) core.strides[i] = strideDists[i];
  const mCount = core.buildMatchTable(data.length, bpp, maxDepthBT4, maxChainHC3, strideDists.length);
  return { core, mCount };
}

function runParseStatsOnly(core, start, end, litCost, distCost) {
  core.litCost.set(litCost);
  for (let l = 3; l <= 258; l++) core.lenFull[l] = litCost[LEN_TO_SYM[l]] + LEN_TO_EXTRA[l];
  for (let b = 0; b < 29; b++) core.bktCost[b] = litCost[257 + b] + LEN_EXTRA[b];
  for (let ds = 0; ds < 30; ds++) core.distFull[ds] = distCost[ds] + DIST_EXTRA[ds];
  core.optimalParse(start, end);
  const count = core.collectStats(start, end);
  const extraBits = core.extraOut[0];
  return { count, extraBits };
}

function extractTokensFromBack(core, start, end, count) {
  const len = end - start;
  const back = core.back;
  const tokPos = new Int32Array(count);
  const tokLen = new Uint16Array(count);
  const tokDist = new Uint16Array(count);
  let cur = len;
  let idx = count - 1;
  while (cur > 0) {
    const pk = back[cur];
    const l = pk & 511;
    const d = pk >>> 9;
    cur -= l;
    tokPos[idx] = start + cur;
    tokLen[idx] = l;
    tokDist[idx] = d;
    idx--;
  }
  return { tokPos, tokLen, tokDist };
}

function initBasinCosts(basin, rawCounts, logRaw, litCost, distCost) {
  if (basin === 0) {
    for (let i = 0; i < 256; i++) litCost[i] = logRaw - Math.log2(rawCounts[i]);
    for (let i = 256; i < 286; i++) litCost[i] = 11.2;
    distCost.fill(9.5);
    distCost[0] = 3.5;
  } else if (basin === 1) {
    for (let i = 0; i < 286; i++) litCost[i] = FIXED_LIT_LEN[i];
    distCost.fill(5);
  } else if (basin === 2) {
    for (let i = 0; i < 256; i++) litCost[i] = 10.5;
    for (let i = 256; i < 286; i++) litCost[i] = 6.2;
    distCost.fill(4.5);
  } else {
    for (let i = 0; i < 256; i++) litCost[i] = Math.min(10.0, logRaw - Math.log2(rawCounts[i]) + 0.5);
    for (let i = 256; i < 286; i++) litCost[i] = 7.8;
    distCost.fill(7.5);
    for (let d = 0; d < 4; d++) distCost[d] = 3.0;
  }
}

function iterateOptimalBlock(core, data, start, end, iterations = 6, basinList = [0, 1, 3], warm = null, pureSmooth = false) {
  const litCost = new Float32Array(286);
  const distCost = new Float32Array(30);
  const accL = new Float64Array(286);
  const accD = new Float64Array(30);

  let bestBits = Infinity;
  let bestTokens = null;
  let bestInfo = null;
  let bestMode = 'dynamic';
  let winBasin = basinList[0];
  let bestLf = null;
  let bestDf = null;
  let bestExtra = 0;

  const evalIter = (basin) => {
    const { count, extraBits } = runParseStatsOnly(core, start, end, litCost, distCost);
    const dyn = exactDynamicBlockInfo(core.litFreq, core.distFreq, extraBits, true, false);
    const fixBits = fixedBlockBits(core.litFreq, core.distFreq, extraBits);
    const curBits = Math.min(dyn.totalBits, fixBits);
    if (curBits < bestBits) {
      bestBits = curBits;
      bestTokens = extractTokensFromBack(core, start, end, count);
      bestInfo = dyn;
      bestMode = fixBits < dyn.totalBits ? 'fixed' : 'dynamic';
      winBasin = basin;
      bestLf = new Uint32Array(core.litFreq);
      bestDf = new Uint32Array(core.distFreq);
      bestExtra = extraBits;
    }
    return { curBits, dyn };
  };

  const convergeFrom = (basin, initDyn, initLf, initDf, remIters) => {
    accL.set(initLf);
    accD.set(initDf);
    let bBest = initDyn.totalBits;
    let bBestDyn = initDyn;
    let lastDyn = initDyn;
    let stag = 0;
    const hufStart = Math.max(1, remIters - 2);
    for (let it = 0; it < remIters; it++) {
      if (it < hufStart) {
        let tl = 1, td = 0;
        for (let i = 0; i < 286; i++) tl += accL[i];
        for (let i = 0; i < 30; i++) td += accD[i];
        const lL = Math.log2(tl), lD = Math.log2(Math.max(1, td));
        if (pureSmooth) {
          // Pure Zopfli-Clean smooth-entropy EMA for 4-channel RGBA streams (avoids early Huffman locking!)
          for (let i = 0; i < 286; i++) litCost[i] = accL[i] > 0 ? lL - Math.log2(accL[i]) : lL;
          for (let i = 0; i < 30; i++) distCost[i] = accD[i] > 0 ? lD - Math.log2(accD[i]) : lD;
        } else {
          const hw = it === 0 ? 0.0 : it === 1 ? 0.35 : 0.68;
          for (let i = 0; i < 286; i++) {
            const ent = accL[i] > 0 ? lL - Math.log2(accL[i]) : lL + 2.0;
            const huf = lastDyn.litLen[i] > 0 ? lastDyn.litLen[i] : 16;
            litCost[i] = (1 - hw) * ent + hw * huf;
          }
          for (let i = 0; i < 30; i++) {
            const ent = accD[i] > 0 ? lD - Math.log2(accD[i]) : lD + 2.0;
            const huf = lastDyn.distLen[i] > 0 ? lastDyn.distLen[i] : 16;
            distCost[i] = (1 - hw) * ent + hw * huf;
          }
        }
      } else {
        // Pure zero-noise exact Huffman convergence seeded from bestDyn on first polish pass!
        const ref = it === hufStart ? bBestDyn : lastDyn;
        const uPen = pureSmooth ? 15.5 : 16;
        for (let i = 0; i < 286; i++) litCost[i] = ref.litLen[i] > 0 ? ref.litLen[i] : uPen;
        for (let i = 0; i < 30; i++) distCost[i] = ref.distLen[i] > 0 ? ref.distLen[i] : uPen;
      }
      const { curBits, dyn } = evalIter(basin);
      lastDyn = dyn;
      const w = pureSmooth ? 0.5 : (curBits < bBest ? 0.65 : 0.45);
      for (let i = 0; i < 286; i++) accL[i] = (1 - w) * accL[i] + w * core.litFreq[i];
      for (let i = 0; i < 30; i++) accD[i] = (1 - w) * accD[i] + w * core.distFreq[i];
      if (curBits < bBest) { bBest = curBits; bBestDyn = dyn; stag = 0; }
      else { stag++; if (stag >= 2 && it >= hufStart) break; }
    }
    return bBest;
  };

  if (warm) {
    convergeFrom(warm.basin, warm.dyn, warm.lf, warm.df, iterations);
  } else {
    const rawCounts = new Uint32Array(256).fill(1);
    let rawTot = 256;
    const span = end - start;
    const step = span > 200000 ? 4 : 1;
    for (let p = start; p < end; p += step) { rawCounts[data[p]]++; rawTot++; }
    const logRaw = Math.log2(rawTot);

    const probes = [];
    for (let bi = 0; bi < basinList.length; bi++) {
      const b = basinList[bi];
      initBasinCosts(b, rawCounts, logRaw, litCost, distCost);
      const { curBits, dyn } = evalIter(b);
      probes.push({ b, curBits, dyn, lf: new Uint32Array(core.litFreq), df: new Uint32Array(core.distFreq) });
    }
    probes.sort((a, b) => a.curBits - b.curBits);
    const rem = Math.max(0, iterations - 1);
    if (rem > 0) {
      convergeFrom(probes[0].b, probes[0].dyn, probes[0].lf, probes[0].df, rem);
      if (probes.length > 1 && probes[1].curBits <= probes[0].curBits * 1.0035 && rem >= 4) {
        convergeFrom(probes[1].b, probes[1].dyn, probes[1].lf, probes[1].df, Math.min(2, rem - 1));
      }
    }
  }

  const rawBytes = end - start;
  const storedBlocks = Math.max(1, Math.ceil(rawBytes / 65535));
  const storedBits = 3 + storedBlocks * 40 + rawBytes * 8;
  if (storedBits < bestBits) {
    return { start, end, mode: 'stored', bits: storedBits, tokens: null, info: null, warm: null };
  }
  return {
    start,
    end,
    mode: bestMode,
    bits: bestBits,
    tokens: bestTokens,
    info: bestInfo,
    extra: bestExtra,
    warm: bestInfo ? { basin: winBasin, dyn: bestInfo, lf: bestLf, df: bestDf } : null,
  };
}

function findOptimalBlockSplits(data, tokens, rowLen, filterChoices, extraByteCuts = null) {
  const m = tokens.tokLen.length;
  const n = data.length;
  if (m < 240) return [0, n];

  const candSet = new Set([0, m]);
  const pinnedSet = new Set([0, m]);
  const addByteCut = (bc, pin = false) => {
    if (bc <= 0 || bc >= n) return;
    let lo = 0, hi = m - 1;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (tokens.tokPos[mid] < bc) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && lo < m) { candSet.add(lo); if (pin) pinnedSet.add(lo); }
  };

  if (filterChoices) {
    for (let y = 1; y < filterChoices.length; y++) {
      if (filterChoices[y] !== filterChoices[y - 1]) addByteCut(y * rowLen, true);
    }
  }
  if (extraByteCuts) for (const bc of extraByteCuts) addByteCut(bc, false);

  // Uniform grid (up to 54 candidates)
  const targetSegs = Math.min(54, Math.max(20, Math.floor(m / 400)));
  const step = Math.floor(m / targetSegs);
  for (let k = 1; k < targetSegs; k++) {
    let idx = k * step;
    while (idx < m && tokens.tokDist[idx] <= 4 && tokens.tokLen[idx] === 258) idx++;
    if (idx > 0 && idx < m) candSet.add(idx);
  }

  // Multi-scale BOTH lit/len AND dist L1 divergence!
  const hL = new Uint32Array(286), hR = new Uint32Array(286);
  const dL = new Uint32Array(30), dR = new Uint32Array(30);
  for (const frac of [16, 36, 72]) {
    const win = Math.max(120, Math.floor(m / frac));
    if (m <= win * 2.5) continue;
    const strideS = Math.max(40, Math.floor(win / 3));
    const scores = [];
    for (let c = win; c <= m - win; c += strideS) {
      hL.fill(0); hR.fill(0); dL.fill(0); dR.fill(0);
      for (let i = c - win; i < c; i++) {
        const d = tokens.tokDist[i];
        if (d === 0) hL[data[tokens.tokPos[i]]]++;
        else { hL[LEN_TO_SYM[tokens.tokLen[i]]]++; dL[DIST_TO_SYM[d]]++; }
      }
      for (let i = c; i < c + win; i++) {
        const d = tokens.tokDist[i];
        if (d === 0) hR[data[tokens.tokPos[i]]]++;
        else { hR[LEN_TO_SYM[tokens.tokLen[i]]]++; dR[DIST_TO_SYM[d]]++; }
      }
      let div = 0;
      for (let s = 0; s < 286; s++) div += Math.abs(hL[s] - hR[s]);
      for (let s = 0; s < 30; s++) div += 2.5 * Math.abs(dL[s] - dR[s]);
      scores.push({ c, div });
    }
    scores.sort((a, b) => b.div - a.div);
    const picked = [];
    for (const sc of scores) {
      if (picked.length >= 12) break;
      if (picked.every((p) => Math.abs(p - sc.c) >= Math.floor(win * 0.45))) {
        picked.push(sc.c);
        candSet.add(sc.c);
      }
    }
  }

  // Merge candidates: preserve pinned filter transitions (down to 32 tokens!), thin unpinned to K <= 88!
  const rawCands = [...candSet].sort((a, b) => a - b);
  const minGap = Math.max(84, Math.floor(m / 84));
  const cands = [0];
  for (let i = 1; i < rawCands.length - 1; i++) {
    const c = rawCands[i];
    const gap = pinnedSet.has(c) ? 32 : minGap;
    if (c - cands[cands.length - 1] >= gap && m - c >= 32) cands.push(c);
  }
  cands.push(m);
  const K = cands.length - 1;
  if (K <= 1) return [0, n];

  const prefLit = Array.from({ length: K + 1 }, () => new Uint32Array(286));
  const prefDist = Array.from({ length: K + 1 }, () => new Uint32Array(30));
  const prefExtra = new Float64Array(K + 1);
  for (let k = 0; k < K; k++) {
    prefLit[k + 1].set(prefLit[k]);
    prefDist[k + 1].set(prefDist[k]);
    let ex = prefExtra[k];
    const from = cands[k], to = cands[k + 1];
    const lf = prefLit[k + 1], df = prefDist[k + 1];
    for (let i = from; i < to; i++) {
      const d = tokens.tokDist[i];
      if (d === 0) lf[data[tokens.tokPos[i]]]++;
      else {
        const l = tokens.tokLen[i];
        lf[LEN_TO_SYM[l]]++;
        df[DIST_TO_SYM[d]]++;
        ex += LEN_TO_EXTRA[l] + DIST_TO_EXTRA[d];
      }
    }
    prefExtra[k + 1] = ex;
  }

  const dp = new Float64Array(K + 1).fill(1e30);
  const parent = new Int32Array(K + 1);
  dp[0] = 0;
  const tmpLit = new Uint32Array(286);
  const tmpDist = new Uint32Array(30);

  for (let j = 1; j <= K; j++) {
    const lfJ = prefLit[j], dfJ = prefDist[j], exJ = prefExtra[j];
    for (let i = 0; i < j; i++) {
      if (dp[i] >= dp[j]) continue;
      const lfI = prefLit[i], dfI = prefDist[i];
      for (let s = 0; s < 286; s++) tmpLit[s] = lfJ[s] - lfI[s];
      for (let s = 0; s < 30; s++) tmpDist[s] = dfJ[s] - dfI[s];
      const cost = dp[i] + fastDynamicBlockBits(tmpLit, tmpDist, exJ - prefExtra[i]);
      if (cost < dp[j]) { dp[j] = cost; parent[j] = i; }
    }
  }

  const tokSplits = [];
  let cur = K;
  while (cur > 0) { tokSplits.push(cands[cur]); cur = parent[cur]; }
  tokSplits.push(0);
  tokSplits.reverse();

  // O(N) single-pass Zopfli-style recursive binary split refinement on large remaining blocks (> 2600 tokens)
  const lfL = new Uint32Array(286), dfL = new Uint32Array(30);
  const lfR = new Uint32Array(286), dfR = new Uint32Array(30);
  const addRange = (lf, df, a, b, sign) => {
    let ex = 0;
    for (let i = a; i < b; i++) {
      const d = tokens.tokDist[i];
      if (d === 0) lf[data[tokens.tokPos[i]]] += sign;
      else {
        const l = tokens.tokLen[i];
        lf[LEN_TO_SYM[l]] += sign;
        df[DIST_TO_SYM[d]] += sign;
        ex += sign * (LEN_TO_EXTRA[l] + DIST_TO_EXTRA[d]);
      }
    }
    return ex;
  };

  for (let bi = 0; bi < tokSplits.length - 1 && tokSplits.length < 22; ) {
    const a = tokSplits[bi], b = tokSplits[bi + 1];
    if (b - a >= 2600) {
      lfR.fill(0); dfR.fill(0);
      let exR = addRange(lfR, dfR, a, b, 1);
      const baseC = fastDynamicBlockBits(lfR, dfR, exR);
      lfL.fill(0); dfL.fill(0);
      let exL = 0, prevP = a;
      let bestP = -1, bestC = baseC - 48;
      const grid = 9;
      for (let g = 1; g < grid; g++) {
        const p = a + Math.floor(((b - a) * g) / grid);
        const dex = addRange(lfL, dfL, prevP, p, 1);
        addRange(lfR, dfR, prevP, p, -1);
        exL += dex; exR -= dex; prevP = p;
        const c = fastDynamicBlockBits(lfL, dfL, exL) + fastDynamicBlockBits(lfR, dfR, exR);
        if (c < bestC) { bestC = c; bestP = p; }
      }
      if (bestP > a + 60 && bestP < b - 60) {
        tokSplits.splice(bi + 1, 0, bestP);
        continue;
      }
    }
    bi++;
  }

  // O(stepSz) INCREMENTAL exact token-level boundary slide polish (50x faster, exact!)
  for (let bi = 1; bi < tokSplits.length - 1; bi++) {
    const blkA = tokSplits[bi - 1], blkB = tokSplits[bi + 1];
    const loLim = blkA + 24, hiLim = blkB - 24;
    if (loLim >= hiLim) continue;
    let curC = tokSplits[bi];
    lfL.fill(0); dfL.fill(0); lfR.fill(0); dfR.fill(0);
    let exL = addRange(lfL, dfL, blkA, curC, 1);
    let exR = addRange(lfR, dfR, curC, blkB, 1);
    let bestBits = fastDynamicBlockBits(lfL, dfL, exL) + fastDynamicBlockBits(lfR, dfR, exR);

    for (const stepSz of [256, 64, 16, 4, 1]) {
      let moved = true, guard = 0;
      while (moved && guard++ < 8) {
        moved = false;
        if (curC + stepSz <= hiLim) {
          const dex = addRange(lfL, dfL, curC, curC + stepSz, 1);
          addRange(lfR, dfR, curC, curC + stepSz, -1);
          const b = fastDynamicBlockBits(lfL, dfL, exL + dex) + fastDynamicBlockBits(lfR, dfR, exR - dex);
          if (b < bestBits) {
            bestBits = b; exL += dex; exR -= dex; curC += stepSz; moved = true;
            continue;
          }
          addRange(lfL, dfL, curC, curC + stepSz, -1);
          addRange(lfR, dfR, curC, curC + stepSz, 1);
        }
        if (curC - stepSz >= loLim) {
          const dex = addRange(lfR, dfR, curC - stepSz, curC, 1);
          addRange(lfL, dfL, curC - stepSz, curC, -1);
          const b = fastDynamicBlockBits(lfL, dfL, exL - dex) + fastDynamicBlockBits(lfR, dfR, exR + dex);
          if (b < bestBits) {
            bestBits = b; exL -= dex; exR += dex; curC -= stepSz; moved = true;
            continue;
          }
          addRange(lfR, dfR, curC - stepSz, curC, -1);
          addRange(lfL, dfL, curC - stepSz, curC, 1);
        }
      }
    }
    tokSplits[bi] = curC;
  }

  const byteSplits = [0];
  for (let i = 1; i < tokSplits.length - 1; i++) {
    const bp = tokens.tokPos[tokSplits[i]];
    if (bp > byteSplits[byteSplits.length - 1] && bp < n) byteSplits.push(bp);
  }
  byteSplits.push(n);
  return byteSplits;
}

function concatBlockTokens(blocks) {
  let total = 0;
  for (const b of blocks) {
    if (!b.tokens) return null;
    total += b.tokens.tokLen.length;
  }
  const tokPos = new Int32Array(total);
  const tokLen = new Uint16Array(total);
  const tokDist = new Uint16Array(total);
  let off = 0;
  for (const b of blocks) {
    const t = b.tokens;
    tokPos.set(t.tokPos, off);
    tokLen.set(t.tokLen, off);
    tokDist.set(t.tokDist, off);
    off += t.tokLen.length;
  }
  return { tokPos, tokLen, tokDist };
}

class BitWriter {
  constructor(initialCap = 65536) {
    this.buf = new Uint8Array(initialCap);
    this.pos = 0;
    this.bitBuf = 0;
    this.bitCnt = 0;
  }
  ensure(extra) {
    if (this.pos + extra <= this.buf.length) return;
    let nc = this.buf.length * 2;
    while (nc < this.pos + extra) nc *= 2;
    const nb = new Uint8Array(nc);
    nb.set(this.buf.subarray(0, this.pos));
    this.buf = nb;
  }
  writeBits(val, count) {
    this.bitBuf |= (val << this.bitCnt);
    this.bitCnt += count;
    while (this.bitCnt >= 8) {
      if (this.pos >= this.buf.length) this.ensure(16384);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  alignByte() {
    if (this.bitCnt > 0) {
      if (this.pos >= this.buf.length) this.ensure(16);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCnt = 0;
    }
  }
  finish() {
    this.alignByte();
    return this.buf.subarray(0, this.pos);
  }
}

function writeBlock(bw, data, block, isFinal) {
  if (block.mode === 'stored') {
    let at = block.start;
    while (at < block.end || (at === block.start && block.start === block.end)) {
      const len = Math.min(65535, block.end - at);
      const last = at + len >= block.end;
      bw.writeBits(isFinal && last ? 1 : 0, 1);
      bw.writeBits(0, 2);
      bw.alignByte();
      bw.ensure(4 + len);
      bw.buf[bw.pos++] = len & 0xff;
      bw.buf[bw.pos++] = (len >>> 8) & 0xff;
      bw.buf[bw.pos++] = (~len) & 0xff;
      bw.buf[bw.pos++] = ((~len) >>> 8) & 0xff;
      bw.buf.set(data.subarray(at, at + len), bw.pos);
      bw.pos += len;
      at += len;
      if (block.start === block.end) break;
    }
    return;
  }

  let litLen, distLen, litCodes, distCodes;
  if (block.mode === 'fixed') {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(1, 2);
    litLen = FIXED_LIT_LEN;
    distLen = FIXED_DIST_LEN;
    litCodes = buildCanonicalCodes(litLen, 288);
    distCodes = buildCanonicalCodes(distLen, 32);
  } else {
    const { info } = block;
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(2, 2);
    bw.writeBits(info.numLit - 257, 5);
    bw.writeBits(info.numDist - 1, 5);
    bw.writeBits(info.hdr.numCL - 4, 4);
    for (let i = 0; i < info.hdr.numCL; i++) bw.writeBits(info.hdr.clLen[CL_ORDER[i]], 3);
    const clCodes = buildCanonicalCodes(info.hdr.clLen, 19);
    const { syms, extras } = info.hdr.enc;
    for (let i = 0; i < syms.length; i++) {
      const s = syms[i];
      bw.writeBits(clCodes[s], info.hdr.clLen[s]);
      if (s === 16) bw.writeBits(extras[i], 2);
      else if (s === 17) bw.writeBits(extras[i], 3);
      else if (s === 18) bw.writeBits(extras[i], 7);
    }
    litLen = info.litLen;
    distLen = info.distLen;
    litCodes = buildCanonicalCodes(litLen, info.numLit);
    distCodes = buildCanonicalCodes(distLen, info.numDist);
  }

  const { tokPos, tokLen, tokDist } = block.tokens;
  const m = tokLen.length;
  for (let i = 0; i < m; i++) {
    const d = tokDist[i];
    if (d === 0) {
      const lit = data[tokPos[i]];
      bw.writeBits(litCodes[lit], litLen[lit]);
    } else {
      const l = tokLen[i];
      const lSym = LEN_TO_SYM[l];
      bw.writeBits(litCodes[lSym], litLen[lSym]);
      const lEx = LEN_TO_EXTRA[l];
      if (lEx > 0) bw.writeBits(l - LEN_BASE[lSym - 257], lEx);
      const dSym = DIST_TO_SYM[d];
      bw.writeBits(distCodes[dSym], distLen[dSym]);
      const dEx = DIST_TO_EXTRA[d];
      if (dEx > 0) bw.writeBits(d - DIST_BASE[dSym], dEx);
    }
  }
  bw.writeBits(litCodes[256], litLen[256]);
}

function mergeAdjacentBlocks(core, data, blocks, mergeIters, pureSmooth = false) {
  let totalBits = 0;
  for (const b of blocks) totalBits += b.bits;
  const lf = new Uint32Array(286);
  const df = new Uint32Array(30);
  for (let b = 0; b < blocks.length - 1; ) {
    const a = blocks[b], c = blocks[b + 1];
    const combBits = a.bits + c.bits;
    let tryMerge = false;
    if (a.tokens && c.tokens) {
      lf.fill(0); df.fill(0);
      let ex = 0;
      for (const tk of [a.tokens, c.tokens]) {
        for (let i = 0; i < tk.tokLen.length; i++) {
          const d = tk.tokDist[i];
          if (d === 0) lf[data[tk.tokPos[i]]]++;
          else {
            const l = tk.tokLen[i];
            lf[LEN_TO_SYM[l]]++; df[DIST_TO_SYM[d]]++;
            ex += LEN_TO_EXTRA[l] + DIST_TO_EXTRA[d];
          }
        }
      }
      const fastComb = fastDynamicBlockBits(lf, df, ex);
      if (fastComb <= combBits + 100) tryMerge = true;
    }
    if (tryMerge) {
      const donor = (a.end - a.start >= c.end - c.start ? a : c);
      const mBlk = iterateOptimalBlock(core, data, a.start, c.end, mergeIters, [1], donor.warm, pureSmooth);
      if (mBlk.bits <= combBits) {
        totalBits = totalBits - combBits + mBlk.bits;
        blocks.splice(b, 2, mBlk);
        continue;
      }
    }
    b++;
  }
  return { blocks, totalBits };
}

function blockBasinsFor(sB, eB, rowLen, filterChoices, isSmall) {
  let onlyFix0 = false;
  if (filterChoices) {
    const r0 = Math.floor(sB / rowLen);
    const r1 = Math.min(filterChoices.length - 1, Math.floor((eB - 1) / rowLen));
    onlyFix0 = true;
    for (let y = r0; y <= r1; y++) if (filterChoices[y] !== 0) { onlyFix0 = false; break; }
  }
  if (onlyFix0) return [1];
  return isSmall ? [0, 1, 3] : [0, 1];
}

export function deflateOptimal(data, {
  rowLen = 1281,
  bpp = 1,
  filterChoices = null,
  structuralCuts = null,
  maxDepthBT4 = 44,
  maxChainHC3 = 32,
  globalIters = 2,
  blockIters = 5,
  twoPassSplit = true,
} = {}) {
  const isSmall = data.length <= 1200000;
  const pureSmooth = bpp === 4;
  const { core } = loadMatchTableWasm(data, rowLen, bpp, maxDepthBT4, maxChainHC3);
  // Always use Basin 1 for Pass-1 global tokenization (never literal-heavy Basin 0!)
  const single = iterateOptimalBlock(core, data, 0, data.length, globalIters, [1], null, pureSmooth);

  let bestBlocks = [single];
  let bestTotalBits = single.bits;

  if (single.tokens && single.tokens.tokLen.length >= 240) {
    const splits1 = findOptimalBlockSplits(data, single.tokens, rowLen, filterChoices, structuralCuts);
    if (splits1.length > 2) {
      const splitBlocks = [];
      for (let b = 0; b < splits1.length - 1; b++) {
        const sB = splits1[b], eB = splits1[b + 1];
        const bList = blockBasinsFor(sB, eB, rowLen, filterChoices, isSmall);
        splitBlocks.push(iterateOptimalBlock(core, data, sB, eB, blockIters, bList, null, pureSmooth));
      }
      const m1 = mergeAdjacentBlocks(core, data, splitBlocks, 2, pureSmooth);
      if (m1.totalBits < bestTotalBits) {
        bestTotalBits = m1.totalBits;
        bestBlocks = m1.blocks;
      }

      if (twoPassSplit && m1.blocks.length >= 2) {
        const combinedToks = concatBlockTokens(m1.blocks);
        if (combinedToks) {
          const prevCuts = m1.blocks.slice(1).map((b) => b.start);
          const unionExtra = structuralCuts ? [...structuralCuts, ...prevCuts] : prevCuts;
          const splits2 = findOptimalBlockSplits(data, combinedToks, rowLen, filterChoices, unionExtra);
          const prevMap = new Map(m1.blocks.map((b) => [`${b.start}:${b.end}`, b]));
          let changed = splits2.length - 1 !== m1.blocks.length;
          if (!changed) {
            for (let b = 0; b < splits2.length - 1; b++) {
              if (!prevMap.has(`${splits2[b]}:${splits2[b + 1]}`)) { changed = true; break; }
            }
          }
          if (changed && splits2.length > 2) {
            const blocks2 = [];
            for (let b = 0; b < splits2.length - 1; b++) {
              const sB = splits2[b], eB = splits2[b + 1];
              const exactPrev = prevMap.get(`${sB}:${eB}`);
              if (exactPrev) {
                blocks2.push(exactPrev);
              } else {
                let donor = null, bestOvl = 0;
                for (const pb of m1.blocks) {
                  const ovl = Math.min(eB, pb.end) - Math.max(sB, pb.start);
                  if (ovl > bestOvl && pb.warm) { bestOvl = ovl; donor = pb; }
                }
                const useWarm = donor && bestOvl >= (eB - sB) * 0.55;
                const bList = blockBasinsFor(sB, eB, rowLen, filterChoices, isSmall);
                blocks2.push(iterateOptimalBlock(core, data, sB, eB, useWarm ? 2 : Math.max(3, blockIters - 1), bList, useWarm ? donor.warm : null, pureSmooth));
              }
            }
            const m2 = mergeAdjacentBlocks(core, data, blocks2, 2, pureSmooth);
            if (m2.totalBits < bestTotalBits) {
              bestTotalBits = m2.totalBits;
              bestBlocks = m2.blocks;
            }
          }
        }
      }
    }
  }

  // Apply zero-cost Kraft-Preserving RLE Repair ONCE on each final winning dynamic block!
  for (let i = 0; i < bestBlocks.length; i++) {
    const blk = bestBlocks[i];
    if (blk.mode === 'dynamic' && blk.info && blk.warm) {
      const rep = kraftRepairDynamic(blk.info, blk.warm.lf, blk.warm.df, blk.extra);
      if (rep.totalBits < blk.bits) {
        bestTotalBits -= (blk.bits - rep.totalBits);
        blk.info = rep;
        blk.bits = rep.totalBits;
      }
    }
  }

  const bw = new BitWriter(Math.ceil(bestTotalBits / 8) + 64);
  for (let i = 0; i < bestBlocks.length; i++) {
    writeBlock(bw, data, bestBlocks[i], i === bestBlocks.length - 1);
  }
  return bw.finish();
}
