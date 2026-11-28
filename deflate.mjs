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

const PM_W = new Float64Array(10240);
const PM_C = new Int16Array(10240);
const PM_A = new Int16Array(10240);
const PM_B = new Int16Array(10240);
const PM_PREV = new Int16Array(600);
const PM_PKGS = new Int16Array(600);
const PM_NEXT = new Int16Array(600);
const PM_STACK = new Int16Array(10240);
const PM_COUNTS = new Uint8Array(288);

function packageMerge(freqs, syms, n, maxBits, lengths) {
  let nodePtr = n;
  for (let i = 0; i < n; i++) {
    PM_W[i] = freqs[syms[i]];
    PM_C[i] = i;
  }
  let prevLen = 0;
  for (let bit = 0; bit < maxBits; bit++) {
    let pkgLen = 0;
    for (let i = 0; i + 1 < prevLen; i += 2) {
      const ia = PM_PREV[i], ib = PM_PREV[i + 1];
      const id = nodePtr++;
      PM_W[id] = PM_W[ia] + PM_W[ib];
      PM_C[id] = -1;
      PM_A[id] = ia;
      PM_B[id] = ib;
      PM_PKGS[pkgLen++] = id;
    }
    let nextLen = 0, li = 0, pi = 0;
    while (li < n && pi < pkgLen) {
      if (PM_W[li] <= PM_W[PM_PKGS[pi]]) PM_NEXT[nextLen++] = li++;
      else PM_NEXT[nextLen++] = PM_PKGS[pi++];
    }
    while (li < n) PM_NEXT[nextLen++] = li++;
    while (pi < pkgLen) PM_NEXT[nextLen++] = PM_PKGS[pi++];
    for (let i = 0; i < nextLen; i++) PM_PREV[i] = PM_NEXT[i];
    prevLen = nextLen;
  }
  PM_COUNTS.fill(0, 0, n);
  let sp = 2 * n - 2;
  for (let i = 0; i < sp; i++) PM_STACK[i] = PM_PREV[i];
  while (sp > 0) {
    const id = PM_STACK[--sp];
    const c = PM_C[id];
    if (c >= 0) PM_COUNTS[c]++;
    else { PM_STACK[sp++] = PM_A[id]; PM_STACK[sp++] = PM_B[id]; }
  }
  for (let i = 0; i < n; i++) lengths[syms[i]] = PM_COUNTS[i];
}

export function buildHuffmanLengths(freqs, numSyms, maxBits, outLengths = null) {
  const lengths = outLengths ?? new Uint8Array(numSyms);
  if (outLengths) lengths.fill(0, 0, numSyms);
  let n = 0;
  for (let i = 0; i < numSyms; i++) if (freqs[i] > 0) H_SYMS[n++] = i;
  if (n === 0) return lengths;
  if (n === 1) { lengths[H_SYMS[0]] = 1; return lengths; }
  if (n === 2) { lengths[H_SYMS[0]] = 1; lengths[H_SYMS[1]] = 1; return lengths; }

  if (n > 20) {
    // Shell sort on strict total order (freq asc, sym asc): 100% bit-identical to insertion sort, 4x faster on n=150..286!
    for (let gi = 0; gi < 5; gi++) {
      const gap = gi === 0 ? 57 : gi === 1 ? 23 : gi === 2 ? 10 : gi === 3 ? 4 : 1;
      if (gap >= n) continue;
      for (let i = gap; i < n; i++) {
        const s = H_SYMS[i];
        const fs = freqs[s];
        let j = i - gap;
        while (j >= 0 && (freqs[H_SYMS[j]] > fs || (freqs[H_SYMS[j]] === fs && H_SYMS[j] > s))) {
          H_SYMS[j + gap] = H_SYMS[j];
          j -= gap;
        }
        H_SYMS[j + gap] = s;
      }
    }
  } else {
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

const RLE_GOOD = new Uint8Array(320);
const CL_ARR = new Uint8Array(320);
const CL_DP = new Float64Array(321);
const CL_ACT_SYM = new Uint8Array(321);
const CL_ACT_LEN = new Uint8Array(321);
const CL_FREQ = new Uint32Array(19);
const CL_LEN_TMP = new Uint8Array(19);
const CL_LEN_BEST = new Uint8Array(19);
const CL_COST = new Float64Array(19);
const CL_INIT_COST = Float64Array.of(2.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3.5);
const CL_SYMS_TMP = new Uint8Array(320);
const CL_EX_TMP = new Uint8Array(320);
const CL_SYMS_BEST = new Uint8Array(320);
const CL_EX_BEST = new Uint8Array(320);
const TMP_LIT_LEN = new Uint8Array(286);
const TMP_DIST_LEN = new Uint8Array(30);
const BEST_LIT_LEN = new Uint8Array(286);
const BEST_DIST_LEN = new Uint8Array(30);

function optimizeHuffmanForRle(counts, numSyms, out, diffThr = 4) {
  out.set(counts.subarray(0, numSyms));
  let len = numSyms;
  while (len > 0 && out[len - 1] === 0) len--;
  if (len === 0) return false;
  RLE_GOOD.fill(0, 0, len);
  let sym = out[0], stride = 0;
  for (let i = 0; i < len + 1; i++) {
    if (i === len || out[i] !== sym) {
      if ((sym === 0 && stride >= 5) || (sym !== 0 && stride >= 7)) {
        for (let k = 0; k < stride; k++) RLE_GOOD[i - k - 1] = 1;
      }
      stride = 1;
      if (i !== len) sym = out[i];
    } else stride++;
  }
  stride = 0;
  let limit = out[0], sum = 0;
  let changed = false;
  for (let i = 0; i < len + 1; i++) {
    if (i === len || RLE_GOOD[i] || (i > 0 && RLE_GOOD[i - 1]) || Math.abs(out[i] - limit) >= diffThr) {
      if (stride >= 4 || (stride >= 3 && sum === 0)) {
        let count = Math.floor((sum + (stride >> 1)) / stride);
        if (count < 1) count = 1;
        if (sum === 0) count = 0;
        for (let k = 0; k < stride; k++) {
          const idx = i - k - 1;
          if (out[idx] !== count) { out[idx] = count; changed = true; }
        }
      }
      stride = 0; sum = 0;
      if (i < len - 3) limit = Math.floor((out[i] + out[i + 1] + out[i + 2] + out[i + 3] + 2) / 4);
      else if (i < len) limit = out[i];
      else limit = 0;
    }
    stride++;
    if (i !== len) sum += out[i];
  }
  return changed;
}

function runCodeLenDpBits(total, clCost, saveEnc) {
  CL_DP.fill(1e30, 0, total + 1);
  CL_DP[0] = 0;
  const c16Base = clCost[16] + 2;
  const c17Base = clCost[17] + 3;
  const c18Base = clCost[18] + 7;
  for (let i = 0; i < total; i++) {
    const base = CL_DP[i];
    if (base >= 1e29) continue;
    const v = CL_ARR[i];
    const cLit = base + clCost[v];
    if (cLit < CL_DP[i + 1]) { CL_DP[i + 1] = cLit; CL_ACT_SYM[i + 1] = v; CL_ACT_LEN[i + 1] = 1; }
    if (i > 0 && v === CL_ARR[i - 1]) {
      const maxR = Math.min(6, total - i);
      let run = 0;
      while (run < maxR && CL_ARR[i + run] === v) run++;
      if (run >= 3) {
        const c16 = base + c16Base;
        for (let r = 3; r <= run; r++) {
          if (c16 < CL_DP[i + r]) { CL_DP[i + r] = c16; CL_ACT_SYM[i + r] = 16; CL_ACT_LEN[i + r] = r; }
        }
      }
    }
    if (v === 0) {
      let zRun = 1;
      const maxZ = Math.min(138, total - i);
      while (zRun < maxZ && CL_ARR[i + zRun] === 0) zRun++;
      if (zRun >= 3) {
        const c17 = base + c17Base;
        if (zRun <= 10) {
          if (c17 < CL_DP[i + zRun]) { CL_DP[i + zRun] = c17; CL_ACT_SYM[i + zRun] = 17; CL_ACT_LEN[i + zRun] = zRun; }
          // Also allow leaving 3..6 zeros for a following 16/17 only when run continues past zRun (impossible here since zRun<=10 < maxZ unless i+zRun==total)
          for (let r = 3; r < zRun; r++) {
            if (c17 < CL_DP[i + r]) { CL_DP[i + r] = c17; CL_ACT_SYM[i + r] = 17; CL_ACT_LEN[i + r] = r; }
          }
        } else {
          // zRun >= 11: check 17(3..10) + exact 18 endpoints!
          for (let r = 3; r <= 10; r++) {
            if (c17 < CL_DP[i + r]) { CL_DP[i + r] = c17; CL_ACT_SYM[i + r] = 17; CL_ACT_LEN[i + r] = r; }
          }
          const c18 = base + c18Base;
          if (zRun < 138) {
            // Exact theorem: when zRun < 138 (reaches end of zero run in one 18 token), only r=zRun can beat multi-token splits!
            if (c18 < CL_DP[i + zRun]) { CL_DP[i + zRun] = c18; CL_ACT_SYM[i + zRun] = 18; CL_ACT_LEN[i + zRun] = zRun; }
          } else {
            // Run continues past 138: check tail splits 127..138 so remaining >=11 or >=3 can align cleanly!
            for (let r = 127; r <= 138; r++) {
              if (c18 < CL_DP[i + r]) { CL_DP[i + r] = c18; CL_ACT_SYM[i + r] = 18; CL_ACT_LEN[i + r] = r; }
            }
          }
        }
      }
    }
  }
  CL_FREQ.fill(0);
  let p = total, rleEx = 0, nSym = 0;
  if (saveEnc) {
    while (p > 0) {
      const s = CL_ACT_SYM[p];
      const r = CL_ACT_LEN[p];
      CL_FREQ[s]++;
      CL_SYMS_TMP[nSym] = s;
      if (s === 16) { CL_EX_TMP[nSym] = r - 3; rleEx += 2; }
      else if (s === 17) { CL_EX_TMP[nSym] = r - 3; rleEx += 3; }
      else if (s === 18) { CL_EX_TMP[nSym] = r - 11; rleEx += 7; }
      else CL_EX_TMP[nSym] = 0;
      nSym++;
      p -= r;
    }
  } else {
    while (p > 0) {
      const s = CL_ACT_SYM[p];
      CL_FREQ[s]++;
      if (s === 16) rleEx += 2;
      else if (s === 17) rleEx += 3;
      else if (s === 18) rleEx += 7;
      p -= CL_ACT_LEN[p];
    }
  }
  buildHuffmanLengths(CL_FREQ, 19, 7, CL_LEN_TMP);
  let numCL = 19;
  while (numCL > 4 && CL_LEN_TMP[CL_ORDER[numCL - 1]] === 0) numCL--;
  let bits = 14 + numCL * 3 + rleEx;
  for (let s = 0; s < 19; s++) if (CL_FREQ[s] > 0) bits += CL_FREQ[s] * CL_LEN_TMP[s];
  return { bits, numCL, nSym };
}

function encodeCodeLengthsBits(litLen, numLit, distLen, numDist) {
  const total = numLit + numDist;
  CL_ARR.set(litLen.subarray(0, numLit), 0);
  CL_ARR.set(distLen.subarray(0, numDist), numLit);
  let bestBits = runCodeLenDpBits(total, CL_INIT_COST, false).bits;
  CL_LEN_BEST.set(CL_LEN_TMP);
  for (let pass = 0; pass < 2; pass++) {
    for (let s = 0; s < 19; s++) CL_COST[s] = CL_LEN_BEST[s] > 0 ? CL_LEN_BEST[s] : 8.5;
    const candBits = runCodeLenDpBits(total, CL_COST, false).bits;
    if (candBits < bestBits) {
      bestBits = candBits;
      CL_LEN_BEST.set(CL_LEN_TMP);
    } else break;
  }
  return bestBits;
}

function encodeCodeLengthsBitsFast(litLen, numLit, distLen, numDist, clCost) {
  const total = numLit + numDist;
  CL_ARR.set(litLen.subarray(0, numLit), 0);
  CL_ARR.set(distLen.subarray(0, numDist), numLit);
  return runCodeLenDpBits(total, clCost, false).bits;
}

function encodeCodeLengthsOptimal(litLen, numLit, distLen, numDist) {
  const total = numLit + numDist;
  CL_ARR.set(litLen.subarray(0, numLit), 0);
  CL_ARR.set(distLen.subarray(0, numDist), numLit);

  let best = runCodeLenDpBits(total, CL_INIT_COST, true);
  CL_LEN_BEST.set(CL_LEN_TMP);
  CL_SYMS_BEST.set(CL_SYMS_TMP.subarray(0, best.nSym));
  CL_EX_BEST.set(CL_EX_TMP.subarray(0, best.nSym));

  for (let pass = 0; pass < 3; pass++) {
    for (let s = 0; s < 19; s++) CL_COST[s] = CL_LEN_BEST[s] > 0 ? CL_LEN_BEST[s] : 8.5;
    const cand = runCodeLenDpBits(total, CL_COST, true);
    if (cand.bits < best.bits) {
      best = cand;
      CL_LEN_BEST.set(CL_LEN_TMP);
      CL_SYMS_BEST.set(CL_SYMS_TMP.subarray(0, best.nSym));
      CL_EX_BEST.set(CL_EX_TMP.subarray(0, best.nSym));
    } else break;
  }
  const nSym = best.nSym;
  const syms = new Uint8Array(nSym);
  const extras = new Uint8Array(nSym);
  for (let i = 0; i < nSym; i++) {
    syms[i] = CL_SYMS_BEST[nSym - 1 - i];
    extras[i] = CL_EX_BEST[nSym - 1 - i];
  }
  return { enc: { syms, extras }, clLen: new Uint8Array(CL_LEN_BEST), numCL: best.numCL, bits: best.bits };
}

const SMOOTH_LIT = new Uint32Array(286);
const SMOOTH_DIST = new Uint32Array(30);

function evalDynamicBitsForFreqs(treeLitFreq, treeDistFreq, realLitFreq, realDistFreq, extraBitsTotal, fastHdr = false) {
  buildHuffmanLengths(treeLitFreq, 286, 15, TMP_LIT_LEN);
  let hasDist = false;
  for (let i = 0; i < 30; i++) if (treeDistFreq[i] > 0) { hasDist = true; break; }
  if (hasDist) buildHuffmanLengths(treeDistFreq, 30, 15, TMP_DIST_LEN);
  else { TMP_DIST_LEN.fill(0); TMP_DIST_LEN[0] = 1; }

  for (let i = 0; i < 286; i++) if (realLitFreq[i] > 0 && TMP_LIT_LEN[i] === 0) return 1e30;
  for (let i = 0; i < 30; i++) if (realDistFreq[i] > 0 && TMP_DIST_LEN[i] === 0) return 1e30;

  let numLit = 286;
  while (numLit > 257 && TMP_LIT_LEN[numLit - 1] === 0) numLit--;
  let numDist = 30;
  while (numDist > 1 && TMP_DIST_LEN[numDist - 1] === 0) numDist--;

  const hdrBits = fastHdr
    ? encodeCodeLengthsBitsFast(TMP_LIT_LEN, numLit, TMP_DIST_LEN, numDist, CL_INIT_COST)
    : encodeCodeLengthsBits(TMP_LIT_LEN, numLit, TMP_DIST_LEN, numDist);
  let dataBits = extraBitsTotal;
  for (let i = 0; i < numLit; i++) if (realLitFreq[i] > 0) dataBits += realLitFreq[i] * TMP_LIT_LEN[i];
  for (let i = 0; i < numDist; i++) if (realDistFreq[i] > 0) dataBits += realDistFreq[i] * TMP_DIST_LEN[i];
  return 3 + hdrBits + dataBits;
}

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

function ensureHdr(info) {
  if (!info.hdr) info.hdr = encodeCodeLengthsOptimal(info.litLen, info.numLit, info.distLen, info.numDist);
  return info.hdr;
}

function kraftRepairDynamic(baseInfo, realLitFreq, realDistFreq, extraBitsTotal) {
  const litLen = new Uint8Array(baseInfo.litLen);
  const distLen = new Uint8Array(baseInfo.distLen);
  let best = baseInfo;
  const baseClCost = new Float64Array(19);
  encodeCodeLengthsBits(litLen, baseInfo.numLit, distLen, baseInfo.numDist);
  for (let s = 0; s < 19; s++) baseClCost[s] = CL_LEN_BEST[s] > 0 ? CL_LEN_BEST[s] : 8.5;

  const evalCand = () => {
    let nL = 286;
    while (nL > 257 && litLen[nL - 1] === 0) nL--;
    let nD = 30;
    while (nD > 1 && distLen[nD - 1] === 0) nD--;
    let dataBits = extraBitsTotal;
    for (let i = 0; i < nL; i++) if (realLitFreq[i] > 0) { if (litLen[i] === 0) return null; dataBits += realLitFreq[i] * litLen[i]; }
    for (let i = 0; i < nD; i++) if (realDistFreq[i] > 0) { if (distLen[i] === 0) return null; dataBits += realDistFreq[i] * distLen[i]; }
    if (dataBits + 29 >= best.totalBits) return null;
    const fastHdr = encodeCodeLengthsBitsFast(litLen, nL, distLen, nD, baseClCost);
    if (3 + fastHdr + dataBits >= best.totalBits + 6) return null;
    const hdrBits = encodeCodeLengthsBits(litLen, nL, distLen, nD);
    if (3 + hdrBits + dataBits >= best.totalBits) return null;
    for (let s = 0; s < 19; s++) baseClCost[s] = CL_LEN_BEST[s] > 0 ? CL_LEN_BEST[s] : 8.5;
    return { totalBits: 3 + hdrBits + dataBits, litLen: new Uint8Array(litLen), distLen: new Uint8Array(distLen), numLit: nL, numDist: nD, hdr: null };
  };

  const repairArr = (arr, freq, N) => {
    const maxP = best.totalBits > 250000 ? 1 : 3;
    for (let pass = 0; pass < maxP; pass++) {
      let improved = false;
      // 1. 0-Hole Bridge (1-to-2 split & 2-to-3 split): bridge unused 0 between identical non-zero runs!
      for (let i = 0; i < N; i++) {
        if (arr[i] !== 0) continue;
        const cands = [];
        if (i > 0 && arr[i - 1] > 1 && ((i > 1 && arr[i - 2] === arr[i - 1]) || (i + 1 < N && arr[i + 1] === arr[i - 1]))) cands.push(arr[i - 1]);
        if (i + 1 < N && arr[i + 1] > 1 && (i === 0 || arr[i + 1] !== arr[i - 1]) && (i + 2 < N && arr[i + 2] === arr[i + 1])) cands.push(arr[i + 1]);
        for (let ci = 0; ci < cands.length; ci++) {
          const L = cands[ci];
          let bestJ = -1, bestF = 24;
          for (let j = 0; j < N; j++) {
            if (arr[j] === L - 1 && freq[j] < bestF) { bestF = freq[j]; bestJ = j; }
          }
          if (bestJ >= 0) {
            arr[i] = L; arr[bestJ] = L;
            const cand = evalCand();
            if (cand && cand.totalBits < best.totalBits) { best = cand; improved = true; break; }
            arr[i] = 0; arr[bestJ] = L - 1;
          }
          if (L <= 14) {
            let j1 = -1, j2 = -1, f1 = 20, f2 = 20;
            for (let j = 0; j < N; j++) {
              if (arr[j] !== L) continue;
              const fj = freq[j];
              if (fj < f1) { f2 = f1; j2 = j1; f1 = fj; j1 = j; }
              else if (fj < f2) { f2 = fj; j2 = j; }
            }
            if (j1 >= 0 && j2 >= 0 && f1 + f2 < 24) {
              arr[i] = L; arr[j1] = L + 1; arr[j2] = L + 1;
              const cand = evalCand();
              if (cand && cand.totalBits < best.totalBits) { best = cand; improved = true; break; }
              arr[i] = 0; arr[j1] = L; arr[j2] = L;
            }
          }
        }
      }

      // 2. Unused non-zero 0-Collapse: drop unused symbol (freq==0) to 0 and shorten highest-freq peer L -> L-1
      for (let i = 0; i < N; i++) {
        if (freq[i] !== 0 || arr[i] <= 1) continue;
        const L = arr[i];
        let bestJ = -1, bestF = -1;
        for (let j = 0; j < N; j++) {
          if (j !== i && arr[j] === L && freq[j] > bestF) { bestF = freq[j]; bestJ = j; }
        }
        if (bestJ >= 0) {
          arr[i] = 0; arr[bestJ] = L - 1;
          const cand = evalCand();
          if (cand && cand.totalBits < best.totalBits) { best = cand; improved = true; continue; }
          arr[i] = L; arr[bestJ] = L;
        }
      }

      // 3. Kraft-preserving 1-for-1 code-length swaps to extend RLE-16 runs (O(1) run-extension pre-filter!)
      for (let i = 0; i < N; i++) {
        const cur = arr[i];
        if (cur === 0) continue;
        const t0 = i > 0 ? arr[i - 1] : 0;
        const t1 = i + 1 < N ? arr[i + 1] : 0;
        const cands = [];
        if (t0 > 0 && t0 !== cur && Math.abs(t0 - cur) <= 4 && ((i > 1 && arr[i - 2] === t0) || t1 === t0)) cands.push(t0);
        if (t1 > 0 && t1 !== cur && t1 !== t0 && Math.abs(t1 - cur) <= 4 && (i + 2 < N && arr[i + 2] === t1)) cands.push(t1);
        for (let ci = 0; ci < cands.length; ci++) {
          const tgt = cands[ci];
          let bestJ = -1, bestPen = 28;
          for (let j = 0; j < N; j++) {
            if (j === i || arr[j] !== tgt) continue;
            const pen = (tgt - cur) * (freq[i] - freq[j]);
            if (pen < bestPen) {
              const breaksRun = j > 0 && arr[j - 1] === tgt && j + 1 < N && arr[j + 1] === tgt;
              if (!breaksRun || pen <= 6) { bestPen = pen; bestJ = j; }
            }
          }
          if (bestJ >= 0) {
            arr[i] = tgt; arr[bestJ] = cur;
            const cand = evalCand();
            if (cand && cand.totalBits < best.totalBits) { best = cand; improved = true; break; }
            arr[i] = cur; arr[bestJ] = tgt;
          }
        }
      }

      // 4. 1-Up + 2-Down: i: L-1 -> L (frees 2^-L), two j1,j2: L+1 -> L
      for (let i = 0; i < N; i++) {
        const cur = arr[i];
        if (cur === 0 || cur >= 14) continue;
        const L = cur + 1;
        if (!((i > 0 && arr[i - 1] === L) || (i + 1 < N && arr[i + 1] === L))) continue;
        let j1 = -1, j2 = -1, s1 = -1e9, s2 = -1e9;
        for (let j = 0; j < N; j++) {
          if (j === i || arr[j] !== L + 1) continue;
          const sc = freq[j] + (((j > 0 && arr[j - 1] === L) || (j + 1 < N && arr[j + 1] === L)) ? 8 : 0);
          if (sc > s1) { s2 = s1; j2 = j1; s1 = sc; j1 = j; }
          else if (sc > s2) { s2 = sc; j2 = j; }
        }
        if (j1 >= 0 && j2 >= 0 && freq[i] - (freq[j1] + freq[j2]) < 24) {
          arr[i] = L; arr[j1] = L; arr[j2] = L;
          const cand = evalCand();
          if (cand && cand.totalBits < best.totalBits) { best = cand; improved = true; continue; }
          arr[i] = cur; arr[j1] = L + 1; arr[j2] = L + 1;
        }
      }

      // 5. 1-Down + 2-Up: i: cur -> cur-1 (costs 2^-cur), two j1,j2: cur -> cur+1
      for (let i = 0; i < N; i++) {
        const cur = arr[i];
        if (cur <= 1 || cur >= 15) continue;
        const L = cur - 1;
        if (!((i > 0 && arr[i - 1] === L) || (i + 1 < N && arr[i + 1] === L))) continue;
        let j1 = -1, j2 = -1, f1 = 1e9, f2 = 1e9;
        for (let j = 0; j < N; j++) {
          if (j === i || arr[j] !== cur) continue;
          const fj = freq[j];
          if (fj < f1) { f2 = f1; j2 = j1; f1 = fj; j1 = j; }
          else if (fj < f2) { f2 = fj; j2 = j; }
        }
        if (j1 >= 0 && j2 >= 0 && (f1 + f2 - freq[i]) < 24) {
          arr[i] = L; arr[j1] = cur + 1; arr[j2] = cur + 1;
          const cand = evalCand();
          if (cand && cand.totalBits < best.totalBits) { best = cand; improved = true; continue; }
          arr[i] = cur; arr[j1] = cur; arr[j2] = cur;
        }
      }
      if (!improved) break;
    }
  };

  repairArr(litLen, realLitFreq, 286);
  repairArr(distLen, realDistFreq, 30);

  // 6. Double 0-Hole Bridge: L, 0, 0, L -> L, L, L, L funded by two symbols L-1 -> L (or one L-2 -> L-1)
  for (let i = 1; i < 284; i++) {
    if (litLen[i] === 0 && litLen[i + 1] === 0 && litLen[i - 1] > 1 && litLen[i + 2] === litLen[i - 1]) {
      const L = litLen[i - 1];
      let j1 = -1, j2 = -1, f1 = 20, f2 = 20;
      for (let j = 0; j < 286; j++) {
        if (litLen[j] !== L - 1) continue;
        if (realLitFreq[j] < f1) { f2 = f1; j2 = j1; f1 = realLitFreq[j]; j1 = j; }
        else if (realLitFreq[j] < f2) { f2 = realLitFreq[j]; j2 = j; }
      }
      if (j1 >= 0 && j2 >= 0) {
        litLen[i] = L; litLen[i + 1] = L; litLen[j1] = L; litLen[j2] = L;
        const cand = evalCand();
        if (cand && cand.totalBits < best.totalBits) { best = cand; continue; }
        litLen[i] = 0; litLen[i + 1] = 0; litLen[j1] = L - 1; litLen[j2] = L - 1;
      }
    }
  }
  return best;
}

function exactDynamicBlockBitsOnly(litFreq, distFreq, extraBitsTotal) {
  litFreq[256] = 1;
  let bestB = evalDynamicBitsForFreqs(litFreq, distFreq, litFreq, distFreq, extraBitsTotal, true);
  const litChg = optimizeHuffmanForRle(litFreq, 286, SMOOTH_LIT);
  SMOOTH_LIT[256] = 1;
  const distChg = optimizeHuffmanForRle(distFreq, 30, SMOOTH_DIST);
  if (litChg || distChg) {
    const b1 = evalDynamicBitsForFreqs(litChg ? SMOOTH_LIT : litFreq, distChg ? SMOOTH_DIST : distFreq, litFreq, distFreq, extraBitsTotal, true);
    if (b1 < bestB) bestB = b1;
  }
  return bestB;
}

export function exactDynamicBlockInfo(litFreq, distFreq, extraBitsTotal, tryRleSmooth = true, doKraftRepair = false) {
  litFreq[256] = 1;
  let bestB = evalDynamicBitsForFreqs(litFreq, distFreq, litFreq, distFreq, extraBitsTotal);
  BEST_LIT_LEN.set(TMP_LIT_LEN);
  BEST_DIST_LEN.set(TMP_DIST_LEN);
  if (tryRleSmooth) {
    const litChg = optimizeHuffmanForRle(litFreq, 286, SMOOTH_LIT);
    SMOOTH_LIT[256] = 1;
    const distChg = optimizeHuffmanForRle(distFreq, 30, SMOOTH_DIST);
    if (litChg && distChg) {
      const b1 = evalDynamicBitsForFreqs(SMOOTH_LIT, SMOOTH_DIST, litFreq, distFreq, extraBitsTotal);
      if (b1 < bestB) { bestB = b1; BEST_LIT_LEN.set(TMP_LIT_LEN); BEST_DIST_LEN.set(TMP_DIST_LEN); }
    }
    if (litChg) {
      const b2 = evalDynamicBitsForFreqs(SMOOTH_LIT, distFreq, litFreq, distFreq, extraBitsTotal);
      if (b2 < bestB) { bestB = b2; BEST_LIT_LEN.set(TMP_LIT_LEN); BEST_DIST_LEN.set(TMP_DIST_LEN); }
    }
    if (distChg) {
      const b3 = evalDynamicBitsForFreqs(litFreq, SMOOTH_DIST, litFreq, distFreq, extraBitsTotal);
      if (b3 < bestB) { bestB = b3; BEST_LIT_LEN.set(TMP_LIT_LEN); BEST_DIST_LEN.set(TMP_DIST_LEN); }
    }
  }
  const litLen = new Uint8Array(BEST_LIT_LEN);
  const distLen = new Uint8Array(BEST_DIST_LEN);
  let numLit = 286;
  while (numLit > 257 && litLen[numLit - 1] === 0) numLit--;
  let numDist = 30;
  while (numDist > 1 && distLen[numDist - 1] === 0) numDist--;
  const best = { totalBits: bestB, litLen, distLen, numLit, numDist, hdr: null };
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

function loadMatchTableWasm(data, rowLen, bpp, maxDepthBT4, maxChainHC3, exLimit = 6) {
  const core = getWasmCore(DIST_TO_SYM, LEN_BASE, LEN_TO_SYM, LEN_TO_EXTRA, DIST_EXTRA);
  core.data.set(data, 0);
  const strideDists = [];
  const addD = (d) => { if (d >= 1 && d <= 32768 && strideDists.length < 32 && !strideDists.includes(d)) strideDists.push(d); };
  addD(1);
  if (bpp > 1) {
    addD(bpp); addD(bpp * 2);
    const maxR = Math.min(8, Math.floor(32768 / rowLen));
    for (let r = 1; r <= maxR; r++) addD(rowLen * r);
    addD(rowLen - bpp); addD(rowLen + bpp);
  } else {
    const maxR = Math.min(25, Math.floor(32768 / rowLen));
    for (let r = 1; r <= Math.min(8, maxR); r++) addD(rowLen * r);
    addD(rowLen - 1); addD(rowLen + 1);
    if (maxR > 8) {
      // Dynamic 1-bpp 2D-Stride discovery (< 1ms): add top 4 non-RLE 4-byte match strides from r=9..maxR!
      const n = data.length;
      const scores = [];
      for (let r = 9; r <= maxR; r++) {
        const d = rowLen * r;
        let hits = 0;
        for (let i = d; i < n - 4; i += 16) {
          const v = data[i];
          if (v === data[i - 1] && v === data[i + 1] && v === data[i + 2]) continue;
          if (data[i - d] === v && data[i - d + 1] === data[i + 1] && data[i - d + 2] === data[i + 2] && data[i - d + 3] === data[i + 3]) hits++;
        }
        scores.push([hits, d]);
      }
      scores.sort((a, b) => b[0] - a[0]);
      for (let k = 0; k < scores.length && strideDists.length < 15; k++) {
        if (scores[k][0] > 0) addD(scores[k][1]);
      }
    }
  }
  strideDists.sort((a, b) => a - b);
  for (let i = 0; i < strideDists.length; i++) core.strides[i] = strideDists[i];
  const mCount = core.buildMatchTable(data.length, bpp, maxDepthBT4, maxChainHC3, strideDists.length, exLimit);
  return { core, mCount };
}

function runParseStatsOnly(core, start, end, litCost, distCost) {
  core.litCost.set(litCost);
  for (let l = 3; l <= 258; l++) core.lenFull[l] = litCost[LEN_TO_SYM[l]] + LEN_TO_EXTRA[l];
  for (let b = 0; b < 29; b++) core.bktCost[b] = litCost[257 + b] + LEN_EXTRA[b];
  let minD = 1e30;
  for (let ds = 0; ds < 30; ds++) {
    const v = distCost[ds] + DIST_EXTRA[ds];
    core.distFull[ds] = v;
    if (v < minD) minD = v;
  }
  core.distFull[30] = minD + 1e-4;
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
    // Basin 3 (B3-raw): exact raw literal entropy + balanced match/short-dist prior (crushes photo/f4 blocks!)
    for (let i = 0; i < 256; i++) litCost[i] = logRaw - Math.log2(rawCounts[i]);
    for (let i = 256; i < 286; i++) litCost[i] = 7.5;
    distCost.fill(6.0);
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

  const evalIter = (basin, doRle = true, rleBudget = 0) => {
    const { count, extraBits } = runParseStatsOnly(core, start, end, litCost, distCost);
    let dyn;
    if (doRle) {
      dyn = exactDynamicBlockInfo(core.litFreq, core.distFreq, extraBits, true, false);
    } else {
      dyn = exactDynamicBlockInfo(core.litFreq, core.distFreq, extraBits, false, false);
      if (rleBudget > 0 && dyn.totalBits < bestBits + rleBudget) {
        const dynR = exactDynamicBlockInfo(core.litFreq, core.distFreq, extraBits, true, false);
        if (dynR.totalBits < dyn.totalBits) dyn = dynR;
      }
    }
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

  const convergeFrom = (basin, initDyn, initLf, initDf, remIters, isWarm = false) => {
    accL.set(initLf);
    accD.set(initDf);
    const bBestLf = new Uint32Array(initLf);
    const bBestDf = new Uint32Array(initDf);
    let bBest = isWarm ? Infinity : initDyn.totalBits;
    let bBestDyn = initDyn;
    let lastDyn = initDyn;
    let stag = 0;
    let rng = (0x9e3779b9 ^ ((start + 1) * 2654435761) ^ (basin * 1013904223)) | 1;
    const nextF = () => {
      rng ^= rng << 13; rng ^= rng >>> 17; rng ^= rng << 5;
      return (rng >>> 0) / 4294967296;
    };
    const extraHuf = remIters >= 8 ? 1 : 0;
    const totalIt = remIters + extraHuf;
    const hufStart = Math.max(1, remIters - 2);
    let prevHufRef = null;
    for (let it = 0; it < totalIt; it++) {
      if (it < hufStart) {
        // Pure Zopfli smooth-entropy EMA (w=0.5, unused=lL) + post-descent deterministic perturbation on stagnation!
        const useJit = remIters >= 10 && it >= 6 && stag >= 2;
        const jit = useJit ? 0.06 : 0;
        if (useJit && stag === 2) {
          for (let i = 0; i < 286; i++) accL[i] = 0.5 * accL[i] + 0.5 * bBestLf[i];
          for (let i = 0; i < 30; i++) accD[i] = 0.5 * accD[i] + 0.5 * bBestDf[i];
        } else if (useJit && stag === 3) {
          for (let i = 0; i < 286; i++) if (nextF() < 0.03) accL[i] = bBestLf[(nextF() * 286) | 0];
          for (let i = 0; i < 30; i++) if (nextF() < 0.05) accD[i] = bBestDf[(nextF() * 30) | 0];
        }
        let tl = 1, td = 0;
        for (let i = 0; i < 286; i++) tl += accL[i];
        for (let i = 0; i < 30; i++) td += accD[i];
        const lL = Math.log2(tl), lD = Math.log2(Math.max(1, td));
        for (let i = 0; i < 286; i++) {
          let c = accL[i] > 0 ? lL - Math.log2(accL[i]) : lL;
          if (jit > 0) c *= (1 + (nextF() * 2 - 1) * jit);
          litCost[i] = c;
        }
        for (let i = 0; i < 30; i++) {
          let c = accD[i] > 0 ? lD - Math.log2(accD[i]) : lD;
          if (jit > 0) c *= (1 + (nextF() * 2 - 1) * jit);
          distCost[i] = c;
        }
      } else {
        // Pure zero-noise exact Huffman polish seeded from bBestDyn on first polish pass; exact fixed-point skip!
        const ref = it === hufStart ? bBestDyn : lastDyn;
        if (prevHufRef) {
          let same = true;
          for (let i = 0; i < 286; i++) if (ref.litLen[i] !== prevHufRef.litLen[i]) { same = false; break; }
          if (same) for (let i = 0; i < 30; i++) if (ref.distLen[i] !== prevHufRef.distLen[i]) { same = false; break; }
          if (same) break;
        }
        prevHufRef = ref;
        for (let i = 0; i < 286; i++) litCost[i] = ref.litLen[i] > 0 ? ref.litLen[i] : 15.5;
        for (let i = 0; i < 30; i++) distCost[i] = ref.distLen[i] > 0 ? ref.distLen[i] : 15.5;
      }
      // Run 4-way Zopfli RLE smoothing on final Huffman-polish passes, or lazily only when within 120 bits of bestBits!
      const doRle = it >= hufStart - 1;
      const rleBudget = (!doRle && end - start <= 250000 && !pureSmooth) ? 120 : 0;
      const { curBits, dyn } = evalIter(basin, doRle, rleBudget);
      lastDyn = dyn;
      const w = 0.5;
      for (let i = 0; i < 286; i++) accL[i] = (1 - w) * accL[i] + w * core.litFreq[i];
      for (let i = 0; i < 30; i++) accD[i] = (1 - w) * accD[i] + w * core.distFreq[i];
      if (curBits < bBest) {
        bBest = curBits; bBestDyn = dyn; stag = 0;
        bBestLf.set(core.litFreq); bBestDf.set(core.distFreq);
      } else {
        stag++;
        if (stag >= 2 && it >= hufStart) break;
      }
    }
    return bBest;
  };

  if (warm) {
    convergeFrom(warm.basin, warm.dyn, warm.lf, warm.df, iterations, true);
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
      const { curBits, dyn } = evalIter(b, iterations <= 1);
      probes.push({ b, curBits, dyn, lf: new Uint32Array(core.litFreq), df: new Uint32Array(core.distFreq) });
    }
    probes.sort((a, b) => a.curBits - b.curBits);
    const rem = Math.max(0, iterations - 1);
    if (rem > 0) {
      convergeFrom(probes[0].b, probes[0].dyn, probes[0].lf, probes[0].df, rem);
      if (probes.length >= 2 && rem >= 8 && (end - start) <= 700000 && probes[1].curBits <= probes[0].curBits * 1.035) {
        convergeFrom(probes[1].b, probes[1].dyn, probes[1].lf, probes[1].df, Math.min(6, Math.floor(rem * 0.45)));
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

function findOptimalBlockSplits(data, tokens, rowLen, filterChoices, extraByteCuts = null, bpp = 1, allowExactDp = true, splitGrid = 64, splitKCap = 96, exactDpMaxM = 80000, exactDpAllBpp = false) {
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

  const targetSegs = Math.min(splitGrid, Math.max(20, Math.floor(m / 300)));
  const step = Math.floor(m / targetSegs);
  for (let k = 1; k < targetSegs; k++) {
    let idx = k * step;
    while (idx < m && tokens.tokDist[idx] <= 4 && tokens.tokLen[idx] === 258) idx++;
    if (idx > 0 && idx < m) candSet.add(idx);
  }

  // Multi-scale BOTH lit/len AND dist L1 divergence!
  const hL = new Uint32Array(286), hR = new Uint32Array(286);
  const dL = new Uint32Array(30), dR = new Uint32Array(30);
  for (const frac of [12, 28]) {
    const win = Math.max(120, Math.floor(m / frac));
    if (m <= win * 2.5) continue;
    const strideS = Math.max(48, Math.floor(win / 3));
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
      if (picked.length >= 10) break;
      if (picked.every((p) => Math.abs(p - sc.c) >= Math.floor(win * 0.45))) {
        picked.push(sc.c);
        candSet.add(sc.c);
      }
    }
  }

  // Merge candidates: preserve pinned filter transitions (down to 32 tokens!), thin unpinned cleanly!
  const rawCands = [...candSet].sort((a, b) => a - b);
  const minGap = Math.max(64, Math.floor(m / splitKCap));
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

  const useExactDp = allowExactDp && (exactDpAllBpp || bpp > 1) && m <= exactDpMaxM;
  const fastRow = useExactDp ? new Float64Array(K) : null;
  for (let j = 1; j <= K; j++) {
    const lfJ = prefLit[j], dfJ = prefDist[j], exJ = prefExtra[j], cJ = cands[j];
    if (useExactDp) {
      let minFast = 1e30;
      for (let i = 0; i < j; i++) {
        const exDiff = exJ - prefExtra[i];
        if (dp[i] + exDiff + (cJ - cands[i]) + 17 >= minFast + 90) { fastRow[i] = 1e30; continue; }
        const lfI = prefLit[i], dfI = prefDist[i];
        for (let s = 0; s < 286; s++) tmpLit[s] = lfJ[s] - lfI[s];
        for (let s = 0; s < 30; s++) tmpDist[s] = dfJ[s] - dfI[s];
        const fc = dp[i] + fastDynamicBlockBits(tmpLit, tmpDist, exDiff);
        fastRow[i] = fc;
        if (fc < minFast) minFast = fc;
      }
      const cutoff = minFast + 120;
      for (let i = 0; i < j; i++) {
        if (fastRow[i] > cutoff) continue;
        const exDiff = exJ - prefExtra[i];
        const lfI = prefLit[i], dfI = prefDist[i];
        for (let s = 0; s < 286; s++) tmpLit[s] = lfJ[s] - lfI[s];
        for (let s = 0; s < 30; s++) tmpDist[s] = dfJ[s] - dfI[s];
        const dyn = exactDynamicBlockBitsOnly(tmpLit, tmpDist, exDiff);
        const fix = fixedBlockBits(tmpLit, tmpDist, exDiff);
        const cost = dp[i] + (dyn < fix ? dyn : fix);
        if (cost < dp[j]) { dp[j] = cost; parent[j] = i; }
      }
    } else {
      for (let i = 0; i < j; i++) {
        const exDiff = exJ - prefExtra[i];
        if (dp[i] + exDiff + (cJ - cands[i]) + 17 >= dp[j]) continue;
        const lfI = prefLit[i], dfI = prefDist[i];
        for (let s = 0; s < 286; s++) tmpLit[s] = lfJ[s] - lfI[s];
        for (let s = 0; s < 30; s++) tmpDist[s] = dfJ[s] - dfI[s];
        const cost = dp[i] + fastDynamicBlockBits(tmpLit, tmpDist, exDiff);
        if (cost < dp[j]) { dp[j] = cost; parent[j] = i; }
      }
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

  for (let bi = 0; bi < tokSplits.length - 1 && tokSplits.length < 36; ) {
    const a = tokSplits[bi], b = tokSplits[bi + 1];
    if (b - a >= (allowExactDp ? 650 : 1400)) {
      lfR.fill(0); dfR.fill(0);
      let exR = addRange(lfR, dfR, a, b, 1);
      const baseC = fastDynamicBlockBits(lfR, dfR, exR);
      lfL.fill(0); dfL.fill(0);
      let exL = 0, prevP = a;
      let bestP = -1, bestC = baseC - (allowExactDp ? 16 : 32);
      const grid = 11;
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

  // O(stepSz) INCREMENTAL boundary slide polish using exact RLE-smoothed Huffman cost!
  const exactSlideBits = (lf, df, ex) => {
    lf[256] = 1;
    const dyn = exactDynamicBlockBitsOnly(lf, df, ex);
    const fix = fixedBlockBits(lf, df, ex);
    return dyn < fix ? dyn : fix;
  };
  const slidePasses = m <= 80000 ? 2 : 1;
  for (let sp = 0; sp < slidePasses; sp++) {
    let anyMoved = false;
    for (let bi = 1; bi < tokSplits.length - 1; bi++) {
      const blkA = tokSplits[bi - 1], blkB = tokSplits[bi + 1];
      const loLim = blkA + 24, hiLim = blkB - 24;
      if (loLim >= hiLim) continue;
      let curC = tokSplits[bi];
      lfL.fill(0); dfL.fill(0); lfR.fill(0); dfR.fill(0);
      let exL = addRange(lfL, dfL, blkA, curC, 1);
      let exR = addRange(lfR, dfR, curC, blkB, 1);
      let bestBits = fastDynamicBlockBits(lfL, dfL, exL) + fastDynamicBlockBits(lfR, dfR, exR);
      let usingExact = false;

      const slideSteps = m > 120000 ? [1024, 256, 64, 16, 4] : [256, 64, 16, 4, 1];
      const exactThr = m > 120000 ? 0 : 4;
      for (const stepSz of slideSteps) {
        const evalFn = stepSz <= exactThr ? exactSlideBits : fastDynamicBlockBits;
        if (stepSz <= exactThr && !usingExact) {
          usingExact = true;
          bestBits = exactSlideBits(lfL, dfL, exL) + exactSlideBits(lfR, dfR, exR);
        }
        let moved = true, guard = 0;
        while (moved && guard++ < 3) {
          moved = false;
          if (curC + stepSz <= hiLim) {
            const dex = addRange(lfL, dfL, curC, curC + stepSz, 1);
            addRange(lfR, dfR, curC, curC + stepSz, -1);
            const b = evalFn(lfL, dfL, exL + dex) + evalFn(lfR, dfR, exR - dex);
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
            const b = evalFn(lfL, dfL, exL - dex) + evalFn(lfR, dfR, exR + dex);
            if (b < bestBits) {
              bestBits = b; exL -= dex; exR += dex; curC -= stepSz; moved = true;
              continue;
            }
            addRange(lfR, dfR, curC - stepSz, curC, -1);
            addRange(lfL, dfL, curC - stepSz, curC, 1);
          }
        }
      }
      if (curC !== tokSplits[bi]) anyMoved = true;
      tokSplits[bi] = curC;
    }
    if (!anyMoved) break;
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
    const hdr = ensureHdr(info);
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(2, 2);
    bw.writeBits(info.numLit - 257, 5);
    bw.writeBits(info.numDist - 1, 5);
    bw.writeBits(hdr.numCL - 4, 4);
    for (let i = 0; i < hdr.numCL; i++) bw.writeBits(hdr.clLen[CL_ORDER[i]], 3);
    const clCodes = buildCanonicalCodes(hdr.clLen, 19);
    const { syms, extras } = hdr.enc;
    for (let i = 0; i < syms.length; i++) {
      const s = syms[i];
      bw.writeBits(clCodes[s], hdr.clLen[s]);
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
      if (fastComb <= combBits + 240) {
        const exComb = exactDynamicBlockBitsOnly(lf, df, ex);
        if (exComb <= combBits + 48) tryMerge = true;
      }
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
  let onlyFix0 = false, onlyFix4 = false, f4Cnt = 0, rCnt = 0;
  if (filterChoices) {
    const r0 = Math.floor(sB / rowLen);
    const r1 = Math.min(filterChoices.length - 1, Math.floor((eB - 1) / rowLen));
    onlyFix0 = true;
    onlyFix4 = true;
    rCnt = r1 - r0 + 1;
    for (let y = r0; y <= r1; y++) {
      const ft = filterChoices[y];
      if (ft !== 0) onlyFix0 = false;
      if (ft !== 4) onlyFix4 = false;
      else f4Cnt++;
    }
  }
  if (onlyFix4 && eB - sB >= 60000) return [0];
  if (onlyFix0) return isSmall ? [1, 2] : [1];
  if (isSmall) return [0, 1, 3];
  if (eB - sB >= 60000) return f4Cnt * 2 >= rCnt ? [0, 3] : [1, 3];
  return [1];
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
  paletteOpt = null,
  exLimit = 6,
  splitGrid = 64,
  splitKCap = 96,
  exactDpMaxM = 80000,
  exactDpAllBpp = false,
  maxRePasses = 1,
} = {}) {
  const isSmall = data.length <= 1200000;
  const pureSmooth = false;
  const { core } = loadMatchTableWasm(data, rowLen, bpp, maxDepthBT4, maxChainHC3, exLimit);
  // Always use Basin 1 for Pass-1 global tokenization (preserves crisp structural splits on mixed photo+UI scenes!)
  const single = iterateOptimalBlock(core, data, 0, data.length, globalIters, [1], null, pureSmooth);

  let bestBlocks = [single];
  let bestTotalBits = single.bits;

  if (single.tokens && single.tokens.tokLen.length >= 240) {
    const compactSmall = isSmall && single.tokens.tokLen.length <= 35000;
    const blockCache = new Map();
    const evalCachedPass = (splits, prevBlocks, passIdx) => {
      const blocks = [];
      for (let b = 0; b < splits.length - 1; b++) {
        const sB = splits[b], eB = splits[b + 1];
        const key = `${sB}:${eB}`;
        const hit = blockCache.get(key);
        if (hit) {
          blocks.push(hit);
          continue;
        }
        let donor = null, bestOvl = 0;
        if (prevBlocks) {
          for (const pb of prevBlocks) {
            const ovl = Math.min(eB, pb.end) - Math.max(sB, pb.start);
            if (ovl > bestOvl && pb.warm) { bestOvl = ovl; donor = pb; }
          }
        }
        const useWarm = passIdx >= 1 && donor && bestOvl >= (eB - sB) * 0.40;
        const bList = blockBasinsFor(sB, eB, rowLen, filterChoices, compactSmall);
        const iters = passIdx === 0
          ? blockIters
          : (useWarm ? (compactSmall ? 6 : 3) : Math.max(4, Math.min(8, Math.floor(blockIters * 0.55))));
        const blk = iterateOptimalBlock(core, data, sB, eB, iters, bList, useWarm ? donor.warm : null, pureSmooth);
        blockCache.set(key, blk);
        blocks.push(blk);
      }
      const merged = mergeAdjacentBlocks(core, data, blocks, compactSmall ? 4 : 2, pureSmooth);
      for (const mb of merged.blocks) {
        const mk = `${mb.start}:${mb.end}`;
        const prev = blockCache.get(mk);
        if (!prev || mb.bits < prev.bits) blockCache.set(mk, mb);
      }
      return merged;
    };

    const splits1 = findOptimalBlockSplits(data, single.tokens, rowLen, filterChoices, structuralCuts, bpp, isSmall, splitGrid, splitKCap, exactDpMaxM, exactDpAllBpp);
    if (splits1.length > 2) {
      const m1 = evalCachedPass(splits1, null, 0);
      if (m1.totalBits < bestTotalBits) {
        bestTotalBits = m1.totalBits;
        bestBlocks = m1.blocks;
      }

      if (twoPassSplit && m1.blocks.length >= 2) {
        let curBestM = m1;
        for (let rp = 1; rp <= maxRePasses; rp++) {
          const combinedToks = concatBlockTokens(curBestM.blocks);
          if (!combinedToks) break;
          const prevCuts = curBestM.blocks.slice(1).map((b) => b.start);
          const unionExtra = structuralCuts ? [...structuralCuts, ...prevCuts] : prevCuts;
          const nextSplits = findOptimalBlockSplits(data, combinedToks, rowLen, filterChoices, unionExtra, bpp, true, splitGrid, splitKCap, exactDpMaxM, exactDpAllBpp);
          const prevKeys = new Set(curBestM.blocks.map((b) => `${b.start}:${b.end}`));
          let changed = nextSplits.length - 1 !== curBestM.blocks.length;
          if (!changed) {
            for (let b = 0; b < nextSplits.length - 1; b++) {
              if (!prevKeys.has(`${nextSplits[b]}:${nextSplits[b + 1]}`)) { changed = true; break; }
            }
          }
          if (!changed || nextSplits.length <= 2) break;
          const mNext = evalCachedPass(nextSplits, curBestM.blocks, rp);
          if (mNext.totalBits < bestTotalBits) {
            bestTotalBits = mNext.totalBits;
            bestBlocks = mNext.blocks;
            curBestM = mNext;
          } else break;
        }
      }
    }
  }

  // Apply Full Kraft-Preserving RLE Repair + 0-Hole Bridging ONCE on each final dynamic block,
  // followed by a 1-pass exact-Huffman re-parse check (strictly non-regressing)!
  const repLitCost = new Float32Array(286);
  const repDistCost = new Float32Array(30);
  for (let i = 0; i < bestBlocks.length; i++) {
    const blk = bestBlocks[i];
    if (blk.mode === 'dynamic' && blk.info && blk.warm) {
      const lf = blk.warm.lf, df = blk.warm.df;
      for (const thr of [2, 3, 6, 8, 12, 16, 24]) {
        const lc = optimizeHuffmanForRle(lf, 286, SMOOTH_LIT, thr);
        SMOOTH_LIT[256] = 1;
        const dc = optimizeHuffmanForRle(df, 30, SMOOTH_DIST, thr);
        if (lc && dc) {
          const b1 = evalDynamicBitsForFreqs(SMOOTH_LIT, SMOOTH_DIST, lf, df, blk.extra);
          if (b1 < blk.bits) {
            const infoN = buildDynamicInfoForFreqs(SMOOTH_LIT, SMOOTH_DIST, lf, df, blk.extra);
            if (infoN && infoN.totalBits < blk.bits) { bestTotalBits -= (blk.bits - infoN.totalBits); blk.info = infoN; blk.bits = infoN.totalBits; }
          }
        }
        if (lc) {
          const b2 = evalDynamicBitsForFreqs(SMOOTH_LIT, df, lf, df, blk.extra);
          if (b2 < blk.bits) {
            const infoN = buildDynamicInfoForFreqs(SMOOTH_LIT, df, lf, df, blk.extra);
            if (infoN && infoN.totalBits < blk.bits) { bestTotalBits -= (blk.bits - infoN.totalBits); blk.info = infoN; blk.bits = infoN.totalBits; }
          }
        }
        if (dc) {
          const b3 = evalDynamicBitsForFreqs(lf, SMOOTH_DIST, lf, df, blk.extra);
          if (b3 < blk.bits) {
            const infoN = buildDynamicInfoForFreqs(lf, SMOOTH_DIST, lf, df, blk.extra);
            if (infoN && infoN.totalBits < blk.bits) { bestTotalBits -= (blk.bits - infoN.totalBits); blk.info = infoN; blk.bits = infoN.totalBits; }
          }
        }
      }
      let bestInfo = kraftRepairDynamic(blk.info, lf, df, blk.extra);
      if (bestInfo.totalBits < blk.bits) {
        const gain = blk.bits - bestInfo.totalBits;
        bestTotalBits -= gain;
        blk.info = bestInfo;
        blk.bits = bestInfo.totalBits;
        // 1-pass re-parse ONLY when Kraft repair achieved meaningful gain
        if (gain >= 8) {
          for (let s = 0; s < 286; s++) repLitCost[s] = blk.info.litLen[s] > 0 ? blk.info.litLen[s] : 15.5;
          for (let s = 0; s < 30; s++) repDistCost[s] = blk.info.distLen[s] > 0 ? blk.info.distLen[s] : 15.5;
          const { count, extraBits } = runParseStatsOnly(core, blk.start, blk.end, repLitCost, repDistCost);
          const dyn2 = exactDynamicBlockInfo(core.litFreq, core.distFreq, extraBits, true, false);
          const rep2 = dyn2.totalBits < blk.bits + 24 ? kraftRepairDynamic(dyn2, core.litFreq, core.distFreq, extraBits) : dyn2;
          if (rep2.totalBits < blk.bits) {
            bestTotalBits -= (blk.bits - rep2.totalBits);
            blk.info = rep2;
            blk.bits = rep2.totalBits;
            blk.tokens = extractTokensFromBack(core, blk.start, blk.end, count);
          }
        }
      }
    }
  }

  // Exact Post-Parse Block-Header Palette Permutation (0 data bits changed, 100% lossless!)
  // Valid whenever every row is Filter-0 or exact-zero-Up Filter-2: permuting non-reserved palette slots
  // aligns identical Huffman code lengths across all blocks for tighter RLE-16 dynamic headers!
  let writeData = data;
  if (paletteOpt && paletteOpt.canPermute && paletteOpt.nColors >= 4) {
    const K = paletteOpt.nColors;
    const minMov = Math.max(1, paletteOpt.trnsLen || 0);
    const hasF2 = Boolean(paletteOpt.hasFilter2);
    const movable = [];
    for (let c = minMov; c < K; c++) if (!hasF2 || c !== 2) movable.push(c);
    const dynBlocks = bestBlocks.filter((b) => b.mode === 'dynamic' && b.info);
    if (movable.length >= 3 && dynBlocks.length >= 1) {
      const perm = Array.from({ length: K }, (_, i) => i);
      const tmpLit = new Uint8Array(286);
      const blkClCosts = dynBlocks.map((b) => {
        encodeCodeLengthsBits(b.info.litLen, b.info.numLit, b.info.distLen, b.info.numDist);
        const cc = new Float64Array(19);
        for (let s = 0; s < 19; s++) cc[s] = CL_LEN_BEST[s] > 0 ? CL_LEN_BEST[s] : 8.5;
        return cc;
      });
      const evalPermFast = (p) => {
        let tot = 0;
        for (let bi = 0; bi < dynBlocks.length; bi++) {
          const info = dynBlocks[bi].info;
          tmpLit.set(info.litLen);
          for (let c = 0; c < K; c++) tmpLit[c] = info.litLen[p[c]];
          tot += encodeCodeLengthsBitsFast(tmpLit, info.numLit, info.distLen, info.numDist, blkClCosts[bi]);
        }
        return tot;
      };
      const evalPerm = (p) => {
        let tot = 0;
        for (let bi = 0; bi < dynBlocks.length; bi++) {
          const info = dynBlocks[bi].info;
          tmpLit.set(info.litLen);
          for (let c = 0; c < K; c++) tmpLit[c] = info.litLen[p[c]];
          tot += encodeCodeLengthsBits(tmpLit, info.numLit, info.distLen, info.numDist);
        }
        return tot;
      };
      const baseH = evalPerm(perm);
      let bestH = baseH;
      const bestP = perm.slice();
      // Seed 1: lexicographic sort of movable colors by their per-block Huffman code lengths!
      const sortedMov = [...movable].sort((a, b) => {
        for (let bi = 0; bi < dynBlocks.length; bi++) {
          const d = dynBlocks[bi].info.litLen[a] - dynBlocks[bi].info.litLen[b];
          if (d !== 0) return d;
        }
        return a - b;
      });
      for (let i = 0; i < movable.length; i++) perm[movable[i]] = sortedMov[i];
      const hS = evalPerm(perm);
      if (hS < bestH) { bestH = hS; for (let i = 0; i < K; i++) bestP[i] = perm[i]; }
      else for (let i = 0; i < K; i++) perm[i] = bestP[i];
      // 2-opt swap search on movable slots (O(1) RLE-adjacency pre-filter skips 90%+ useless swaps!)
      for (let pass = 0; pass < 2; pass++) {
        let imp = false;
        for (let a = 0; a < movable.length; a++) {
          for (let b = a + 1; b < movable.length; b++) {
            const ia = movable[a], ib = movable[b];
            const pa = perm[ia], pb = perm[ib];
            let same = true, hasAdj = false;
            for (let bi = 0; bi < dynBlocks.length; bi++) {
              const ll = dynBlocks[bi].info.litLen;
              const la = ll[pa], lb = ll[pb];
              if (la !== lb) {
                same = false;
                if ((ia > 0 && ll[perm[ia - 1]] === lb) || (ia + 1 < K && ll[perm[ia + 1]] === lb) ||
                    (ib > 0 && ll[perm[ib - 1]] === la) || (ib + 1 < K && ll[perm[ib + 1]] === la)) hasAdj = true;
              }
            }
            if (same || !hasAdj) continue;
            perm[ia] = pb; perm[ib] = pa;
            const hf = evalPermFast(perm);
            if (hf < bestH + 8) {
              const h = evalPerm(perm);
              if (h < bestH) { bestH = h; imp = true; continue; }
            }
            perm[ia] = pa; perm[ib] = pb;
          }
        }
        if (!imp) break;
      }
      if (bestH < baseH) {
        // Apply permutation: newIdx i holds old color perm[i]; inv[old] = newIdx
        const inv = new Uint8Array(256);
        for (let i = 0; i < 256; i++) inv[i] = i;
        for (let i = 0; i < K; i++) inv[perm[i]] = i;
        const newPlte = new Uint8Array(paletteOpt.plte.length);
        for (let i = 0; i < K; i++) {
          const old = perm[i];
          newPlte[i * 3] = paletteOpt.plte[old * 3];
          newPlte[i * 3 + 1] = paletteOpt.plte[old * 3 + 1];
          newPlte[i * 3 + 2] = paletteOpt.plte[old * 3 + 2];
        }
        paletteOpt.outPlte = newPlte;
        const remapped = new Uint8Array(data.length);
        for (let y = 0; y < filterChoices.length; y++) {
          const off = y * rowLen;
          const ft = data[off];
          remapped[off] = ft;
          if (ft === 0) {
            for (let x = 1; x < rowLen; x++) remapped[off + x] = inv[data[off + x]];
          }
          // ft === 2 rows are guaranteed all-0x00, already 0 in remapped!
        }
        writeData = remapped;
        paletteOpt.outRaw = remapped;
        for (let bi = 0; bi < dynBlocks.length; bi++) {
          const blk = dynBlocks[bi];
          const oldHdr = ensureHdr(blk.info);
          const oldLen = blk.info.litLen;
          const newLen = new Uint8Array(oldLen);
          for (let i = 0; i < K; i++) newLen[i] = oldLen[perm[i]];
          const newHdr = encodeCodeLengthsOptimal(newLen, blk.info.numLit, blk.info.distLen, blk.info.numDist);
          const diff = oldHdr.bits - newHdr.bits;
          blk.info = { ...blk.info, litLen: newLen, hdr: newHdr, totalBits: blk.info.totalBits - diff };
          blk.bits -= diff;
          bestTotalBits -= diff;
          if (blk.warm) {
            const newLf = new Uint32Array(blk.warm.lf);
            for (let i = 0; i < K; i++) newLf[i] = blk.warm.lf[perm[i]];
            const repP = kraftRepairDynamic(blk.info, newLf, blk.warm.df, blk.extra);
            if (repP.totalBits < blk.bits) {
              bestTotalBits -= (blk.bits - repP.totalBits);
              blk.info = repP;
              blk.bits = repP.totalBits;
            }
          }
        }
      }
    }
  }

  const bw = new BitWriter(Math.ceil(bestTotalBits / 8) + 64);
  for (let i = 0; i < bestBlocks.length; i++) {
    writeBlock(bw, writeData, bestBlocks[i], i === bestBlocks.length - 1);
  }
  return bw.finish();
}
