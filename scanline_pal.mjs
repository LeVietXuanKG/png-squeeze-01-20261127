// General Scanline-Aware Palette Encoders for flat-colour screenshots (<= 96 opaque colours):
// 1. plte-odb4: Single-Parity Overlapped-DB4 Color-Invariant 4x + Free Chain-0 Secondary DB4 + Plain-f0 Hybrid
// 2. plte-eul2: Exact 0-Miss Directed Eulerian 2x (step=2) + f0Edge + Pair-Locked Zero-Up (p0 / p1 / eq1)
import { deflateSync } from 'node:zlib';

// Precompute all 16 cyclic binary De Bruijn B(2,4) sequences starting with 0000
const ALL_DB4 = (() => {
  const res = [];
  const seq = [0, 0, 0, 0];
  const used = new Uint8Array(16);
  used[0] = 1;
  function dfs() {
    if (seq.length === 16) {
      const w13 = (seq[13] << 3) | (seq[14] << 2) | (seq[15] << 1);
      const w14 = (seq[14] << 3) | (seq[15] << 2);
      const w15 = (seq[15] << 3);
      if (!used[w13] && !used[w14] && !used[w15] && w13 !== w14 && w14 !== w15 && w13 !== w15) {
        res.push(Uint8Array.from(seq));
      }
      return;
    }
    const prev3 = ((seq[seq.length - 3] << 2) | (seq[seq.length - 2] << 1) | seq[seq.length - 1]) & 7;
    for (let bit = 0; bit <= 1; bit++) {
      const w = (prev3 << 1) | bit;
      if (!used[w]) {
        used[w] = 1;
        seq.push(bit);
        dfs();
        seq.pop();
        used[w] = 0;
      }
    }
  }
  dfs();
  return res;
})();

const DB4_TABLES = ALL_DB4.map((db4) => {
  const pos = new Int8Array(16).fill(-1);
  const pos2 = new Int8Array(4).fill(-1);
  const pos3 = new Int8Array(8).fill(-1);
  for (let p = 0; p < 16; p++) {
    pos[(db4[p] << 3) | (db4[(p + 1) & 15] << 2) | (db4[(p + 2) & 15] << 1) | db4[(p + 3) & 15]] = p;
    const q2 = (db4[p] << 1) | db4[(p + 1) & 15];
    if (pos2[q2] < 0) pos2[q2] = p;
    const q3 = (db4[p] << 2) | (db4[(p + 1) & 15] << 1) | db4[(p + 2) & 15];
    if (pos3[q3] < 0) pos3[q3] = p;
  }
  return { db4, pos, pos2, pos3 };
});

function buildExactEulerianWalk(edges, requiredNodes, preferredStart, U, edgeWeight) {
  const S = -1;
  const adj = new Map();
  const outDeg = new Map();
  const inDeg = new Map();
  const nodes = new Set();
  const addEdge = (u, v) => {
    nodes.add(u);
    nodes.add(v);
    let list = adj.get(u);
    if (!list) { list = []; adj.set(u, list); }
    list.push(v);
    outDeg.set(u, (outDeg.get(u) || 0) + 1);
    inDeg.set(v, (inDeg.get(v) || 0) + 1);
  };
  for (let i = 0; i < edges.length; i++) addEdge(edges[i][0], edges[i][1]);
  for (const u of [...nodes]) {
    const diff = (outDeg.get(u) || 0) - (inDeg.get(u) || 0);
    if (diff > 0) for (let k = 0; k < diff; k++) addEdge(S, u);
    else if (diff < 0) for (let k = 0; k < -diff; k++) addEdge(u, S);
  }
  if (edgeWeight) {
    for (const [u, list] of adj.entries()) {
      if (u === S) continue;
      list.sort((a, b) => ((edgeWeight.get(u * U + b) || 0) - (edgeWeight.get(u * U + a) || 0)) || (a - b));
    }
  }
  const ptr = new Map();
  for (const u of nodes) ptr.set(u, 0);
  const trails = [];
  const startOrder = [];
  if (adj.has(S)) startOrder.push(S);
  if (adj.has(preferredStart)) startOrder.push(preferredStart);
  for (const u of nodes) if (u !== S && u !== preferredStart) startOrder.push(u);

  for (const start of startOrder) {
    const list = adj.get(start);
    if (!list || ptr.get(start) >= list.length) continue;
    const stV = [start];
    const cycV = [];
    while (stV.length) {
      const u = stV[stV.length - 1];
      const el = adj.get(u);
      const p = ptr.get(u) || 0;
      if (el && p < el.length) {
        ptr.set(u, p + 1);
        stV.push(el[p]);
      } else {
        cycV.push(stV.pop());
      }
    }
    cycV.reverse();
    if (start === S) {
      let cur = [];
      for (let i = 0; i < cycV.length; i++) {
        const v = cycV[i];
        if (v === S) {
          if (cur.length >= 2) trails.push(cur);
          cur = [];
        } else {
          cur.push(v);
        }
      }
      if (cur.length >= 2) trails.push(cur);
    } else if (cycV.length >= 2) {
      trails.push(cycV);
    }
  }
  const tW = edgeWeight ? (tr) => { let s = 0; for (let i = 0; i + 1 < tr.length; i++) s += (edgeWeight.get(tr[i] * U + tr[i + 1]) || 0); return s; } : null;
  trails.sort((a, b) => {
    const sa = (a[0] === preferredStart && a[1] === preferredStart) ? 2 : (a[0] === preferredStart ? 1 : 0);
    const sb = (b[0] === preferredStart && b[1] === preferredStart) ? 2 : (b[0] === preferredStart ? 1 : 0);
    if (sa !== sb) return sb - sa;
    return tW ? (tW(b) - tW(a)) : 0;
  });
  const walk = [];
  for (let i = 0; i < trails.length; i++) {
    const tr = trails[i];
    if (walk.length > 0 && walk[walk.length - 1] === tr[0]) {
      for (let j = 1; j < tr.length; j++) walk.push(tr[j]);
    } else {
      for (let j = 0; j < tr.length; j++) walk.push(tr[j]);
    }
  }
  const present = new Uint8Array(U);
  for (let i = 0; i < walk.length; i++) present[walk[i]] = 1;
  for (let i = 0; i < requiredNodes.length; i++) {
    const u = requiredNodes[i];
    if (!present[u]) { walk.push(u); present[u] = 1; }
  }
  return walk;
}

function buildPlteFromTape(tape, P, colors) {
  const plte = new Uint8Array(P * 3);
  for (let p = 0; p < P; p++) {
    const rgb = colors[tape[p]].rgba;
    plte[p * 3] = rgb[0];
    plte[p * 3 + 1] = rgb[1];
    plte[p * 3 + 2] = rgb[2];
  }
  return plte;
}

function encodeRawFromIdx(idxBuf, rowType, w, h) {
  const rowLen = w + 1;
  const raw = new Uint8Array(h * rowLen);
  const choices = new Uint8Array(h);
  for (let r = 0; r < h; r++) {
    const dst = r * rowLen;
    const cur = r * w;
    const prev = (r - 1) * w;
    const rt = rowType[r];
    if (rt === 2) {
      raw[dst] = 2;
      choices[r] = 2;
    } else if (rt === 1) {
      raw[dst] = 2;
      choices[r] = 2;
      for (let x = 0; x < w; x++) raw[dst + 1 + x] = (idxBuf[cur + x] - idxBuf[prev + x]) & 0xff;
    } else if (rt === 3) {
      raw[dst] = 0;
      choices[r] = 0;
      for (let x = 0; x < w; x++) raw[dst + 1 + x] = idxBuf[cur + x];
    } else {
      raw[dst] = 1;
      choices[r] = 1;
      raw[dst + 1] = idxBuf[cur];
      for (let x = 1; x < w; x++) raw[dst + 1 + x] = (idxBuf[cur + x] - idxBuf[cur + x - 1]) & 0xff;
    }
  }
  return { raw, choices, rowLen };
}

function buildOdb4Candidate(grid, colors, w, h, U, edgeColor, distinctRows, runLen, dTrans, cFreq) {
  const D = distinctRows.length;
  if (D < 16) return null;

  // Detect primary text background & foreground pairs across 4-row high-transition distinct bands
  const bgFgScore = new Float64Array(U * U);
  for (let d = 0; d + 4 <= D; d++) {
    if (dTrans[d] < 12) continue;
    const r0 = distinctRows[d] * w;
    const r1 = distinctRows[d + 1] * w;
    const r2 = distinctRows[d + 2] * w;
    const r3 = distinctRows[d + 3] * w;
    for (let x = 0; x < w; x++) {
      const a = grid[r0 + x], b = grid[r1 + x], c = grid[r2 + x], e = grid[r3 + x];
      if (a === b && b === c && c === e) continue;
      let c2 = -1, ok = true;
      if (b !== a) { c2 = b; }
      if (c !== a) { if (c2 < 0) c2 = c; else if (c !== c2) ok = false; }
      if (e !== a) { if (c2 < 0) c2 = e; else if (e !== c2) ok = false; }
      if (ok && c2 >= 0) {
        const bg = cFreq[a] >= cFreq[c2] ? a : c2;
        const fg = bg === a ? c2 : a;
        bgFgScore[bg * U + fg]++;
      }
    }
  }

  const bgTotals = new Float64Array(U);
  for (let b = 0; b < U; b++) {
    let s = 0;
    for (let f = 0; f < U; f++) s += bgFgScore[b * U + f];
    bgTotals[b] = s;
  }
  let bestBg = 0;
  for (let b = 1; b < U; b++) if (bgTotals[b] > bgTotals[bestBg]) bestBg = b;
  if (bgTotals[bestBg] < 1500) return null;

  const fgsForBg = [];
  for (let f = 0; f < U; f++) {
    if (bgFgScore[bestBg * U + f] >= 50) fgsForBg.push({ fg: f, sc: bgFgScore[bestBg * U + f] });
  }
  if (fgsForBg.length === 0) return null;
  fgsForBg.sort((a, b) => b.sc - a.sc);
  const maxPrimaryFg = Math.min(7, fgsForBg.length, Math.floor((128 - 3) / 16));
  const fgList = fgsForBg.slice(0, maxPrimaryFg).map((x) => x.fg);

  const secPairs = [];
  for (let b = 0; b < U; b++) {
    if (b === bestBg) continue;
    for (let f = 0; f < U; f++) {
      if (bgFgScore[b * U + f] >= 100) secPairs.push({ bg: b, fg: f, sc: bgFgScore[b * U + f] });
    }
  }
  secPairs.sort((a, b) => b.sc - a.sc);

  const isDiv = new Uint8Array(D);
  for (let d = 0; d < D; d++) if (dTrans[d] <= 6 && runLen[d] >= 2) isDiv[d] = 1;
  const distFromDiv = new Int32Array(D);
  let lastDiv = -100;
  for (let d = 0; d < D; d++) {
    if (isDiv[d]) { distFromDiv[d] = 0; lastDiv = d; }
    else distFromDiv[d] = d - lastDiv;
  }

  // Test top B(2,4) De Bruijn cycle (#9) for fast, consistent 4x coverage
  const db4Pool = [9];
  let bestCand = null;
  let bestScore = 1e18;

  for (let pi = 0; pi < db4Pool.length; pi++) {
    const { db4, pos: DB4_POS, pos2: DB4_2POS, pos3: DB4_3POS } = DB4_TABLES[db4Pool[pi]];
    const chains = [[edgeColor, edgeColor, edgeColor, edgeColor], []];
    const db4Blocks = [];
    for (let t = 0; t < fgList.length; t++) {
      const fg = fgList[t];
      const off = chains[1].length;
      for (let k = 0; k < 16; k++) chains[1].push(db4[k] ? fg : bestBg);
      db4Blocks.push({ bg: bestBg, fg, chainId: 1, offset: off, baseIdx: off * 2 + 1 });
    }
    chains[1].push(bestBg, bestBg, bestBg);
    const c0Cap = chains[1].length;

    const has4 = (c) => {
      for (let ci = 0; ci < 2; ci++) {
        const ch = chains[ci];
        for (let i = 0; i + 3 < ch.length; i++) {
          if (ch[i] === c && ch[i + 1] === c && ch[i + 2] === c && ch[i + 3] === c) return true;
        }
      }
      return false;
    };

    // Reserve room at end of Chain 0 for unseen singleton colors
    for (let c = 0; c < U; c++) {
      if (cFreq[c] >= 400 && !has4(c) && chains[0].length + 4 <= c0Cap) {
        const ch = chains[0];
        let tail = 0;
        while (tail < 3 && tail < ch.length && ch[ch.length - 1 - tail] === c) tail++;
        for (let t = 0; t < 4 - tail; t++) ch.push(c);
      }
    }

    // Fill free even slots in Chain 0 with secondary (bg, fg) DB4 blocks at 0 B extra PLTE
    const byBg = new Map();
    for (let i = 0; i < Math.min(4, secPairs.length); i++) {
      const p = secPairs[i];
      let arr = byBg.get(p.bg);
      if (!arr) { arr = []; byBg.set(p.bg, arr); }
      arr.push(p.fg);
    }
    const unseenReserve = Math.min(U, 14);
    for (const [bg, fl] of byBg.entries()) {
      const ch = chains[0];
      let ov = 0;
      while (ov < 4 && ov < ch.length && ch[ch.length - 1 - ov] === bg) ov++;
      const maxFit = Math.floor((c0Cap - unseenReserve - (ch.length - ov) - 3) / 16);
      if (maxFit <= 0) continue;
      const take = Math.min(fl.length, maxFit);
      ch.length -= ov;
      for (let t = 0; t < take; t++) {
        const fg = fl[t];
        const off = ch.length;
        for (let k = 0; k < 16; k++) ch.push(db4[k] ? fg : bg);
        db4Blocks.push({ bg, fg, chainId: 0, offset: off, baseIdx: off * 2 });
      }
      ch.push(bg, bg, bg);
    }

    // Fill remaining free slots in Chain 0 with 4-runs of uncovered colors
    for (let c = 0; c < U; c++) {
      if (has4(c)) continue;
      const ch = chains[0];
      let tail = 0;
      while (tail < 3 && tail < ch.length && ch[ch.length - 1 - tail] === c) tail++;
      if (ch.length + (4 - tail) <= c0Cap - Math.min(U, 8)) {
        for (let t = 0; t < 4 - tail; t++) ch.push(c);
      }
    }

    // Ensure every single color in 0..U-1 appears at least once
    const seen = new Uint8Array(U);
    for (let ci = 0; ci < 2; ci++) for (let i = 0; i < chains[ci].length; i++) seen[chains[ci][i]] = 1;
    for (let c = 0; c < U; c++) {
      if (!seen[c]) {
        if (chains[0].length < 128) chains[0].push(c);
        else if (chains[1].length < 128) chains[1].push(c);
        else return bestCand;
        seen[c] = 1;
      }
    }

    const P = Math.max((chains[0].length - 1) * 2 + 1, (chains[1].length - 1) * 2 + 2);
    if (P > 256) continue;

    const tape = new Uint8Array(P);
    const valid = new Uint8Array(P);
    for (let k = 0; k < 2; k++) {
      for (let i = 0; i < chains[k].length; i++) {
        tape[i * 2 + k] = chains[k][i];
        valid[i * 2 + k] = 1;
      }
    }
    for (let p = 0; p < P; p++) if (!valid[p]) tape[p] = edgeColor;
    const chLim0 = chains[0].length * 2;
    const chLim1 = chains[1].length * 2 + 1;
    const nextSlot = (p) => {
      const np = p + 2;
      return np < ((p & 1) ? chLim1 : chLim0) ? np : -1;
    };

    const canonSlot = new Int16Array(U).fill(-1);
    canonSlot[edgeColor] = 0;
    if (db4Blocks.length > 0) canonSlot[bestBg] = db4Blocks[0].baseIdx;
    for (let p = 0; p < P; p++) {
      if (!valid[p] || canonSlot[tape[p]] >= 0) continue;
      const c = tape[p];
      const p1 = nextSlot(p);
      const p2 = p1 >= 0 ? nextSlot(p1) : -1;
      const p3 = p2 >= 0 ? nextSlot(p2) : -1;
      if (p3 >= 0 && tape[p1] === c && tape[p2] === c && tape[p3] === c) canonSlot[c] = p;
    }
    for (let p = 0; p < P; p++) if (valid[p] && canonSlot[tape[p]] < 0) canonSlot[tape[p]] = p;

    const db4ByPair = new Map();
    const db4ByBg = Array.from({ length: U }, () => []);
    const db4ByFg = Array.from({ length: U }, () => []);
    for (let i = 0; i < db4Blocks.length; i++) {
      const b = db4Blocks[i];
      db4ByPair.set(b.bg * U + b.fg, b);
      db4ByBg[b.bg].push(b);
      db4ByFg[b.fg].push(b);
    }
    const posOf = Array.from({ length: U }, () => []);
    for (let p = 0; p < P; p++) if (valid[p]) posOf[tape[p]].push(p);
    const has4Arr = new Uint8Array(U);
    for (let c = 0; c < U; c++) if (has4(c)) has4Arr[c] = 1;

    const genCache = new Map();
    const lookupGen = (c0, c1, c2, c3, m) => {
      const key = (((c0 * U + c1) * U + c2) * U + c3) * 5 + m;
      let hit = genCache.get(key);
      if (hit) return hit;
      const plist = posOf[c0];
      let bestP = plist[0], bestL = 1;
      for (let i = 0; i < plist.length; i++) {
        const p = plist[i];
        let cur = p, l = 1;
        while (l < m) {
          const np = nextSlot(cur);
          const want = l === 1 ? c1 : (l === 2 ? c2 : c3);
          if (np < 0 || tape[np] !== want) break;
          cur = np;
          l++;
        }
        if (l > bestL) {
          bestL = l;
          bestP = p;
          if (bestL === m) break;
        }
      }
      hit = { p: bestP, len: bestL };
      genCache.set(key, hit);
      return hit;
    };

    const dBandStats = (d, k) => {
      if (k === 1) return { miss: 0, db4Cols: 0 };
      let miss = 0, db4Cols = 0;
      const r0 = distinctRows[d] * w;
      const r1 = distinctRows[d + 1] * w;
      const r2 = k >= 3 ? distinctRows[d + 2] * w : 0;
      const r3 = k >= 4 ? distinctRows[d + 3] * w : 0;
      for (let x = 0; x < w; x++) {
        const s0 = grid[r0 + x];
        const s1 = grid[r1 + x];
        const s2 = k >= 3 ? grid[r2 + x] : s0;
        const s3 = k >= 4 ? grid[r3 + x] : s0;
        if (s0 === s1 && s2 === s0 && s3 === s0) {
          if (has4Arr[s0]) continue;
        } else {
          let c2 = -1, two = true;
          if (s1 !== s0) c2 = s1;
          if (k >= 3 && s2 !== s0) { if (c2 < 0) c2 = s2; else if (s2 !== c2) two = false; }
          if (k >= 4 && s3 !== s0) { if (c2 < 0) c2 = s3; else if (s3 !== c2) two = false; }
          if (two && c2 >= 0 && (db4ByPair.has(s0 * U + c2) || db4ByPair.has(c2 * U + s0))) db4Cols++;
        }
        let cur = lookupGen(s0, s1, k >= 3 ? s2 : 0, k >= 4 ? s3 : 0, k);
        if (cur.len === k) continue;
        let j = cur.len;
        while (j < k) {
          miss++;
          const a0 = j === 1 ? s1 : (j === 2 ? s2 : s3);
          const a1 = j + 1 < k ? (j + 1 === 2 ? s2 : s3) : 0;
          const a2 = j + 2 < k ? s3 : 0;
          cur = lookupGen(a0, a1, a2, 0, k - j);
          j += cur.len;
        }
      }
      return { miss, db4Cols };
    };

    const dp = new Float64Array(D + 1).fill(1e18);
    const parent = new Int32Array(D + 1);
    dp[0] = 0;
    for (let d = 0; d < D; d++) {
      const base = dp[d];
      for (let k = 1; k <= 4; k++) {
        if (d + k > D) break;
        const { miss, db4Cols } = dBandStats(d, k);
        let maxT = dTrans[d];
        for (let j = 1; j < k; j++) if (dTrans[d + j] > maxT) maxT = dTrans[d + j];
        let kc = k === 1
          ? (maxT === 0 ? 1.5 : (maxT <= 6 ? 4.5 + 0.35 * maxT : 12.0 + 0.28 * maxT))
          : (maxT <= 6 ? 8 + 0.35 * maxT : 20 + 0.22 * maxT);
        if (k === 4 && db4Cols >= 8 && miss === 0) {
          kc -= 12;
          if (distFromDiv[d] > 0 && (distFromDiv[d] - 1) % 4 === 0) kc -= 20;
        }
        if (k >= 2) {
          for (let j = 0; j < k - 1; j++) if (isDiv[d + j] && !isDiv[d + j + 1]) kc += 60;
        }
        const candCost = base + kc + 2.4 * miss;
        if (candCost < dp[d + k]) { dp[d + k] = candCost; parent[d + k] = k; }
      }
    }

    const dGroups = [];
    let k4Count = 0;
    for (let d = D; d > 0;) {
      const k = parent[d];
      if (k === 4) k4Count++;
      const g = [];
      for (let j = 0; j < k; j++) g.push(d - k + j);
      dGroups.push(g);
      d -= k;
    }
    if (k4Count < 4) continue;
    dGroups.reverse();

    const idxBuf = new Uint8Array(w * h);
    const rowType = new Uint8Array(h);
    const colKind = new Uint8Array(w);
    const colBlock = new Array(w);
    const colPat = new Uint8Array(w);
    const colSolidC = new Uint8Array(w);
    const nextBlk = new Array(w);
    const nextDist = new Int32Array(w);

    for (let gi = 0; gi < dGroups.length; gi++) {
      const dg = dGroups[gi];
      const m = dg.length;
      if (m === 1) {
        const y0 = distinctRows[dg[0]];
        const r0 = y0 * w;
        const rl = runLen[dg[0]];
        rowType[y0] = 3;
        let allEdge = true;
        let maxStepRun = Math.min(rl, 4);
        for (let x = 0; x < w; x++) {
          const c = grid[r0 + x];
          const cs = canonSlot[c];
          idxBuf[r0 + x] = cs;
          if (c !== edgeColor) allEdge = false;
          if (maxStepRun > 1) {
            let cur = cs, okT = 1;
            while (okT < maxStepRun) {
              const np = nextSlot(cur);
              if (np < 0 || tape[np] !== c) break;
              cur = np;
              okT++;
            }
            if (okT < maxStepRun) maxStepRun = okT;
          }
        }
        for (let t = 1; t < rl; t++) {
          if (allEdge) {
            idxBuf.set(idxBuf.subarray(r0, r0 + w), (y0 + t) * w);
            rowType[y0 + t] = 3;
          } else if (t < maxStepRun) {
            const dstR = (y0 + t) * w, prevR = (y0 + t - 1) * w;
            for (let x = 0; x < w; x++) idxBuf[dstR + x] = nextSlot(idxBuf[prevR + x]);
            rowType[y0 + t] = 1;
          } else {
            idxBuf.set(idxBuf.subarray(r0, r0 + w), (y0 + t) * w);
            rowType[y0 + t] = 2;
          }
        }
        continue;
      }

      const y0 = distinctRows[dg[0]];
      const y1 = distinctRows[dg[1]];
      const y2 = m >= 3 ? distinctRows[dg[2]] : 0;
      const y3 = m >= 4 ? distinctRows[dg[3]] : 0;
      const posTbl = m === 4 ? DB4_POS : (m === 3 ? DB4_3POS : DB4_2POS);
      const allOne = (1 << m) - 1;
      let db4Mix = 0;

      for (let x = 0; x < w; x++) {
        const a = grid[y0 * w + x];
        let allEq = true, c2 = -1, twoOk = true;
        for (let j = 1; j < m; j++) {
          const v = grid[distinctRows[dg[j]] * w + x];
          if (v !== a) {
            allEq = false;
            if (c2 < 0) c2 = v;
            else if (v !== c2) twoOk = false;
          }
        }
        if (allEq) {
          colKind[x] = 2;
          colSolidC[x] = a;
          colBlock[x] = null;
        } else if (twoOk && c2 >= 0) {
          const blk = db4ByPair.get(a * U + c2) || db4ByPair.get(c2 * U + a) || null;
          if (blk) {
            colKind[x] = 1;
            colBlock[x] = blk;
            db4Mix++;
            let pat = 0;
            for (let j = 0; j < m; j++) pat = (pat << 1) | (grid[distinctRows[dg[j]] * w + x] === blk.fg ? 1 : 0);
            colPat[x] = pat;
          } else {
            colKind[x] = 0;
            colBlock[x] = null;
          }
        } else {
          colKind[x] = 0;
          colBlock[x] = null;
        }
      }

      for (let j = 1; j < m; j++) rowType[distinctRows[dg[j]]] = 1;
      rowType[y0] = db4Mix >= 4 ? 0 : 3;

      if (db4Mix >= 4) {
        for (let x = 0; x < w; x++) {
          if (colKind[x] === 2 && db4ByBg[colSolidC[x]].length === 0 && db4ByFg[colSolidC[x]].length === 1) {
            colKind[x] = 1;
            colBlock[x] = db4ByFg[colSolidC[x]][0];
            colPat[x] = allOne;
          }
        }
        let curN = null, curX = -1;
        for (let x = w - 1; x >= 0; x--) {
          if (colKind[x] === 1) { curN = colBlock[x]; curX = x; }
          nextBlk[x] = curN;
          nextDist[x] = curX >= 0 ? curX - x : 999999;
        }
        let activeBlk = null, justLeft = false;
        for (let x = 0; x < w; x++) {
          let startP = -1;
          if (colKind[x] === 1) {
            const blk = colBlock[x];
            startP = blk.baseIdx + posTbl[colPat[x]] * 2;
            activeBlk = blk;
            justLeft = true;
          } else if (colKind[x] === 2) {
            const sc = colSolidC[x];
            const slotIn = (blk) => blk.baseIdx + (sc === blk.fg ? posTbl[allOne] : 0) * 2;
            const matches = (blk) => blk && (sc === blk.bg || sc === blk.fg);
            const nb = nextBlk[x];
            if (matches(activeBlk)) {
              if (justLeft) { startP = slotIn(activeBlk); justLeft = false; }
              else if (nb && nb !== activeBlk && matches(nb) && nextDist[x] <= 1) { activeBlk = nb; startP = slotIn(activeBlk); }
              else startP = slotIn(activeBlk);
            } else {
              if (matches(nb) && nextDist[x] <= 1) { activeBlk = nb; startP = slotIn(activeBlk); }
              else if (db4ByBg[sc].length) { activeBlk = db4ByBg[sc][0]; startP = activeBlk.baseIdx; }
              else if (db4ByFg[sc].length) { activeBlk = db4ByFg[sc][0]; startP = slotIn(activeBlk); }
              else { startP = lookupGen(sc, sc, sc, sc, m).p; activeBlk = null; }
              justLeft = false;
            }
          } else {
            startP = lookupGen(grid[y0 * w + x], grid[y1 * w + x], m >= 3 ? grid[y2 * w + x] : 0, m >= 4 ? grid[y3 * w + x] : 0, m).p;
            justLeft = false;
          }
          let curP = startP;
          idxBuf[y0 * w + x] = curP;
          for (let j = 1; j < m; j++) {
            const yr = distinctRows[dg[j]];
            const want = grid[yr * w + x];
            const np = nextSlot(curP);
            if (np >= 0 && tape[np] === want) {
              curP = np;
            } else {
              const a1 = j + 1 < m ? grid[distinctRows[dg[j + 1]] * w + x] : 0;
              const a2 = j + 2 < m ? grid[distinctRows[dg[j + 2]] * w + x] : 0;
              curP = lookupGen(want, a1, a2, 0, m - j).p;
            }
            idxBuf[yr * w + x] = curP;
          }
        }
      } else {
        for (let x = 0; x < w; x++) {
          let curP = lookupGen(grid[y0 * w + x], grid[y1 * w + x], m >= 3 ? grid[y2 * w + x] : 0, m >= 4 ? grid[y3 * w + x] : 0, m).p;
          idxBuf[y0 * w + x] = curP;
          for (let j = 1; j < m; j++) {
            const yr = distinctRows[dg[j]];
            const want = grid[yr * w + x];
            const np = nextSlot(curP);
            curP = (np >= 0 && tape[np] === want) ? np : lookupGen(want, 0, 0, 0, 1).p;
            idxBuf[yr * w + x] = curP;
          }
        }
      }

      for (let j = 0; j < m; j++) {
        const yr = distinctRows[dg[j]];
        const rl = runLen[dg[j]];
        for (let t = 1; t < rl; t++) {
          idxBuf.set(idxBuf.subarray(yr * w, (yr + 1) * w), (yr + t) * w);
          rowType[yr + t] = 2;
        }
      }
    }

    const plte = buildPlteFromTape(tape, P, colors);
    const { raw, choices, rowLen } = encodeRawFromIdx(idxBuf, rowType, w, h);
    const overhead = 12 + plte.length;
    const est = deflateSync(raw, { level: 6, memLevel: 8 }).length + overhead;
    if (est < bestScore) {
      bestScore = est;
      bestCand = {
        form: { colourType: 3, bpp: 1, samples: null, plte, trns: null, tag: 'plte-odb4', nColors: P, isScanlinePal: true },
        all: null,
        rowSums: null,
        name: `plte-odb4/d${db4Pool[pi]}`,
        family: 'plte-odb4/odb4',
        raw,
        choices,
        rowLen,
        structuralCuts: [],
        estTotal: est,
        overhead,
        isPalette: true,
        useFilt: false,
      };
    }
  }
  return bestCand;
}

function buildEuler2xCandidate(grid, colors, w, h, U, edgeColor, odb4Est = 1e18) {
  const rowAllEdge = new Uint8Array(h);
  const rowEqPrev = new Uint8Array(h);
  const rowTr = new Int32Array(h);
  const nextDiff = new Int32Array(h);
  for (let y = 0; y < h; y++) {
    const r = y * w;
    let ae = 1, eq = y > 0 ? 1 : 0, t = 0;
    for (let x = 0; x < w; x++) {
      const c = grid[r + x];
      if (c !== edgeColor) ae = 0;
      if (eq && c !== grid[r - w + x]) eq = 0;
      if (x > 0 && c !== grid[r + x - 1]) t++;
    }
    rowAllEdge[y] = ae;
    rowEqPrev[y] = eq;
    rowTr[y] = t;
  }
  for (let y = h - 1; y >= 0; y--) {
    nextDiff[y] = (y + 1 < h && rowEqPrev[y + 1]) ? nextDiff[y + 1] : y + 1;
  }

  const buildEmPlan = (minL, allowRunPair) => {
    const gramCache = new Map();
    const pairTrCache = new Map();
    const rowP = new Uint16Array(w);
    const tmpAll = new Uint32Array(w);
    const tmpUniq = new Uint32Array(w);
    let U_HBITS = 12;
    while ((1 << U_HBITS) < w * 2) U_HBITS++;
    const U_HSZ = 1 << U_HBITS, U_HMASK = U_HSZ - 1;
    const uKey = new Uint32Array(U_HSZ);
    const uSt = new Uint32Array(U_HSZ);
    let uStamp = 0;
    const getGrams = (y0, y1) => {
      const key = y0 * 16384 + y1;
      let res = gramCache.get(key);
      if (res) return res;
      const r0 = y0 * w, r1 = y1 * w;
      let nAll = 0, nUniq = 0, eqRun = 0;
      uStamp++;
      for (let x = 0; x < w; x++) {
        const pv = grid[r0 + x] * U + grid[r1 + x];
        rowP[x] = pv;
        if (x > 0 && pv === rowP[x - 1]) eqRun++;
        else eqRun = 1;
        if (x + 1 >= minL && eqRun < minL) {
          const sx = x + 1 - minL;
          let h32 = 0;
          for (let j = 0; j < minL; j++) h32 = (Math.imul(h32, 131) + rowP[sx + j]) >>> 0;
          tmpAll[nAll++] = h32;
          let sl = (Math.imul(h32, 2654435761) >>> (32 - U_HBITS)) & U_HMASK;
          let found = false;
          while (uSt[sl] === uStamp) {
            if (uKey[sl] === h32) { found = true; break; }
            sl = (sl + 1) & U_HMASK;
          }
          if (!found) {
            uSt[sl] = uStamp;
            uKey[sl] = h32;
            tmpUniq[nUniq++] = h32;
          }
        }
      }
      res = { all: tmpAll.slice(0, nAll), uniq: tmpUniq.slice(0, nUniq) };
      gramCache.set(key, res);
      return res;
    };
    const getPTr = (y0, y1) => {
      const key = y0 * 16384 + y1;
      let v = pairTrCache.get(key);
      if (v !== undefined) return v;
      let t = 0;
      const r0 = y0 * w, r1 = y1 * w;
      for (let x = 1; x < w; x++) {
        if (grid[r0 + x] !== grid[r0 + x - 1] || grid[r1 + x] !== grid[r1 + x - 1]) t++;
      }
      pairTrCache.set(key, t);
      return t;
    };
    let plan = [];
    for (let y = 0; y < h;) {
      if (rowAllEdge[y]) { plan.push({ kind: 0, y, y2: y, end: y + 1 }); y++; continue; }
      if (y > 0 && rowEqPrev[y]) { plan.push({ kind: 3, y, y2: y, end: y + 1 }); y++; continue; }
      if (y + 1 < h && rowEqPrev[y + 1]) {
        plan.push({ kind: 1, y, y2: y, end: y + 1 });
        plan.push({ kind: 3, y: y + 1, y2: y + 1, end: y + 2 });
        y += 2;
        continue;
      }
      if (y + 1 < h && !rowAllEdge[y + 1]) { plan.push({ kind: 2, y, y2: y + 1, end: y + 2 }); y += 2; }
      else { plan.push({ kind: 1, y, y2: y, end: y + 1 }); y++; }
    }
    const bw = minL >= 7 ? 3.0 : (minL >= 5 ? 2.0 : 1.5);
    const dp = new Float64Array(h + 1);
    const parK = new Int8Array(h + 1);
    const parFrom = new Int32Array(h + 1);
    const parY2 = new Int32Array(h + 1);
    const D_HBITS = 18, D_HSZ = 1 << D_HBITS, D_HMASK = D_HSZ - 1;
    const dKey = new Uint32Array(D_HSZ);
    const dCnt = new Int32Array(D_HSZ);
    const dSt = new Uint32Array(D_HSZ);
    let dStamp = 0;
    const log2Tbl = new Float64Array(1024);
    for (let k = 2; k < 1024; k++) log2Tbl[k] = Math.log2(k);
    const scoreGrams = (arr) => {
      let bonus = 0;
      for (let j = 0; j < arr.length; j++) {
        const h32 = arr[j];
        let sl = (Math.imul(h32, 2654435761) >>> (32 - D_HBITS)) & D_HMASK;
        while (dSt[sl] === dStamp) {
          if (dKey[sl] === h32) {
            const f = dCnt[sl];
            if (f >= 2) bonus += f < 1024 ? log2Tbl[f] : Math.log2(f);
            break;
          }
          sl = (sl + 1) & D_HMASK;
        }
      }
      return bonus;
    };
    for (let it = 0; it < 4; it++) {
      dStamp++;
      let dUsed = 0;
      const dCap = (D_HSZ * 3) >>> 2;
      for (let i = 0; i < plan.length; i++) {
        const p = plan[i];
        if (p.kind !== 2) continue;
        const uq = getGrams(p.y, p.y2).uniq;
        for (let j = 0; j < uq.length; j++) {
          const h32 = uq[j];
          let sl = (Math.imul(h32, 2654435761) >>> (32 - D_HBITS)) & D_HMASK;
          while (dSt[sl] === dStamp) {
            if (dKey[sl] === h32) { dCnt[sl]++; break; }
            sl = (sl + 1) & D_HMASK;
          }
          if (dSt[sl] !== dStamp && dUsed < dCap) { dSt[sl] = dStamp; dKey[sl] = h32; dCnt[sl] = 1; dUsed++; }
        }
      }
      dp.fill(1e18);
      dp[0] = 0;
      for (let r = 0; r < h; r++) {
        const base = dp[r];
        if (base >= 1e17) continue;
        if (rowAllEdge[r]) {
          if (base < dp[r + 1]) { dp[r + 1] = base; parK[r + 1] = 0; parFrom[r + 1] = r; }
          continue;
        }
        if (r > 0 && rowEqPrev[r]) {
          if (base + 0.1 < dp[r + 1]) { dp[r + 1] = base + 0.1; parK[r + 1] = 3; parFrom[r + 1] = r; }
          continue;
        }
        const cost1 = base + 20 + 0.4 * rowTr[r];
        if (cost1 < dp[r + 1]) { dp[r + 1] = cost1; parK[r + 1] = 1; parFrom[r + 1] = r; }
        if (r + 1 < h && !rowAllEdge[r + 1]) {
          const bonus = scoreGrams(getGrams(r, r + 1).all);
          const cost2 = base + 25 + 0.4 * getPTr(r, r + 1) - bw * bonus;
          if (cost2 < dp[r + 2]) { dp[r + 2] = cost2; parK[r + 2] = 2; parFrom[r + 2] = r; parY2[r + 2] = r + 1; }
        }
        if (allowRunPair && r + 1 < h && rowEqPrev[r + 1]) {
          const r2 = nextDiff[r];
          if (r2 < h && !rowAllEdge[r2] && r2 - r <= 4) {
            const rEnd = nextDiff[r2];
            const bonus = scoreGrams(getGrams(r, r2).all);
            const costR = base + 29 + 0.4 * getPTr(r, r2) - bw * bonus + 0.1 * (rEnd - r - 2);
            if (costR < dp[rEnd]) { dp[rEnd] = costR; parK[rEnd] = 4; parFrom[rEnd] = r; parY2[rEnd] = r2; }
          }
        }
      }
      const np = [];
      for (let cur = h; cur > 0;) {
        const k = parK[cur], fr = parFrom[cur];
        if (k === 2 || k === 4) np.push({ kind: k, y: fr, y2: parY2[cur], end: cur });
        else np.push({ kind: k, y: fr, y2: fr, end: cur });
        cur = fr;
      }
      np.reverse();
      plan = np;
    }
    return plan;
  };

  const modes = (w * h <= 1600000) ? ['eq1', 'p0', 'p1', 'rp7', 'em4'] : ['eq1', 'p0'];
  let bestCand = null;
  let bestScore = 1e18;

  for (let mi = 0; mi < modes.length; mi++) {
    const mode = modes[mi];
    if (mi === 1 && odb4Est < bestScore * 0.85) break;
    let rowPlan = [];
    if (mode === 'rp7') {
      rowPlan = buildEmPlan(7, true);
    } else if (mode === 'em4') {
      rowPlan = buildEmPlan(4, false);
    } else if (mode === 'p0' || mode === 'p1') {
      let y = 0;
      if (mode === 'p1') { rowPlan.push({ kind: 1, y: 0, y2: 0, end: 1 }); y = 1; }
      while (y < h) {
        if (rowAllEdge[y]) {
          let y1 = y + 1;
          while (y1 < h && rowAllEdge[y1]) y1++;
          const take = (y1 - y) - ((y1 - y) & 1);
          if (take >= 2) {
            for (let r = y; r < y + take; r++) rowPlan.push({ kind: 0, y: r, y2: r, end: r + 1 });
            y += take;
            continue;
          }
        }
        if (y + 1 < h && y > 0 && rowEqPrev[y] && rowEqPrev[y + 1]) {
          rowPlan.push({ kind: 3, y, y2: y, end: y + 1 });
          rowPlan.push({ kind: 3, y: y + 1, y2: y + 1, end: y + 2 });
          y += 2;
          continue;
        }
        if (y + 1 < h) { rowPlan.push({ kind: 2, y, y2: y + 1, end: y + 2 }); y += 2; }
        else { rowPlan.push({ kind: 1, y, y2: y, end: y + 1 }); y++; }
      }
    } else {
      let y = 0;
      while (y < h) {
        if (rowAllEdge[y]) { rowPlan.push({ kind: 0, y, y2: y, end: y + 1 }); y++; continue; }
        if (y > 0 && rowEqPrev[y]) { rowPlan.push({ kind: 3, y, y2: y, end: y + 1 }); y++; continue; }
        if (y + 1 < h && rowEqPrev[y + 1]) {
          rowPlan.push({ kind: 1, y, y2: y, end: y + 1 });
          rowPlan.push({ kind: 3, y: y + 1, y2: y + 1, end: y + 2 });
          y += 2;
          continue;
        }
        if (y + 1 < h && !rowAllEdge[y + 1]) { rowPlan.push({ kind: 2, y, y2: y + 1, end: y + 2 }); y += 2; }
        else { rowPlan.push({ kind: 1, y, y2: y, end: y + 1 }); y++; }
      }
    }

    const eFreq = new Map();
    const edges = [];
    let pairBands = 0;
    for (let i = 0; i < rowPlan.length; i++) {
      if (rowPlan[i].kind !== 2 && rowPlan[i].kind !== 4) continue;
      pairBands++;
      const r0 = rowPlan[i].y * w, r1 = rowPlan[i].y2 * w;
      for (let x = 0; x < w; x++) {
        const a = grid[r0 + x], b = grid[r1 + x], k = a * U + b;
        if (!eFreq.has(k)) edges.push([a, b]);
        eFreq.set(k, (eFreq.get(k) || 0) + 1);
      }
    }
    if (pairBands < 16 || edges.length > 246) continue;

    // Pin [edgeColor, edgeColor] at Chain 0 slot 0 & 2 so slot 0 ALWAYS encodes (edgeColor, edgeColor)!
    const chains = [[edgeColor, edgeColor], []];
    const rem2 = edges.filter(([a, b]) => !(a === edgeColor && b === edgeColor));
    const reqNodes = [];
    for (let c = 0; c < U; c++) if (c !== edgeColor) reqNodes.push(c);
    const walk2 = buildExactEulerianWalk(rem2, reqNodes, edgeColor, U, eFreq);

    const l0 = chains[0].length;
    const take0 = Math.max(0, Math.min(walk2.length, Math.min(128 - l0, Math.ceil((l0 + walk2.length + 1) / 2) - l0)));
    if (take0 <= 0) {
      for (let i = 0; i < walk2.length; i++) chains[1].push(walk2[i]);
    } else if (take0 >= walk2.length) {
      for (let i = 0; i < walk2.length; i++) chains[0].push(walk2[i]);
    } else {
      for (let i = 0; i < take0; i++) chains[0].push(walk2[i]);
      for (let i = take0 - 1; i < walk2.length; i++) chains[1].push(walk2[i]);
    }

    const P = Math.max((chains[0].length - 1) * 2 + 1, chains[1].length > 0 ? (chains[1].length - 1) * 2 + 2 : 0);
    if (P > 256 || P < 2) continue;

    const tape = new Uint8Array(P);
    const valid = new Uint8Array(P);
    for (let k = 0; k < 2; k++) {
      for (let i = 0; i < chains[k].length; i++) {
        tape[i * 2 + k] = chains[k][i];
        valid[i * 2 + k] = 1;
      }
    }
    for (let p = 0; p < P; p++) if (!valid[p]) tape[p] = edgeColor;
    const chLim0 = chains[0].length * 2;
    const chLim1 = chains[1].length * 2 + 1;
    const nextSlot = (p) => {
      const np = p + 2;
      return np < ((p & 1) ? chLim1 : chLim0) ? np : -1;
    };

    const pairSlot = new Int16Array(U * U).fill(-1);
    const singleSlot = new Int16Array(U).fill(-1);
    singleSlot[edgeColor] = 0;
    pairSlot[edgeColor * U + edgeColor] = 0;
    for (let p = 0; p < P; p++) {
      if (!valid[p]) continue;
      const a = tape[p];
      if (singleSlot[a] < 0) singleSlot[a] = p;
      const np = nextSlot(p);
      if (np >= 0) {
        const b = tape[np];
        const k = a * U + b;
        if (pairSlot[k] < 0) pairSlot[k] = p;
        if (a === b && a !== edgeColor) singleSlot[a] = p;
      }
    }

    const idxBuf = new Uint8Array(w * h);
    const rowType = new Uint8Array(h); // 3=f0, 1=f2(+2), 2=f2(0)
    let ok = true;
    for (let i = 0; i < rowPlan.length; i++) {
      const p = rowPlan[i];
      if (p.kind === 0) {
        idxBuf.fill(0, p.y * w, (p.y + 1) * w);
        rowType[p.y] = 3;
      } else if (p.kind === 3) {
        idxBuf.set(idxBuf.subarray((p.y - 1) * w, p.y * w), p.y * w);
        rowType[p.y] = 2;
      } else if (p.kind === 1) {
        rowType[p.y] = 3;
        const r0 = p.y * w;
        for (let x = 0; x < w; x++) {
          const s = singleSlot[grid[r0 + x]];
          if (s < 0) { ok = false; break; }
          idxBuf[r0 + x] = s;
        }
        if (!ok) break;
      } else {
        rowType[p.y] = 3;
        const r0 = p.y * w, r1 = p.y2 * w;
        for (let x = 0; x < w; x++) {
          const s = pairSlot[grid[r0 + x] * U + grid[r1 + x]];
          if (s < 0) { ok = false; break; }
          const ns = nextSlot(s);
          if (ns < 0) { ok = false; break; }
          idxBuf[r0 + x] = s;
          idxBuf[r1 + x] = ns;
        }
        if (!ok) break;
        for (let yr = p.y + 1; yr < p.y2; yr++) {
          idxBuf.set(idxBuf.subarray(r0, r0 + w), yr * w);
          rowType[yr] = 2;
        }
        rowType[p.y2] = 1;
        for (let yr = p.y2 + 1; yr < p.end; yr++) {
          idxBuf.set(idxBuf.subarray(r1, r1 + w), yr * w);
          rowType[yr] = 2;
        }
      }
    }
    if (!ok) continue;

    const plte = buildPlteFromTape(tape, P, colors);
    const { raw, choices, rowLen } = encodeRawFromIdx(idxBuf, rowType, w, h);
    const overhead = 12 + plte.length;
    const est = deflateSync(raw, { level: 6, memLevel: 8 }).length + overhead;
    if (est < bestScore) {
      bestScore = est;
      bestCand = {
        form: { colourType: 3, bpp: 1, samples: null, plte, trns: null, tag: 'plte-eul2', nColors: P, isScanlinePal: true },
        all: null,
        rowSums: null,
        name: `plte-eul2/${mode}`,
        family: 'plte-eul2/eul2',
        raw,
        choices,
        rowLen,
        structuralCuts: [],
        estTotal: est,
        overhead,
        isPalette: true,
        useFilt: false,
      };
    }
  }
  return bestCand;
}

export function buildScanlinePaletteCandidates(colours, baseIdx, width, height, edgeWord) {
  const U = colours.length;
  if (U < 2 || U > 96 || height < 8) return [];

  // Sort colors by frequency (descending), pinning edgeWord at color 0 if present
  const sorted = [...colours].sort((a, b) => (b.count - a.count) || (a.word - b.word));
  let edgeColor = 0;
  if (edgeWord !== null) {
    const ei = sorted.findIndex((c) => c.word === edgeWord);
    if (ei > 0) {
      const [ec] = sorted.splice(ei, 1);
      sorted.unshift(ec);
    }
  }
  const remap = new Uint8Array(256);
  for (let i = 0; i < U; i++) remap[sorted[i].firstIdx] = i;

  const n = width * height;
  const grid = new Uint8Array(n);
  for (let i = 0; i < n; i++) grid[i] = remap[baseIdx[i]];

  const distinctRows = [];
  const runLen = [];
  for (let y = 0; y < height; y++) {
    let eq = y > 0;
    if (eq) {
      const r0 = y * width, rp = r0 - width;
      for (let x = 0; x < width; x++) if (grid[r0 + x] !== grid[rp + x]) { eq = false; break; }
    }
    if (eq) runLen[runLen.length - 1]++;
    else { distinctRows.push(y); runLen.push(1); }
  }
  const D = distinctRows.length;
  const dTrans = new Int32Array(D);
  const cFreq = new Int32Array(U);
  for (let d = 0; d < D; d++) {
    const r = distinctRows[d] * width;
    let t = 0;
    cFreq[grid[r]]++;
    for (let x = 1; x < width; x++) {
      cFreq[grid[r + x]]++;
      if (grid[r + x] !== grid[r + x - 1]) t++;
    }
    dTrans[d] = t;
  }

  const out = [];
  const odb4 = buildOdb4Candidate(grid, sorted, width, height, U, edgeColor, distinctRows, runLen, dTrans, cFreq);
  if (odb4) out.push(odb4);
  const eul2 = buildEuler2xCandidate(grid, sorted, width, height, U, edgeColor, odb4 ? odb4.estTotal : 1e18);
  if (eul2) out.push(eul2);
  return out;
}
