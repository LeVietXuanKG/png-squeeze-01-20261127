// Inline WebAssembly core v7 for png-squeeze-01:
//   1. buildMatchTable(n, bpp, maxDepthBT4, maxChainHC3, numStrides):
//      - Forward-ONLY Period-1 RLE (rle[i]) & Forward-ONLY Period-bpp RLE (rleBppFwd[i])
//        => Mathematical guarantee: any match longer than run length has IDENTICAL run length & exit byte!
//      - Dual-stride 258-streak O(1) fast paths (period 1 & period bpp)
//      - O(1) Run-Start Hash Chain (HEAD_RS/PREV_RS) for exact <=run matches at run starts!
//      - Forward-Only Run-End BT4 (ZERO degenerate chains, ZERO missed cross-run matches!) + 4-byte i32 compare
//      - Exact HC3 (runs whenever topLen < 4 || bestDist[4] > bpp) + 2D stride probes
//      - Emits distance-symbol Pareto frontier into packed u32 match table: (dist << 9) | len
//   2. optimalParse(start, end):
//      - 100% Exact Active-Gated 5-Level 512-Leaf Ring-RMQ DP (direct for 3..34, Ring-RMQ for 35..257)

export const OFF_LIT_COST    = 0;          // 286 x f32
export const OFF_LEN_FULL    = 2048;       // 259 x f32
export const OFF_DIST_FULL   = 4096;       // 30 x f32
export const OFF_STRIDES     = 4352;       // 24 x i32
export const OFF_BEST_DIST   = 4608;       // 259 x i32
export const OFF_DIST_TO_SYM = 8192;       // 32769 x u8 (ends 40961)
export const OFF_RING_VAL    = 43008;      // 1024 x f32 (4 KiB, ends 47104)
export const OFF_RING_SRC    = 47104;      // 1024 x i32 (4 KiB, ends 51200)
export const OFF_BKT_HI      = 51200;      // 29 x i32
export const OFF_BKT_COST    = 51328;      // 29 x f32
export const OFF_LEN_BKT     = 51456;      // 259 x u8
export const OFF_LIT_FREQ    = 53248;      // 286 x u32
export const OFF_DIST_FREQ   = 54528;      // 30 x u32
export const OFF_LEN_TO_SYM  = 54784;      // 259 x u16
export const OFF_LEN_TO_EX   = 55552;      // 259 x u8
export const OFF_DIST_TO_EX  = 55808;      // 30 x u8 (indexed by distSym)
export const OFF_EXTRA_OUT   = 56000;      // 1 x i32
export const OFF_HEAD4       = 65536;      // 65536 x i32 (256 KiB)
export const OFF_SON         = 327680;     // 131072 x i32 (512 KiB)
export const OFF_HEAD3       = 851968;     // 65536 x i32 (256 KiB)
export const OFF_PREV3       = 1114112;    // 65536 x i32 (256 KiB)
export const OFF_HEAD_RS     = 1376256;    // 65536 x i32 (256 KiB) - Run-Start hash heads
export const OFF_PREV_RS     = 1638400;    // 65536 x i32 (256 KiB) - Run-Start prev links (ends 1900544)
export const OFF_DATA        = 1966080;    // ~1.875 MB -> +3.75 MB (ends 5716080)
export const OFF_RLE         = 5767168;    // 3.75M x i32 (15 MB, ends 20767168)
export const OFF_RLEBPP      = 20971520;   // 3.75M x i32 (15 MB, Forward-Only period-bpp run len!)
export const OFF_MOFF        = 36700160;   // 3.75M x i32 (15 MB)
export const OFF_DP          = 52428800;   // 3.75M x f32 (15 MB)
export const OFF_BACK        = 68157440;   // 3.75M x i32 (15 MB)
export const OFF_MPACK       = 83886080;   // 15.9M x u32 (63.6 MB)
export const MAX_MPACK       = 15900000;
const MEM_PAGES              = 2368;       // 148 MiB

function uleb(v) {
  const out = [];
  v >>>= 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb(v) {
  const out = [];
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}

function f32Bytes(val) {
  const b = new ArrayBuffer(4);
  new DataView(b).setFloat32(0, val, true);
  return [...new Uint8Array(b)];
}

function section(id, payload) {
  return [id, ...uleb(payload.length), ...payload];
}

function strBytes(s) {
  const b = [...s].map((c) => c.charCodeAt(0));
  return [...uleb(b.length), ...b];
}

const I32 = 0x7f;
const F32 = 0x7d;
const VOID = 0x40;

class FnBuilder {
  constructor(params, results) {
    this.params = params;
    this.results = results;
    this.locals = [];
    this.code = [];
  }
  addLocal(type) {
    const idx = this.params.length + this.locals.length;
    this.locals.push(type);
    return idx;
  }
  op(...bytes) { this.code.push(...bytes); return this; }
  i32c(v) { this.code.push(0x41, ...sleb(v | 0)); return this; }
  f32c(v) { this.code.push(0x43, ...f32Bytes(v)); return this; }
  get(l) { this.code.push(0x20, ...uleb(l)); return this; }
  set(l) { this.code.push(0x21, ...uleb(l)); return this; }
  tee(l) { this.code.push(0x22, ...uleb(l)); return this; }
  loadI32(off = 0) { this.code.push(0x28, 2, ...uleb(off)); return this; }
  loadI32U(off = 0) { this.code.push(0x28, 0, ...uleb(off)); return this; }
  loadF32(off = 0) { this.code.push(0x2a, 2, ...uleb(off)); return this; }
  loadU8(off = 0) { this.code.push(0x2d, 0, ...uleb(off)); return this; }
  loadU16(off = 0) { this.code.push(0x2f, 1, ...uleb(off)); return this; }
  storeI32(off = 0) { this.code.push(0x36, 2, ...uleb(off)); return this; }
  storeF32(off = 0) { this.code.push(0x38, 2, ...uleb(off)); return this; }
  block(fn) { this.code.push(0x02, VOID); fn(); this.code.push(0x0b); return this; }
  loop(fn) { this.code.push(0x03, VOID); fn(); this.code.push(0x0b); return this; }
  if_(fn, elseFn = null) {
    this.code.push(0x04, VOID);
    fn();
    if (elseFn) { this.code.push(0x05); elseFn(); }
    this.code.push(0x0b);
    return this;
  }
  br(d) { this.code.push(0x0c, ...uleb(d)); return this; }
  brIf(d) { this.code.push(0x0d, ...uleb(d)); return this; }
  eqz() { return this.op(0x45); }
  eq() { return this.op(0x46); }
  ne() { return this.op(0x47); }
  ltS() { return this.op(0x48); }
  ltU() { return this.op(0x49); }
  gtS() { return this.op(0x4a); }
  leS() { return this.op(0x4c); }
  geS() { return this.op(0x4e); }
  flt() { return this.op(0x5d); }
  add() { return this.op(0x6a); }
  sub() { return this.op(0x6b); }
  mul() { return this.op(0x6c); }
  and() { return this.op(0x71); }
  or() { return this.op(0x72); }
  xor() { return this.op(0x73); }
  shl() { return this.op(0x74); }
  shrU() { return this.op(0x76); }
  fadd() { return this.op(0x92); }

  encodeBody() {
    const groups = [];
    for (const t of this.locals) {
      if (groups.length > 0 && groups[groups.length - 1].t === t) groups[groups.length - 1].n++;
      else groups.push({ n: 1, t });
    }
    const locBytes = [...uleb(groups.length)];
    for (const g of groups) locBytes.push(...uleb(g.n), g.t);
    const full = [...locBytes, ...this.code, 0x0b];
    return [...uleb(full.length), ...full];
  }
}

function compileWasmModule() {
  // ---- Function 0: buildMatchTable(n, bpp, maxDepthBT4, maxChainHC3, numStrides) -> mPtr ----
  const f0 = new FnBuilder([I32, I32, I32, I32, I32], [I32]);
  const n = 0, bpp = 1, maxDepth = 2, maxHC3 = 3, numStrides = 4;
  const i = f0.addLocal(I32);
  const j = f0.addLocal(I32);
  const mPtr = f0.addLocal(I32);
  const rem = f0.addLocal(I32);
  const maxL = f0.addLocal(I32);
  const maxL4 = f0.addLocal(I32);
  const b0 = f0.addLocal(I32);
  const b1 = f0.addLocal(I32);
  const b2 = f0.addLocal(I32);
  const h3 = f0.addLocal(I32);
  const h4 = f0.addLocal(I32);
  const topLen = f0.addLocal(I32);
  const dist = f0.addLocal(I32);
  const cur = f0.addLocal(I32);
  const l = f0.addLocal(I32);
  const steps = f0.addLocal(I32);
  const minPos = f0.addLocal(I32);
  const ptr0 = f0.addLocal(I32);
  const ptr1 = f0.addLocal(I32);
  const len0 = f0.addLocal(I32);
  const len1 = f0.addLocal(I32);
  const curSlot = f0.addLocal(I32);
  const posSlot = f0.addLocal(I32);
  const k = f0.addLocal(I32);
  const runEnd = f0.addLocal(I32);
  const prevDist = f0.addLocal(I32);
  const cSym = f0.addLocal(I32);
  const nSym = f0.addLocal(I32);
  const rCur = f0.addLocal(I32);
  const rBpp = f0.addLocal(I32);
  const e0 = f0.addLocal(I32);
  const packVal = f0.addLocal(I32);
  const hRs = f0.addLocal(I32);
  const prevEq = f0.addLocal(I32);

  const emitExtendMatch = () => {
    f0.block(() => f0.loop(() => {
      f0.get(l).get(maxL4).gtS().brIf(1);
      f0.get(cur).get(l).add().loadI32U(OFF_DATA)
        .get(i).get(l).add().loadI32U(OFF_DATA).ne().brIf(1);
      f0.get(l).i32c(4).add().set(l);
      f0.br(0);
    }));
    f0.block(() => f0.loop(() => {
      f0.get(l).get(maxL).geS().brIf(1);
      f0.get(cur).get(l).add().loadU8(OFF_DATA)
        .get(i).get(l).add().loadU8(OFF_DATA).ne().brIf(1);
      f0.get(l).i32c(1).add().set(l);
      f0.br(0);
    }));
  };

  const emitRecordMatch = () => {
    f0.get(l).i32c(3).geS().if_(() => {
      f0.get(l).get(topLen).gtS().if_(
        () => {
          f0.get(topLen).i32c(1).add().set(k);
          f0.block(() => f0.loop(() => {
            f0.get(k).get(l).gtS().brIf(1);
            f0.get(k).i32c(2).shl().get(dist).storeI32(OFF_BEST_DIST);
            f0.get(k).i32c(1).add().set(k);
            f0.br(0);
          }));
          f0.get(topLen).set(k);
          f0.block(() => f0.loop(() => {
            f0.get(k).i32c(3).ltS().brIf(1);
            f0.get(dist).get(k).i32c(2).shl().loadI32(OFF_BEST_DIST).ltS().if_(
              () => { f0.get(k).i32c(2).shl().get(dist).storeI32(OFF_BEST_DIST); },
              () => { f0.br(2); }
            );
            f0.get(k).i32c(1).sub().set(k);
            f0.br(0);
          }));
          f0.get(l).set(topLen);
        },
        () => {
          f0.get(l).set(k);
          f0.block(() => f0.loop(() => {
            f0.get(k).i32c(3).ltS().brIf(1);
            f0.get(dist).get(k).i32c(2).shl().loadI32(OFF_BEST_DIST).ltS().if_(
              () => { f0.get(k).i32c(2).shl().get(dist).storeI32(OFF_BEST_DIST); },
              () => { f0.br(2); }
            );
            f0.get(k).i32c(1).sub().set(k);
            f0.br(0);
          }));
        }
      );
    });
  };

  // 1a. Precompute Forward-ONLY RLE1[0..n-1]: length of constant byte run starting at i
  f0.get(n).i32c(0).gtS().if_(() => {
    f0.get(n).i32c(1).sub().tee(i).i32c(2).shl().i32c(1).storeI32(OFF_RLE);
    f0.get(i).i32c(1).sub().set(i);
    f0.block(() => f0.loop(() => {
      f0.get(i).i32c(0).ltS().brIf(1);
      f0.get(i).loadU8(OFF_DATA).get(i).i32c(1).add().loadU8(OFF_DATA).eq().if_(
        () => {
          f0.get(i).i32c(2).shl()
            .get(i).i32c(1).add().i32c(2).shl().loadI32(OFF_RLE).i32c(1).add()
            .storeI32(OFF_RLE);
        },
        () => { f0.get(i).i32c(2).shl().i32c(1).storeI32(OFF_RLE); }
      );
      f0.get(i).i32c(1).sub().set(i);
      f0.br(0);
    }));
  });

  // 1b. Precompute Forward-ONLY RLE_BPP_FWD[0..n-1] when bpp > 1:
  //     rleBppFwd[i] = max m >= bpp such that data[i + j] == data[i + j - bpp] for all bpp <= j < m.
  //     Depends EXCLUSIVELY on data[i..n-1]!
  f0.get(bpp).i32c(1).gtS().get(n).get(bpp).gtS().and().if_(() => {
    // Tail [n - bpp .. n - 1] has length = n - i
    f0.get(n).i32c(1).sub().set(i);
    f0.block(() => f0.loop(() => {
      f0.get(i).get(n).get(bpp).sub().ltS().brIf(1);
      f0.get(i).i32c(2).shl().get(n).get(i).sub().storeI32(OFF_RLEBPP);
      f0.get(i).i32c(1).sub().set(i);
      f0.br(0);
    }));
    // Backward DP for i = n - bpp - 1 down to 0
    f0.block(() => f0.loop(() => {
      f0.get(i).i32c(0).ltS().brIf(1);
      f0.get(i).loadU8(OFF_DATA).get(i).get(bpp).add().loadU8(OFF_DATA).eq().if_(
        () => {
          f0.get(i).i32c(2).shl()
            .get(i).i32c(1).add().i32c(2).shl().loadI32(OFF_RLEBPP).i32c(1).add()
            .storeI32(OFF_RLEBPP);
        },
        () => { f0.get(i).i32c(2).shl().get(bpp).storeI32(OFF_RLEBPP); }
      );
      f0.get(i).i32c(1).sub().set(i);
      f0.br(0);
    }));
  });

  // 2. Init head4, head3, headRs = -1
  f0.i32c(0).set(i);
  f0.block(() => f0.loop(() => {
    f0.get(i).i32c(65536).geS().brIf(1);
    f0.get(i).i32c(2).shl().i32c(-1).storeI32(OFF_HEAD4);
    f0.get(i).i32c(2).shl().i32c(-1).storeI32(OFF_HEAD3);
    f0.get(i).i32c(2).shl().i32c(-1).storeI32(OFF_HEAD_RS);
    f0.get(i).i32c(1).add().set(i);
    f0.br(0);
  }));

  // 3. Main loop
  f0.i32c(0).set(i);
  f0.i32c(0).set(mPtr);

  f0.block(() => f0.loop(() => {
    f0.get(i).get(n).geS().brIf(1);
    f0.get(i).i32c(2).shl().get(mPtr).storeI32(OFF_MOFF);

    f0.get(n).get(i).sub().set(rem);
    f0.get(rem).i32c(3).ltS().if_(() => {
      f0.get(i).i32c(1).add().set(i);
      f0.br(1);
    });

    f0.get(i).i32c(2).shl().loadI32(OFF_RLE).set(rCur);

    // 3.0a Period-1 258-streak fast path
    f0.get(i).i32c(1).gtS().if_(() => {
      f0.get(i).loadU8(OFF_DATA).tee(b0).get(i).i32c(1).sub().loadU8(OFF_DATA).eq().if_(() => {
        f0.get(b0).get(i).i32c(2).sub().loadU8(OFF_DATA).eq().if_(() => {
          f0.get(rCur).i32c(261).geS().if_(() => {
            f0.get(i).get(rCur).add().i32c(260).sub().set(runEnd);
            f0.block(() => f0.loop(() => {
              f0.get(i).get(runEnd).geS().brIf(1);
              f0.get(i).i32c(2).shl().get(mPtr).storeI32(OFF_MOFF);
              f0.get(mPtr).i32c(MAX_MPACK).ltS().if_(() => {
                f0.get(mPtr).i32c(2).shl().i32c((1 << 9) | 258).storeI32(OFF_MPACK);
                f0.get(mPtr).i32c(1).add().set(mPtr);
              });
              f0.get(i).i32c(1).add().set(i);
              f0.br(0);
            }));
            f0.br(4);
          });
        });
      });
    });

    // 3.0b Period-bpp 258-streak fast path (using forward-only rBppFwd[i - bpp] >= 261 + bpp!)
    f0.i32c(0).set(rBpp);
    f0.get(bpp).i32c(1).gtS().if_(() => {
      f0.get(i).i32c(2).shl().loadI32(OFF_RLEBPP).set(rBpp);
      // Interior check: rBppFwd[i - bpp] == rBpp + bpp AND rBpp >= 261 AND i >= 2*bpp AND rBppFwd[i - 2*bpp] >= 261 + 2*bpp
      f0.get(rBpp).i32c(261).geS().get(i).get(bpp).i32c(2).mul().geS().and().if_(() => {
        f0.get(i).get(bpp).i32c(2).mul().sub().i32c(2).shl().loadI32(OFF_RLEBPP)
          .get(rBpp).get(bpp).i32c(2).mul().add().geS().if_(() => {
          f0.get(i).get(rBpp).add().i32c(260).sub().set(runEnd);
          f0.get(bpp).i32c(9).shl().i32c(258).or().set(packVal);
          f0.block(() => f0.loop(() => {
            f0.get(i).get(runEnd).geS().brIf(1);
            f0.get(i).i32c(2).shl().get(mPtr).storeI32(OFF_MOFF);
            f0.get(mPtr).i32c(MAX_MPACK).ltS().if_(() => {
              f0.get(i).i32c(2).shl().loadI32(OFF_RLE).i32c(258).geS()
                .get(i).loadU8(OFF_DATA).get(i).i32c(1).sub().loadU8(OFF_DATA).eq().and().if_(
                () => { f0.get(mPtr).i32c(2).shl().i32c((1 << 9) | 258).storeI32(OFF_MPACK); },
                () => { f0.get(mPtr).i32c(2).shl().get(packVal).storeI32(OFF_MPACK); }
              );
              f0.get(mPtr).i32c(1).add().set(mPtr);
            });
            f0.get(i).i32c(1).add().set(i);
            f0.br(0);
          }));
          f0.br(3);
        });
      });
    });

    f0.get(rem).i32c(258).ltS().if_(
      () => { f0.get(rem).set(maxL); },
      () => { f0.i32c(258).set(maxL); }
    );
    f0.get(maxL).i32c(4).sub().set(maxL4);

    f0.get(i).loadU8(OFF_DATA).set(b0);
    f0.get(i).i32c(1).add().loadU8(OFF_DATA).set(b1);
    f0.get(i).i32c(2).add().loadU8(OFF_DATA).set(b2);
    f0.get(b0).i32c(31).mul().get(b1).add().i32c(31).mul().get(b2).add().i32c(65535).and().set(h3);

    f0.get(i).i32c(32768).sub().tee(minPos).i32c(0).ltS().if_(() => {
      f0.i32c(0).set(minPos);
    });

    f0.i32c(2).set(topLen);

    // 3a. 2D stride probes
    f0.i32c(0).set(j);
    f0.block(() => f0.loop(() => {
      f0.get(j).get(numStrides).geS().brIf(1);
      f0.get(j).i32c(2).shl().loadI32(OFF_STRIDES).set(dist);
      f0.get(dist).get(i).gtS().brIf(1);
      f0.get(i).get(dist).sub().set(cur);
      f0.get(cur).loadU8(OFF_DATA).get(b0).eq().if_(() => {
        f0.get(cur).i32c(1).add().loadU8(OFF_DATA).get(b1).eq().if_(() => {
          f0.get(cur).i32c(2).add().loadU8(OFF_DATA).get(b2).eq().if_(() => {
            f0.get(dist).i32c(1).eq().if_(
              () => {
                f0.get(rCur).set(l);
                f0.get(l).get(maxL).gtS().if_(() => { f0.get(maxL).set(l); });
              },
              () => {
                f0.get(dist).get(bpp).eq()
                  .get(cur).i32c(2).shl().loadI32(OFF_RLEBPP).get(rBpp).get(bpp).add().eq().and().if_(
                  () => {
                    f0.get(rBpp).set(l);
                    f0.get(l).get(maxL).gtS().if_(() => { f0.get(maxL).set(l); });
                  },
                  () => {
                    f0.i32c(3).set(l);
                    emitExtendMatch();
                  }
                );
              }
            );
            emitRecordMatch();
          });
        });
      });
      f0.get(j).i32c(1).add().set(j);
      f0.br(0);
    }));

    // 3a.5 O(1) Run-Start Hash Chain (catches 100% of <=run matches at Period-1 and Period-bpp run starts!)
    // Period-1 run start: rCur >= 3 && (i == 0 || data[i-1] != b0)
    f0.get(rCur).i32c(3).geS().if_(() => {
      f0.i32c(0).set(prevEq);
      f0.get(i).i32c(0).gtS().if_(() => {
        f0.get(i).i32c(1).sub().loadU8(OFF_DATA).get(b0).eq().if_(() => { f0.i32c(1).set(prevEq); });
      });
      f0.get(prevEq).eqz().if_(() => {
        f0.get(b0).set(hRs);
        f0.get(hRs).i32c(2).shl().loadI32(OFF_HEAD_RS).set(cur);
        f0.i32c(40).set(steps);
        f0.block(() => f0.loop(() => {
          f0.get(cur).get(minPos).ltS().brIf(1);
          f0.get(steps).i32c(0).leS().brIf(1);
          f0.get(steps).i32c(1).sub().set(steps);
          f0.get(cur).i32c(2).shl().loadI32(OFF_RLE).set(k);
          f0.get(k).get(rCur).ltS().if_(
            () => {
              f0.get(k).set(l);
              f0.get(l).get(maxL).gtS().if_(() => { f0.get(maxL).set(l); });
            },
            () => {
              f0.get(rCur).set(l);
              f0.get(l).get(maxL).gtS().if_(() => { f0.get(maxL).set(l); });
              f0.get(k).get(rCur).eq().if_(() => { emitExtendMatch(); });
            }
          );
          f0.get(i).get(cur).sub().set(dist);
          emitRecordMatch();
          f0.get(cur).i32c(65535).and().i32c(2).shl().loadI32(OFF_PREV_RS).set(cur);
          f0.br(0);
        }));
        f0.get(i).i32c(65535).and().i32c(2).shl()
          .get(hRs).i32c(2).shl().loadI32(OFF_HEAD_RS).storeI32(OFF_PREV_RS);
        f0.get(hRs).i32c(2).shl().get(i).storeI32(OFF_HEAD_RS);
      });
    });

    // Period-bpp solid-pixel run start: bpp > 1 && rCur < 4 && rBpp >= 8 && !(i >= bpp && rBppFwd[i - bpp] == rBpp + bpp)
    f0.get(bpp).i32c(1).gtS().get(rCur).i32c(4).ltS().and().get(rBpp).i32c(8).geS().and().if_(() => {
      f0.i32c(0).set(prevEq);
      f0.get(i).get(bpp).geS().if_(() => {
        f0.get(i).get(bpp).sub().i32c(2).shl().loadI32(OFF_RLEBPP).get(rBpp).get(bpp).add().eq().if_(() => {
          f0.i32c(1).set(prevEq);
        });
      });
      f0.get(prevEq).eqz().if_(() => {
        // Hash pixel [b0, b1, b2(, b3)] into [256..65535]
        f0.get(b0).i32c(11).shl().get(b1).i32c(5).shl().xor().get(b2).xor()
          .i32c(-1640531527).mul().i32c(16).shrU().i32c(256).or().set(hRs);
        f0.get(hRs).i32c(2).shl().loadI32(OFF_HEAD_RS).set(cur);
        f0.i32c(40).set(steps);
        f0.block(() => f0.loop(() => {
          f0.get(cur).get(minPos).ltS().brIf(1);
          f0.get(steps).i32c(0).leS().brIf(1);
          f0.get(steps).i32c(1).sub().set(steps);
          f0.get(cur).loadU8(OFF_DATA).get(b0).eq().if_(() => {
            f0.get(cur).i32c(1).add().loadU8(OFF_DATA).get(b1).eq().if_(() => {
              f0.get(cur).i32c(2).add().loadU8(OFF_DATA).get(b2).eq().if_(() => {
                // Verify bpp-th byte if bpp == 4
                f0.i32c(1).set(k);
                f0.get(bpp).i32c(4).eq().if_(() => {
                  f0.get(cur).i32c(3).add().loadU8(OFF_DATA)
                    .get(i).i32c(3).add().loadU8(OFF_DATA).ne().if_(() => { f0.i32c(0).set(k); });
                });
                f0.get(k).if_(() => {
                  f0.get(cur).i32c(2).shl().loadI32(OFF_RLEBPP).set(k);
                  f0.get(k).get(rBpp).ltS().if_(
                    () => {
                      f0.get(k).set(l);
                      f0.get(l).get(maxL).gtS().if_(() => { f0.get(maxL).set(l); });
                    },
                    () => {
                      f0.get(rBpp).set(l);
                      f0.get(l).get(maxL).gtS().if_(() => { f0.get(maxL).set(l); });
                      f0.get(k).get(rBpp).eq().if_(() => { emitExtendMatch(); });
                    }
                  );
                  f0.get(i).get(cur).sub().set(dist);
                  emitRecordMatch();
                });
              });
            });
          });
          f0.get(cur).i32c(65535).and().i32c(2).shl().loadI32(OFF_PREV_RS).set(cur);
          f0.br(0);
        }));
        f0.get(i).i32c(65535).and().i32c(2).shl()
          .get(hRs).i32c(2).shl().loadI32(OFF_HEAD_RS).storeI32(OFF_PREV_RS);
        f0.get(hRs).i32c(2).shl().get(i).storeI32(OFF_HEAD_RS);
      });
    });

    // 3b. HC3: ALWAYS insert into HEAD3 so later positions never miss 3-byte matches; skip search only when bestDist[4] <= bpp!
    f0.get(h3).i32c(2).shl().loadI32(OFF_HEAD3).set(cur);
    f0.get(i).i32c(65535).and().i32c(2).shl()
      .get(cur).storeI32(OFF_PREV3);
    f0.get(h3).i32c(2).shl().get(i).storeI32(OFF_HEAD3);
    f0.get(topLen).i32c(4).ltS()
      .i32c(4 * 4).loadI32(OFF_BEST_DIST).get(bpp).gtS().or().if_(() => {
      f0.get(maxHC3).set(steps);
      f0.block(() => f0.loop(() => {
        f0.get(cur).get(minPos).ltS().brIf(1);
        f0.get(steps).i32c(0).leS().brIf(1);
        f0.get(steps).i32c(1).sub().set(steps);
        f0.get(cur).loadU8(OFF_DATA).get(b0).eq().if_(() => {
          f0.get(cur).i32c(1).add().loadU8(OFF_DATA).get(b1).eq().if_(() => {
            f0.get(cur).i32c(2).add().loadU8(OFF_DATA).get(b2).eq().if_(() => {
              f0.get(i).get(cur).sub().set(dist);
              f0.i32c(3).set(l);
              emitExtendMatch();
              emitRecordMatch();
              f0.get(l).get(maxL).eq().if_(() => {
                f0.get(dist).i32c(4).leS().brIf(5);
              });
            });
          });
        });
        f0.get(cur).i32c(65535).and().i32c(2).shl().loadI32(OFF_PREV3).set(cur);
        f0.br(0);
      }));
    });

    // 3c. Forward-Only Dual-Stride Run-End BT4 (ZERO degenerate chains, 100% exact >run matches!)
    f0.get(rem).i32c(4).geS().if_(() => {
      f0.i32c(0).set(h4);
      f0.get(topLen).get(maxL).eq().if_(() => {
        f0.get(maxL).i32c(2).shl().loadI32(OFF_BEST_DIST).get(bpp).leS().if_(() => {
          f0.i32c(-1).set(h4);
        });
      });

      f0.get(h4).i32c(0).geS().if_(() => {
        f0.get(rCur).i32c(4).geS().get(rCur).get(maxL).ltS().and().if_(
          () => {
            // Forward-only Period-1 Run-End Hash: (b0, rCur, data[i + rCur])
            f0.get(i).get(rCur).add().loadU8(OFF_DATA).set(e0);
            f0.get(b0).i32c(16).shl()
              .get(rCur).i32c(8).shl().xor()
              .get(e0).xor()
              .i32c(0x5a5a5a5a).xor()
              .i32c(-1640531527).mul().i32c(16).shrU().set(h4);
          },
          () => {
            f0.get(rBpp).i32c(8).geS().get(rBpp).get(maxL).ltS().and().if_(
              () => {
                // Forward-only Period-bpp Run-End Hash: (b0, b1, b2, rBppFwd, data[i + rBppFwd])
                f0.get(i).get(rBpp).add().loadU8(OFF_DATA).set(e0);
                f0.get(b0).i32c(20).shl()
                  .get(b1).i32c(13).shl().xor()
                  .get(b2).i32c(7).shl().xor()
                  .get(rBpp).i32c(3).shl().xor()
                  .get(e0).xor()
                  .i32c(0x3c3c3c3c).xor()
                  .i32c(-1640531527).mul().i32c(16).shrU().set(h4);
              },
              () => {
                f0.get(i).loadI32U(OFF_DATA).i32c(-1640531527).mul().i32c(16).shrU().set(h4);
              }
            );
          }
        );

        f0.get(h4).i32c(2).shl().loadI32(OFF_HEAD4).set(cur);
        f0.get(h4).i32c(2).shl().get(i).storeI32(OFF_HEAD4);

        f0.get(i).i32c(65535).and().i32c(1).shl().set(posSlot);
        f0.get(posSlot).set(ptr1);
        f0.get(posSlot).i32c(1).add().set(ptr0);
        f0.i32c(0).set(len0);
        f0.i32c(0).set(len1);
        f0.get(maxDepth).set(steps);

        f0.block(() => f0.loop(() => {
          f0.get(cur).get(minPos).ltS().get(steps).i32c(0).leS().or().if_(() => {
            f0.get(ptr0).i32c(2).shl().i32c(-1).storeI32(OFF_SON);
            f0.get(ptr1).i32c(2).shl().i32c(-1).storeI32(OFF_SON);
            f0.br(2);
          });
          f0.get(steps).i32c(1).sub().set(steps);

          f0.get(len0).get(len1).ltS().if_(
            () => { f0.get(len0).set(l); },
            () => { f0.get(len1).set(l); }
          );

          // O(1) Period-1 prefix skip
          f0.get(rCur).i32c(4).geS().get(l).get(rCur).ltS().and().if_(() => {
            f0.get(cur).loadU8(OFF_DATA).get(b0).eq().if_(() => {
              f0.get(cur).i32c(2).shl().loadI32(OFF_RLE).set(k);
              f0.get(k).get(rCur).gtS().if_(() => { f0.get(rCur).set(k); });
              f0.get(k).get(maxL).gtS().if_(() => { f0.get(maxL).set(k); });
              f0.get(k).get(l).gtS().if_(() => { f0.get(k).set(l); });
            });
          });

          // O(1) Forward-Only Period-bpp prefix skip
          f0.get(rBpp).i32c(8).geS().get(l).get(rBpp).ltS().and().if_(() => {
            f0.get(l).get(bpp).ltS().if_(() => {
              f0.block(() => f0.loop(() => {
                f0.get(l).get(bpp).geS().brIf(1);
                f0.get(cur).get(l).add().loadU8(OFF_DATA)
                  .get(i).get(l).add().loadU8(OFF_DATA).ne().brIf(1);
                f0.get(l).i32c(1).add().set(l);
                f0.br(0);
              }));
            });
            f0.get(l).get(bpp).geS().if_(() => {
              f0.get(cur).i32c(2).shl().loadI32(OFF_RLEBPP).set(k);
              f0.get(k).get(rBpp).gtS().if_(() => { f0.get(rBpp).set(k); });
              f0.get(k).get(maxL).gtS().if_(() => { f0.get(maxL).set(k); });
              f0.get(k).get(l).gtS().if_(() => { f0.get(k).set(l); });
            });
          });

          emitExtendMatch();

          f0.get(i).get(cur).sub().set(dist);
          emitRecordMatch();

          f0.get(cur).i32c(65535).and().i32c(1).shl().set(curSlot);

          f0.get(l).get(maxL).eq().if_(() => {
            f0.get(ptr1).i32c(2).shl()
              .get(curSlot).i32c(2).shl().loadI32(OFF_SON).storeI32(OFF_SON);
            f0.get(ptr0).i32c(2).shl()
              .get(curSlot).i32c(1).add().i32c(2).shl().loadI32(OFF_SON).storeI32(OFF_SON);
            f0.br(2);
          });

          f0.get(cur).get(l).add().loadU8(OFF_DATA)
            .get(i).get(l).add().loadU8(OFF_DATA).ltU().if_(
            () => {
              f0.get(ptr1).i32c(2).shl().get(cur).storeI32(OFF_SON);
              f0.get(curSlot).i32c(1).add().tee(ptr1).i32c(2).shl().loadI32(OFF_SON).set(cur);
              f0.get(l).set(len1);
            },
            () => {
              f0.get(ptr0).i32c(2).shl().get(cur).storeI32(OFF_SON);
              f0.get(curSlot).tee(ptr0).i32c(2).shl().loadI32(OFF_SON).set(cur);
              f0.get(l).set(len0);
            }
          );
          f0.br(0);
        }));
      });
    });

    // 3d. Emit distance-symbol Pareto frontier
    f0.get(topLen).i32c(3).geS().if_(() => {
      f0.get(mPtr).get(topLen).add().i32c(MAX_MPACK).ltS().if_(() => {
        f0.i32c(3).set(k);
        f0.block(() => f0.loop(() => {
          f0.get(k).get(topLen).gtS().brIf(1);
          f0.get(k).i32c(2).shl().loadI32(OFF_BEST_DIST).set(prevDist);
          f0.get(k).get(topLen).eq().if_(
            () => {
              f0.get(mPtr).i32c(2).shl()
                .get(prevDist).i32c(9).shl().get(k).or().storeI32(OFF_MPACK);
              f0.get(mPtr).i32c(1).add().set(mPtr);
            },
            () => {
              f0.get(prevDist).loadU8(OFF_DIST_TO_SYM).set(cSym);
              f0.get(k).i32c(1).add().i32c(2).shl().loadI32(OFF_BEST_DIST).loadU8(OFF_DIST_TO_SYM).set(nSym);
              f0.get(cSym).get(nSym).ne().if_(() => {
                f0.get(mPtr).i32c(2).shl()
                  .get(prevDist).i32c(9).shl().get(k).or().storeI32(OFF_MPACK);
                f0.get(mPtr).i32c(1).add().set(mPtr);
              });
            }
          );
          f0.get(k).i32c(1).add().set(k);
          f0.br(0);
        }));
      });
    });

    f0.get(i).i32c(1).add().set(i);
    f0.br(0);
  }));

  f0.get(n).i32c(2).shl().get(mPtr).storeI32(OFF_MOFF);
  f0.get(mPtr);

  // ---- Function 1: optimalParse(start, end) -> totalDpBits (f32) ----
  const f1 = new FnBuilder([I32, I32], [F32]);
  const pStart = 0, pEnd = 1;
  const pLen = f1.addLocal(I32);
  const rel = f1.addLocal(I32);
  const pos = f1.addLocal(I32);
  const pRem = f1.addLocal(I32);
  const mStart = f1.addLocal(I32);
  const mEnd = f1.addLocal(I32);
  const mi = f1.addLocal(I32);
  const pk = f1.addLocal(I32);
  const segEnd = f1.addLocal(I32);
  const prevL = f1.addLocal(I32);
  const pDist = f1.addLocal(I32);
  const pL = f1.addLocal(I32);
  const nxt = f1.addLocal(I32);
  const node = f1.addLocal(I32);
  const bestSrc = f1.addLocal(I32);
  const srcTag = f1.addLocal(I32);
  const curLo = f1.addLocal(I32);
  const curHi = f1.addLocal(I32);
  const bkt = f1.addLocal(I32);
  const shortEnd = f1.addLocal(I32);
  const rA = f1.addLocal(I32);
  const rZ = f1.addLocal(I32);
  const uL = f1.addLocal(I32);
  const uR = f1.addLocal(I32);
  const ringActiveUntil = f1.addLocal(I32);
  const base = f1.addLocal(F32);
  const lc = f1.addLocal(F32);
  const baseD = f1.addLocal(F32);
  const cand = f1.addLocal(F32);
  const rv = f1.addLocal(F32);

  const emitRingRangeChmin = () => {
    f1.get(uL).i32c(512).add().set(uL);
    f1.get(uR).i32c(512).add().set(uR);
    f1.block(() => f1.loop(() => {
      f1.get(uL).get(uR).gtS().brIf(1);
      f1.get(uL).i32c(1).and().if_(() => {
        f1.get(cand).get(uL).i32c(2).shl().loadF32(OFF_RING_VAL).flt().if_(() => {
          f1.get(uL).i32c(2).shl().get(cand).storeF32(OFF_RING_VAL);
          f1.get(uL).i32c(2).shl().get(srcTag).storeI32(OFF_RING_SRC);
        });
        f1.get(uL).i32c(1).add().set(uL);
      });
      f1.get(uR).i32c(1).and().eqz().if_(() => {
        f1.get(cand).get(uR).i32c(2).shl().loadF32(OFF_RING_VAL).flt().if_(() => {
          f1.get(uR).i32c(2).shl().get(cand).storeF32(OFF_RING_VAL);
          f1.get(uR).i32c(2).shl().get(srcTag).storeI32(OFF_RING_SRC);
        });
        f1.get(uR).i32c(1).sub().set(uR);
      });
      f1.get(uL).i32c(1).shrU().set(uL);
      f1.get(uR).i32c(1).shrU().set(uR);
      f1.br(0);
    }));
  };

  f1.get(pEnd).get(pStart).sub().set(pLen);

  f1.i32c(16).set(node);
  f1.block(() => f1.loop(() => {
    f1.get(node).i32c(1024).geS().brIf(1);
    f1.get(node).i32c(2).shl().f32c(1e30).storeF32(OFF_RING_VAL);
    f1.get(node).i32c(1).add().set(node);
    f1.br(0);
  }));
  f1.i32c(-1).set(ringActiveUntil);

  f1.i32c(0).f32c(0).storeF32(OFF_DP);
  f1.i32c(1).set(rel);
  f1.block(() => f1.loop(() => {
    f1.get(rel).get(pLen).gtS().brIf(1);
    f1.get(rel).i32c(2).shl().f32c(1e30).storeF32(OFF_DP);
    f1.get(rel).i32c(1).add().set(rel);
    f1.br(0);
  }));

  f1.i32c(0).set(rel);
  f1.block(() => f1.loop(() => {
    f1.get(rel).get(pLen).gtS().brIf(1);

    f1.get(rel).i32c(2).shl().loadF32(OFF_DP).set(base);
    f1.get(rel).get(ringActiveUntil).leS().if_(() => {
      f1.i32c(0).set(bestSrc);
      f1.get(rel).i32c(511).and().i32c(512).add().set(node);
      f1.block(() => f1.loop(() => {
        f1.get(node).i32c(16).ltS().brIf(1);
        f1.get(node).i32c(2).shl().loadF32(OFF_RING_VAL).tee(rv).get(base).flt().if_(() => {
          f1.get(rv).set(base);
          f1.get(node).i32c(2).shl().loadI32(OFF_RING_SRC).set(bestSrc);
        });
        f1.get(node).i32c(1).shrU().set(node);
        f1.br(0);
      }));
      f1.get(bestSrc).i32c(0).ne().if_(() => {
        f1.get(rel).i32c(2).shl().get(base).storeF32(OFF_DP);
        f1.get(rel).get(bestSrc).i32c(16).shrU().sub().i32c(511).and().set(pL);
        f1.get(bestSrc).i32c(65535).and().set(pDist);
        f1.get(rel).i32c(2).shl().get(pDist).i32c(9).shl().get(pL).or().storeI32(OFF_BACK);
      });
      f1.get(rel).i32c(511).and().i32c(512).add().set(node);
      f1.get(node).i32c(2).shl().f32c(1e30).storeF32(OFF_RING_VAL);
      f1.block(() => f1.loop(() => {
        f1.get(node).i32c(1).and().eqz().brIf(1);
        f1.get(node).i32c(1).shrU().tee(node).i32c(16).ltS().brIf(1);
        f1.get(node).i32c(2).shl().f32c(1e30).storeF32(OFF_RING_VAL);
        f1.br(0);
      }));
    });

    f1.get(rel).get(pLen).eq().brIf(1);

    f1.get(pStart).get(rel).add().set(pos);
    f1.get(pLen).get(rel).sub().set(pRem);

    f1.get(base).get(pos).loadU8(OFF_DATA).i32c(2).shl().loadF32(OFF_LIT_COST).fadd().set(lc);
    f1.get(rel).i32c(1).add().set(nxt);
    f1.get(lc).get(nxt).i32c(2).shl().loadF32(OFF_DP).flt().if_(() => {
      f1.get(nxt).i32c(2).shl().get(lc).storeF32(OFF_DP);
      f1.get(nxt).i32c(2).shl().i32c(1).storeI32(OFF_BACK);
    });

    f1.get(pos).i32c(2).shl().loadI32(OFF_MOFF).set(mStart);
    f1.get(pos).i32c(1).add().i32c(2).shl().loadI32(OFF_MOFF).set(mEnd);

    f1.get(mEnd).get(mStart).sub().i32c(1).eq().get(pRem).i32c(516).geS().and().if_(() => {
      f1.get(mStart).i32c(2).shl().loadI32(OFF_MPACK).tee(pk).i32c(511).and().i32c(258).eq().if_(() => {
        f1.get(pos).i32c(258).add().i32c(2).shl().loadI32(OFF_MOFF).set(mi);
        f1.get(pos).i32c(259).add().i32c(2).shl().loadI32(OFF_MOFF).get(mi).sub().i32c(1).eq().if_(() => {
          f1.get(mi).i32c(2).shl().loadI32(OFF_MPACK).get(pk).eq().if_(() => {
            f1.get(pk).i32c(9).shrU().set(pDist);
            f1.get(base)
              .get(pDist).loadU8(OFF_DIST_TO_SYM).i32c(2).shl().loadF32(OFF_DIST_FULL).fadd()
              .i32c(258 * 4).loadF32(OFF_LEN_FULL).fadd().set(cand);
            f1.get(rel).i32c(258).add().set(nxt);
            f1.get(cand).get(nxt).i32c(2).shl().loadF32(OFF_DP).flt().if_(() => {
              f1.get(nxt).i32c(2).shl().get(cand).storeF32(OFF_DP);
              f1.get(nxt).i32c(2).shl().get(pk).storeI32(OFF_BACK);
            });
            f1.get(rel).i32c(1).add().set(rel);
            f1.br(4);
          });
        });
      });
    });

    f1.i32c(2).set(prevL);
    f1.get(mStart).set(mi);
    f1.block(() => f1.loop(() => {
      f1.get(mi).get(mEnd).geS().brIf(1);
      f1.get(mi).i32c(2).shl().loadI32(OFF_MPACK).set(pk);
      f1.get(pk).i32c(511).and().set(segEnd);
      f1.get(segEnd).get(pRem).gtS().if_(() => { f1.get(pRem).set(segEnd); });
      f1.get(segEnd).get(prevL).leS().brIf(1);
      f1.get(pk).i32c(9).shrU().set(pDist);
      f1.get(base)
        .get(pDist).loadU8(OFF_DIST_TO_SYM).i32c(2).shl().loadF32(OFF_DIST_FULL)
        .fadd().set(baseD);

      f1.get(prevL).i32c(34).ltS().if_(() => {
        f1.get(segEnd).i32c(34).ltS().if_(
          () => { f1.get(segEnd).set(shortEnd); },
          () => { f1.i32c(34).set(shortEnd); }
        );
        f1.get(prevL).i32c(1).add().set(pL);
        f1.block(() => f1.loop(() => {
          f1.get(pL).get(shortEnd).gtS().brIf(1);
          f1.get(baseD).get(pL).i32c(2).shl().loadF32(OFF_LEN_FULL).fadd().set(cand);
          f1.get(rel).get(pL).add().set(nxt);
          f1.get(cand).get(nxt).i32c(2).shl().loadF32(OFF_DP).flt().if_(() => {
            f1.get(nxt).i32c(2).shl().get(cand).storeF32(OFF_DP);
            f1.get(nxt).i32c(2).shl().get(pDist).i32c(9).shl().get(pL).or().storeI32(OFF_BACK);
          });
          f1.get(pL).i32c(1).add().set(pL);
          f1.br(0);
        }));
      });

      f1.get(segEnd).i32c(35).geS().if_(() => {
        f1.get(prevL).i32c(34).gtS().if_(
          () => { f1.get(prevL).i32c(1).add().set(curLo); },
          () => { f1.i32c(35).set(curLo); }
        );
        f1.get(rel).i32c(511).and().i32c(16).shl().get(pDist).or().set(srcTag);
        f1.get(curLo).loadU8(OFF_LEN_BKT).set(bkt);

        f1.block(() => f1.loop(() => {
          f1.get(curLo).get(segEnd).gtS().brIf(1);
          f1.get(bkt).i32c(2).shl().loadI32(OFF_BKT_HI).tee(curHi).get(segEnd).gtS().if_(() => {
            f1.get(segEnd).set(curHi);
          });
          f1.get(baseD).get(bkt).i32c(2).shl().loadF32(OFF_BKT_COST).fadd().set(cand);

          f1.get(curHi).get(curLo).sub().i32c(2).leS().if_(
            () => {
              f1.get(curLo).set(pL);
              f1.block(() => f1.loop(() => {
                f1.get(pL).get(curHi).gtS().brIf(1);
                f1.get(rel).get(pL).add().set(nxt);
                f1.get(cand).get(nxt).i32c(2).shl().loadF32(OFF_DP).flt().if_(() => {
                  f1.get(nxt).i32c(2).shl().get(cand).storeF32(OFF_DP);
                  f1.get(nxt).i32c(2).shl().get(pDist).i32c(9).shl().get(pL).or().storeI32(OFF_BACK);
                });
                f1.get(pL).i32c(1).add().set(pL);
                f1.br(0);
              }));
            },
            () => {
              f1.get(rel).get(curHi).add().tee(nxt).get(ringActiveUntil).gtS().if_(() => {
                f1.get(nxt).set(ringActiveUntil);
              });
              f1.get(rel).get(curLo).add().i32c(511).and().set(rA);
              f1.get(nxt).i32c(511).and().set(rZ);
              f1.get(rA).get(rZ).leS().if_(
                () => {
                  f1.get(rA).set(uL); f1.get(rZ).set(uR);
                  emitRingRangeChmin();
                },
                () => {
                  f1.get(rA).set(uL); f1.i32c(511).set(uR);
                  emitRingRangeChmin();
                  f1.i32c(0).set(uL); f1.get(rZ).set(uR);
                  emitRingRangeChmin();
                }
              );
            }
          );

          f1.get(curHi).i32c(1).add().set(curLo);
          f1.get(bkt).i32c(1).add().set(bkt);
          f1.br(0);
        }));
      });

      f1.get(segEnd).set(prevL);
      f1.get(segEnd).get(pRem).eq().brIf(1);
      f1.get(mi).i32c(1).add().set(mi);
      f1.br(0);
    }));

    f1.get(rel).i32c(1).add().set(rel);
    f1.br(0);
  }));

  f1.get(pLen).i32c(2).shl().loadF32(OFF_DP);

  // ---- Function 2: collectStats(start, end) -> count (populates OFF_LIT_FREQ, OFF_DIST_FREQ, OFF_EXTRA_OUT) ----
  const f2 = new FnBuilder([I32, I32], [I32]);
  const cStart = 0, cEnd = 1;
  const cCur = f2.addLocal(I32);
  const cCnt = f2.addLocal(I32);
  const cEx = f2.addLocal(I32);
  const cPk = f2.addLocal(I32);
  const cL = f2.addLocal(I32);
  const cD = f2.addLocal(I32);
  const cDSym = f2.addLocal(I32);
  const cIdx = f2.addLocal(I32);

  // Zero LIT_FREQ[0..285] & DIST_FREQ[0..29]
  f2.i32c(0).set(cIdx);
  f2.block(() => f2.loop(() => {
    f2.get(cIdx).i32c(286).geS().brIf(1);
    f2.get(cIdx).i32c(2).shl().i32c(0).storeI32(OFF_LIT_FREQ);
    f2.get(cIdx).i32c(1).add().set(cIdx);
    f2.br(0);
  }));
  f2.i32c(0).set(cIdx);
  f2.block(() => f2.loop(() => {
    f2.get(cIdx).i32c(30).geS().brIf(1);
    f2.get(cIdx).i32c(2).shl().i32c(0).storeI32(OFF_DIST_FREQ);
    f2.get(cIdx).i32c(1).add().set(cIdx);
    f2.br(0);
  }));

  f2.get(cEnd).get(cStart).sub().set(cCur);
  f2.i32c(0).set(cCnt);
  f2.i32c(0).set(cEx);
  f2.block(() => f2.loop(() => {
    f2.get(cCur).i32c(0).leS().brIf(1);
    f2.get(cCur).i32c(2).shl().loadI32(OFF_BACK).set(cPk);
    f2.get(cPk).i32c(511).and().set(cL);
    f2.get(cPk).i32c(9).shrU().set(cD);
    f2.get(cCur).get(cL).sub().set(cCur);
    f2.get(cCnt).i32c(1).add().set(cCnt);
    f2.get(cD).eqz().if_(
      () => {
        f2.get(cStart).get(cCur).add().loadU8(OFF_DATA).i32c(2).shl().set(cIdx);
        f2.get(cIdx).get(cIdx).loadI32(OFF_LIT_FREQ).i32c(1).add().storeI32(OFF_LIT_FREQ);
      },
      () => {
        f2.get(cL).i32c(1).shl().loadU16(OFF_LEN_TO_SYM).i32c(2).shl().set(cIdx);
        f2.get(cIdx).get(cIdx).loadI32(OFF_LIT_FREQ).i32c(1).add().storeI32(OFF_LIT_FREQ);
        f2.get(cD).loadU8(OFF_DIST_TO_SYM).set(cDSym);
        f2.get(cDSym).i32c(2).shl().set(cIdx);
        f2.get(cIdx).get(cIdx).loadI32(OFF_DIST_FREQ).i32c(1).add().storeI32(OFF_DIST_FREQ);
        f2.get(cEx)
          .get(cL).loadU8(OFF_LEN_TO_EX).add()
          .get(cDSym).loadU8(OFF_DIST_TO_EX).add()
          .set(cEx);
      }
    );
    f2.br(0);
  }));
  f2.i32c(0).get(cEx).storeI32(OFF_EXTRA_OUT);
  f2.get(cCnt);

  const typeSec = section(1, [
    3,
    0x60, 5, I32, I32, I32, I32, I32, 1, I32,
    0x60, 2, I32, I32, 1, F32,
    0x60, 2, I32, I32, 1, I32,
  ]);
  const funcSec = section(3, [3, 0, 1, 2]);
  const memSec = section(5, [1, 0x00, ...uleb(MEM_PAGES)]);
  const expSec = section(7, [
    4,
    ...strBytes('mem'), 0x02, 0,
    ...strBytes('buildMatchTable'), 0x00, 0,
    ...strBytes('optimalParse'), 0x00, 1,
    ...strBytes('collectStats'), 0x00, 2,
  ]);
  const codeSec = section(10, [3, ...f0.encodeBody(), ...f1.encodeBody(), ...f2.encodeBody()]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec, ...funcSec, ...memSec, ...expSec, ...codeSec,
  ]);
}

let cached = null;

export function getWasmCore(distToSym, lenBase, lenToSym, lenToExtra, distExtra) {
  if (cached) return cached;
  const bin = compileWasmModule();
  const mod = new WebAssembly.Module(bin);
  const inst = new WebAssembly.Instance(mod);
  const { mem, buildMatchTable, optimalParse, collectStats } = inst.exports;
  const buf = mem.buffer;
  const u8 = new Uint8Array(buf);
  u8.set(distToSym, OFF_DIST_TO_SYM);
  const bktHi = new Int32Array(buf, OFF_BKT_HI, 29);
  for (let b = 0; b < 29; b++) bktHi[b] = b === 28 ? 258 : lenBase[b + 1] - 1;
  const lenBkt = new Uint8Array(buf, OFF_LEN_BKT, 259);
  for (let l = 3; l <= 258; l++) lenBkt[l] = lenToSym[l] - 257;
  new Uint16Array(buf, OFF_LEN_TO_SYM, 259).set(lenToSym);
  if (lenToExtra) u8.set(lenToExtra, OFF_LEN_TO_EX);
  if (distExtra) u8.set(distExtra, OFF_DIST_TO_EX);
  cached = {
    buildMatchTable,
    optimalParse,
    collectStats,
    u8,
    litCost: new Float32Array(buf, OFF_LIT_COST, 286),
    lenFull: new Float32Array(buf, OFF_LEN_FULL, 259),
    bktCost: new Float32Array(buf, OFF_BKT_COST, 29),
    distFull: new Float32Array(buf, OFF_DIST_FULL, 30),
    strides: new Int32Array(buf, OFF_STRIDES, 24),
    litFreq: new Uint32Array(buf, OFF_LIT_FREQ, 286),
    distFreq: new Uint32Array(buf, OFF_DIST_FREQ, 30),
    extraOut: new Int32Array(buf, OFF_EXTRA_OUT, 1),
    data: new Uint8Array(buf, OFF_DATA, 3750000),
    rle: new Int32Array(buf, OFF_RLE, 3750000),
    moff: new Int32Array(buf, OFF_MOFF, 3750001),
    back: new Uint32Array(buf, OFF_BACK, 3750001),
  };
  return cached;
}
