// Inline WebAssembly core v8 for png-squeeze-01:
//   1. buildMatchTable(n, bpp, maxDepthBT4, maxChainHC3, numStrides):
//      - 30-Bucket Distance-Symbol Match Table (BKT_MLEN/BKT_MDIST[0..29]) with O(1) emitRecordMatch!
//        Preserves non-monotonic distance buckets (e.g. dist=bpp beating dist=1, dist=rowLen beating closer rare buckets!)
//      - Forward-ONLY Period-1 RLE & Period-bpp RLE + Dual-Stride 258-Streak Fast Paths (emits BOTH d=1 & d=bpp!)
//      - O(1) Run-Start Hash Chain (HEAD_RS/PREV_RS) + HC3 + Forward-Only Run-End BT4 + 2D stride probes
//      - Emits extra-bit-pruned (ex-6 lossless) buckets sorted by length DESCENDING into MPACK: (ds<<25)|(dist<<9)|len
//   2. optimalParse(start, end):
//      - Per-position live cost-optimal Pareto frontier filter over length-descending buckets (100% exact for non-monotonic distCost!)
//      - 8-Lane Unrolled SIMD128 Direct DP relaxation on disjoint surviving length segments

export const OFF_LIT_COST    = 0;          // 286 x f32
export const OFF_LEN_FULL    = 2048;       // 259 x f32
export const OFF_DIST_FULL   = 4096;       // 30 x f32
export const OFF_STRIDES     = 4352;       // 32 x i32
export const OFF_DIST_TO_SYM = 8192;       // 32769 x u8 (ends 40961)
export const OFF_BKT_MLEN    = 43008;      // 32 x i32 (128 B)
export const OFF_BKT_MDIST   = 43264;      // 32 x i32 (128 B)
export const OFF_EX_MAX      = 43520;      // 16 x i32 (64 B)
export const OFF_FRONT_LEN   = 43648;      // 32 x i32 (128 B)
export const OFF_FRONT_COST  = 43776;      // 32 x f32 (128 B)
export const OFF_FRONT_SHIFT = 43904;      // 32 x i32 (128 B)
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
export const OFF_HEAD_RS     = 1376256;    // 65536 x i32 (256 KiB)
export const OFF_PREV_RS     = 1638400;    // 65536 x i32 (256 KiB)
export const OFF_DATA        = 1966080;    // 3.75 MB (ends 5716080)
export const OFF_RLE         = 5767168;    // 3.75M x i32 (15 MB)
export const OFF_RLEBPP      = 20971520;   // 3.75M x i32 (15 MB)
export const OFF_MOFF        = 36700160;   // 3.75M x i32 (15 MB)
export const OFF_DP          = 52428800;   // 3.75M x f32 (15 MB)
export const OFF_BACK        = 68157440;   // 3.75M x i32 (15 MB)
export const OFF_MPACK       = 83886080;   // 26M x u32 (104 MB)
export const MAX_MPACK       = 26000000;
const MEM_PAGES              = 2944;       // 184 MiB (safe inside 512 MiB Docker)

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
const I64 = 0x7e;
const F32 = 0x7d;
const V128 = 0x7b;
const VOID = 0x40;

function i32x4ConstBytes(a, b, c, d) {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setInt32(0, a, true); dv.setInt32(4, b, true); dv.setInt32(8, c, true); dv.setInt32(12, d, true);
  return [...new Uint8Array(buf)];
}
function f32x4ConstBytes(a, b, c, d) {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setFloat32(0, a, true); dv.setFloat32(4, b, true); dv.setFloat32(8, c, true); dv.setFloat32(12, d, true);
  return [...new Uint8Array(buf)];
}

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
  loadI64U(off = 0) { this.code.push(0x29, 0, ...uleb(off)); return this; }
  i64Eqz() { return this.op(0x50); }
  i64Ctz() { return this.op(0x7a); }
  i64Xor() { return this.op(0x85); }
  i32WrapI64() { return this.op(0xa7); }
  loadF32(off = 0) { this.code.push(0x2a, 2, ...uleb(off)); return this; }
  loadU8(off = 0) { this.code.push(0x2d, 0, ...uleb(off)); return this; }
  loadU16(off = 0) { this.code.push(0x2f, 1, ...uleb(off)); return this; }
  storeI32(off = 0) { this.code.push(0x36, 2, ...uleb(off)); return this; }
  storeF32(off = 0) { this.code.push(0x38, 2, ...uleb(off)); return this; }
  loadV128(off = 0) { this.code.push(0xfd, 0x00, 0, ...uleb(off)); return this; }
  storeV128(off = 0) { this.code.push(0xfd, 0x0b, 0, ...uleb(off)); return this; }
  v128Const(bytes) { this.code.push(0xfd, 0x0c, ...bytes); return this; }
  i32x4Splat() { return this.op(0xfd, 0x11); }
  f32x4Splat() { return this.op(0xfd, 0x13); }
  f32x4Lt() { return this.op(0xfd, 0x43); }
  v128Or() { return this.op(0xfd, 0x50); }
  v128Bitselect() { return this.op(0xfd, 0x52); }
  v128AnyTrue() { return this.op(0xfd, 0x53); }
  i32x4Add() { return this.op(0xfd, 0xae, 0x01); }
  f32x4Add() { return this.op(0xfd, 0xe4, 0x01); }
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
  fle() { return this.op(0x5f); }
  fge() { return this.op(0x60); }
  ctz() { return this.op(0x68); }
  add() { return this.op(0x6a); }
  sub() { return this.op(0x6b); }
  mul() { return this.op(0x6c); }
  divS() { return this.op(0x6d); }
  and() { return this.op(0x71); }
  or() { return this.op(0x72); }
  xor() { return this.op(0x73); }
  shl() { return this.op(0x74); }
  shrU() { return this.op(0x76); }
  fadd() { return this.op(0x92); }
  fsub() { return this.op(0x93); }
  fmin() { return this.op(0x96); }
  fmax() { return this.op(0x97); }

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
  // ---- Function 0: buildMatchTable(n, bpp, maxDepthBT4, maxChainHC3, numStrides, exLimit) -> mPtr ----
  const f0 = new FnBuilder([I32, I32, I32, I32, I32, I32], [I32]);
  const n = 0, bpp = 1, maxDepth = 2, maxHC3 = 3, numStrides = 4, exLimit = 5;
  const i = f0.addLocal(I32);
  const j = f0.addLocal(I32);
  const mPtr = f0.addLocal(I32);
  const rem = f0.addLocal(I32);
  const maxL = f0.addLocal(I32);
  const maxL4 = f0.addLocal(I32);
  const b0 = f0.addLocal(I32);
  const b1 = f0.addLocal(I32);
  const b2 = f0.addLocal(I32);
  const b012 = f0.addLocal(I32);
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
  const rCur = f0.addLocal(I32);
  const rBpp = f0.addLocal(I32);
  const e0 = f0.addLocal(I32);
  const packBpp = f0.addLocal(I32);
  const hRs = f0.addLocal(I32);
  const prevEq = f0.addLocal(I32);
  const usedMask = f0.addLocal(I32);
  const bppSym = f0.addLocal(I32);
  const bppBit = f0.addLocal(I32);
  const ds = f0.addLocal(I32);
  const ex = f0.addLocal(I32);
  const lastEx = f0.addLocal(I32);
  const curExMax = f0.addLocal(I32);
  const pk0 = f0.addLocal(I32);
  const bitK = f0.addLocal(I32);
  const keepSymMask = f0.addLocal(I32);
  const diff64 = f0.addLocal(I64);

  const emitExtendMatch = () => {
    f0.block(() => f0.loop(() => {
      f0.get(l).get(maxL).geS().brIf(1);
      f0.get(cur).get(l).add().loadI64U(OFF_DATA)
        .get(i).get(l).add().loadI64U(OFF_DATA).i64Xor().tee(diff64).i64Eqz().if_(
        () => {
          f0.get(l).i32c(8).add().tee(l).get(maxL).geS().if_(() => {
            f0.get(maxL).set(l);
            f0.br(3);
          });
        },
        () => {
          f0.get(l).get(diff64).i64Ctz().i32WrapI64().i32c(3).shrU().add().tee(l).get(maxL).gtS().if_(() => {
            f0.get(maxL).set(l);
          });
          f0.br(2);
        }
      );
      f0.br(0);
    }));
  };

  // O(1) 30-bucket match recorder!
  const emitRecordMatch = () => {
    f0.get(l).i32c(3).geS().if_(() => {
      f0.get(dist).loadU8(OFF_DIST_TO_SYM).set(ds);
      f0.i32c(1).get(ds).shl().set(bitK);
      f0.get(usedMask).get(bitK).and().eqz().if_(
        () => {
          f0.get(usedMask).get(bitK).or().set(usedMask);
          f0.get(ds).i32c(2).shl().get(l).storeI32(OFF_BKT_MLEN);
          f0.get(ds).i32c(2).shl().get(dist).storeI32(OFF_BKT_MDIST);
        },
        () => {
          f0.get(l).get(ds).i32c(2).shl().loadI32(OFF_BKT_MLEN).gtS().if_(() => {
            f0.get(ds).i32c(2).shl().get(l).storeI32(OFF_BKT_MLEN);
            f0.get(ds).i32c(2).shl().get(dist).storeI32(OFF_BKT_MDIST);
          });
        }
      );
      f0.get(l).get(topLen).gtS().if_(() => { f0.get(l).set(topLen); });
    });
  };

  // Precompute bppSym, bppBit, packBpp, and keepSymMask (d=1, d=bpp, dist<=8, plus primary 2D row-stride buckets!)
  f0.get(bpp).loadU8(OFF_DIST_TO_SYM).set(bppSym);
  f0.i32c(1).get(bppSym).shl().set(bppBit);
  f0.get(bppSym).i32c(25).shl().get(bpp).i32c(9).shl().or().i32c(258).or().set(packBpp);
  f0.i32c(0x3f).set(keepSymMask); // bits 0..5 (dist 1..8)
  f0.i32c(0).set(j);
  f0.block(() => f0.loop(() => {
    f0.get(j).get(numStrides).geS().brIf(1);
    f0.get(keepSymMask)
      .i32c(1).get(j).i32c(2).shl().loadI32(OFF_STRIDES).loadU8(OFF_DIST_TO_SYM).shl()
      .or().set(keepSymMask);
    f0.get(j).i32c(1).add().set(j);
    f0.br(0);
  }));

  // 1a. Precompute Forward-ONLY RLE1[0..n-1]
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

  // 1b. Precompute Forward-ONLY RLE_BPP_FWD[0..n-1] when bpp > 1
  f0.get(bpp).i32c(1).gtS().get(n).get(bpp).gtS().and().if_(() => {
    f0.get(n).i32c(1).sub().set(i);
    f0.block(() => f0.loop(() => {
      f0.get(i).get(n).get(bpp).sub().ltS().brIf(1);
      f0.get(i).i32c(2).shl().get(n).get(i).sub().storeI32(OFF_RLEBPP);
      f0.get(i).i32c(1).sub().set(i);
      f0.br(0);
    }));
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

    // 3.0a Period-1 258-streak fast path:
    // Wait until preceded by max(2, bpp) identical bytes so when bpp > 1, BOTH d=1 AND d=bpp are emitted for the ENTIRE streak!
    f0.get(i).get(bpp).geS().get(i).i32c(2).geS().and().if_(() => {
      f0.get(i).loadU8(OFF_DATA).tee(b0).get(i).i32c(1).sub().loadU8(OFF_DATA).eq().if_(() => {
        f0.get(b0).get(i).i32c(2).sub().loadU8(OFF_DATA).eq().if_(() => {
          f0.get(rCur).i32c(261).geS().if_(() => {
            f0.i32c(1).set(prevEq);
            f0.get(bpp).i32c(1).gtS().if_(() => {
              f0.get(i).get(bpp).sub().i32c(2).shl().loadI32(OFF_RLE).get(rCur).get(bpp).add().ne().if_(() => {
                f0.i32c(0).set(prevEq);
              });
            });
            f0.get(prevEq).if_(() => {
              f0.get(i).get(rCur).add().i32c(260).sub().set(runEnd);
              f0.block(() => f0.loop(() => {
                f0.get(i).get(runEnd).geS().brIf(1);
                f0.get(i).i32c(2).shl().get(mPtr).storeI32(OFF_MOFF);
                f0.get(mPtr).i32c(2).add().i32c(MAX_MPACK).ltS().if_(() => {
                  f0.get(mPtr).i32c(2).shl().i32c((1 << 9) | 258).storeI32(OFF_MPACK);
                  f0.get(mPtr).i32c(1).add().set(mPtr);
                  f0.get(bpp).i32c(1).gtS().if_(() => {
                    f0.get(mPtr).i32c(2).shl().get(packBpp).storeI32(OFF_MPACK);
                    f0.get(mPtr).i32c(1).add().set(mPtr);
                  });
                });
                f0.get(i).i32c(1).add().set(i);
                f0.br(0);
              }));
              f0.br(5);
            });
          });
        });
      });
    });

    // 3.0b Period-bpp 258-streak fast path (emits d=bpp AND d=1 if constant!)
    f0.i32c(0).set(rBpp);
    f0.get(bpp).i32c(1).gtS().if_(() => {
      f0.get(i).i32c(2).shl().loadI32(OFF_RLEBPP).set(rBpp);
      f0.get(rBpp).i32c(261).geS().get(i).get(bpp).i32c(2).mul().geS().and().if_(() => {
        f0.get(i).get(bpp).i32c(2).mul().sub().i32c(2).shl().loadI32(OFF_RLEBPP)
          .get(rBpp).get(bpp).i32c(2).mul().add().geS().if_(() => {
          f0.get(i).get(rBpp).add().i32c(260).sub().set(runEnd);
          f0.block(() => f0.loop(() => {
            f0.get(i).get(runEnd).geS().brIf(1);
            f0.get(i).i32c(2).shl().get(mPtr).storeI32(OFF_MOFF);
            f0.get(mPtr).i32c(2).add().i32c(MAX_MPACK).ltS().if_(() => {
              f0.get(mPtr).i32c(2).shl().get(packBpp).storeI32(OFF_MPACK);
              f0.get(mPtr).i32c(1).add().set(mPtr);
              f0.get(i).i32c(2).shl().loadI32(OFF_RLE).i32c(258).geS()
                .get(i).loadU8(OFF_DATA).get(i).i32c(1).sub().loadU8(OFF_DATA).eq().and().if_(() => {
                f0.get(mPtr).i32c(2).shl().i32c((1 << 9) | 258).storeI32(OFF_MPACK);
                f0.get(mPtr).i32c(1).add().set(mPtr);
              });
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

    f0.get(i).loadI32U(OFF_DATA).i32c(0x00ffffff).and().tee(b012);
    f0.i32c(255).and().set(b0);
    f0.get(b012).i32c(8).shrU().i32c(255).and().set(b1);
    f0.get(b012).i32c(16).shrU().set(b2);
    // Multiplicative Fibonacci 24-bit -> 16-bit hash: eliminates mod-31 signed-residual collisions!
    f0.get(b012).i32c(-1640531527).mul().i32c(16).shrU().set(h3);

    f0.get(i).i32c(32768).sub().tee(minPos).i32c(0).ltS().if_(() => {
      f0.i32c(0).set(minPos);
    });

    f0.i32c(2).set(topLen);
    f0.i32c(0).set(usedMask);

    // 3a. 2D stride probes (single i32 3-byte prefix test!)
    f0.i32c(0).set(j);
    f0.block(() => f0.loop(() => {
      f0.get(j).get(numStrides).geS().brIf(1);
      f0.get(j).i32c(2).shl().loadI32(OFF_STRIDES).set(dist);
      f0.get(dist).get(i).gtS().brIf(1);
      f0.get(i).get(dist).sub().set(cur);
      f0.get(cur).loadI32U(OFF_DATA).get(b012).xor().i32c(0x00ffffff).and().eqz().if_(() => {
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
      // After probing d=1 (j=0 for bpp=1) and d=bpp (j=1 for bpp>1), if either hit maxL (258), no larger stride can beat ex=0!
      f0.get(j).get(bpp).i32c(1).gtS().eq().get(topLen).get(maxL).eq().and().brIf(1);
      f0.get(j).i32c(1).add().set(j);
      f0.br(0);
    }));

    // 3a.5 O(1) Run-Start Hash Chain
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

    f0.get(bpp).i32c(1).gtS().get(rCur).i32c(4).ltS().and().get(rBpp).i32c(8).geS().and().if_(() => {
      f0.i32c(0).set(prevEq);
      f0.get(i).get(bpp).geS().if_(() => {
        f0.get(i).get(bpp).sub().i32c(2).shl().loadI32(OFF_RLEBPP).get(rBpp).get(bpp).add().eq().if_(() => {
          f0.i32c(1).set(prevEq);
        });
      });
      f0.get(prevEq).eqz().if_(() => {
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

    // 3b. HC3: ALWAYS insert into HEAD3; skip search only if d=1 or d=bpp already has len >= 4
    f0.get(h3).i32c(2).shl().loadI32(OFF_HEAD3).set(cur);
    f0.get(i).i32c(65535).and().i32c(2).shl()
      .get(cur).storeI32(OFF_PREV3);
    f0.get(h3).i32c(2).shl().get(i).storeI32(OFF_HEAD3);
    f0.i32c(0).set(prevEq);
    f0.get(usedMask).i32c(1).and().if_(() => {
      f0.i32c(0).loadI32(OFF_BKT_MLEN).i32c(4).geS().if_(() => { f0.i32c(1).set(prevEq); });
    });
    f0.get(prevEq).eqz().get(usedMask).get(bppBit).and().and().if_(() => {
      f0.get(bppSym).i32c(2).shl().loadI32(OFF_BKT_MLEN).i32c(4).geS().if_(() => { f0.i32c(1).set(prevEq); });
    });
    f0.get(prevEq).eqz().if_(() => {
      f0.get(maxHC3).set(steps);
      f0.block(() => f0.loop(() => {
        f0.get(cur).get(minPos).ltS().brIf(1);
        f0.get(steps).i32c(0).leS().brIf(1);
        f0.get(steps).i32c(1).sub().set(steps);
        f0.get(cur).loadI32U(OFF_DATA).get(b012).xor().i32c(0x00ffffff).and().eqz().if_(() => {
          f0.get(i).get(cur).sub().set(dist);
          f0.i32c(3).set(l);
          emitExtendMatch();
          emitRecordMatch();
          f0.get(l).get(maxL).eq().if_(() => {
            f0.get(dist).i32c(4).leS().brIf(3);
          });
        });
        f0.get(cur).i32c(65535).and().i32c(2).shl().loadI32(OFF_PREV3).set(cur);
        f0.br(0);
      }));
    });

    // 3c. Forward-Only Dual-Stride Run-End BT4 (skip only if d=1 or d=bpp already hit maxL!)
    f0.get(rem).i32c(4).geS().if_(() => {
      f0.i32c(0).set(h4);
      f0.get(topLen).get(maxL).eq().if_(() => {
        f0.get(usedMask).i32c(1).and().if_(() => {
          f0.i32c(0).loadI32(OFF_BKT_MLEN).get(maxL).eq().if_(() => { f0.i32c(-1).set(h4); });
        });
        f0.get(usedMask).get(bppBit).and().if_(() => {
          f0.get(bppSym).i32c(2).shl().loadI32(OFF_BKT_MLEN).get(maxL).eq().if_(() => { f0.i32c(-1).set(h4); });
        });
      });

      f0.get(h4).i32c(0).geS().if_(() => {
        f0.get(rCur).i32c(4).geS().get(rCur).get(maxL).ltS().and().if_(
          () => {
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

          f0.get(rCur).i32c(4).geS().get(l).get(rCur).ltS().and().if_(() => {
            f0.get(cur).loadU8(OFF_DATA).get(b0).eq().if_(() => {
              f0.get(cur).i32c(2).shl().loadI32(OFF_RLE).set(k);
              f0.get(k).get(rCur).gtS().if_(() => { f0.get(rCur).set(k); });
              f0.get(k).get(maxL).gtS().if_(() => { f0.get(maxL).set(k); });
              f0.get(k).get(l).gtS().if_(() => { f0.get(k).set(l); });
            });
          });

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

    // 3d. Emit active distance buckets via i32.ctz bit-scan, sorted by length DESCENDING (lossless ex-6 filter!)
    f0.get(usedMask).i32c(0).ne().get(mPtr).i32c(30).add().i32c(MAX_MPACK).ltS().and().if_(() => {
      f0.get(mPtr).set(e0); // start of this position's MPACK slice
      f0.i32c(-1).set(lastEx);
      f0.i32c(0).set(curExMax);
      f0.get(usedMask).set(bitK);
      f0.block(() => f0.loop(() => {
        f0.get(bitK).eqz().brIf(1);
        f0.get(bitK).ctz().set(ds);
        f0.get(bitK).get(bitK).i32c(1).sub().and().set(bitK);
        f0.get(ds).loadU8(OFF_DIST_TO_EX).set(ex);
        f0.block(() => f0.loop(() => {
          f0.get(lastEx).get(ex).geS().brIf(1);
          f0.get(lastEx).i32c(1).add().tee(lastEx).i32c(2).shl().get(curExMax).storeI32(OFF_EX_MAX);
          f0.br(0);
        }));
        f0.get(ds).i32c(2).shl().loadI32(OFF_BKT_MLEN).set(l);
        f0.i32c(0).set(k);
        f0.get(l).get(curExMax).gtS().if_(() => {
          f0.i32c(1).set(k);
          f0.get(l).set(curExMax);
          f0.get(ex).i32c(2).shl().get(l).storeI32(OFF_EX_MAX);
        });
        f0.get(k).eqz().if_(() => {
          f0.get(keepSymMask).i32c(1).get(ds).shl().and().i32c(0).ne().if_(
            () => { f0.i32c(1).set(k); },
            () => {
              f0.get(ex).get(exLimit).ltS().if_(
                () => { f0.i32c(1).set(k); },
                () => {
                  f0.get(l).get(ex).get(exLimit).sub().i32c(2).shl().loadI32(OFF_EX_MAX).gtS().if_(() => {
                    f0.i32c(1).set(k);
                  });
                }
              );
            }
          );
        });
        f0.get(k).if_(() => {
          f0.get(ds).i32c(25).shl()
            .get(ds).i32c(2).shl().loadI32(OFF_BKT_MDIST).i32c(9).shl().or()
            .get(l).or().set(pk0);
          // Insertion sort into OFF_MPACK[e0 .. mPtr] by length DESCENDING (stable on equal len -> smaller ds first!)
          f0.get(mPtr).set(j);
          f0.block(() => f0.loop(() => {
            f0.get(j).get(e0).leS().brIf(1);
            f0.get(j).i32c(1).sub().i32c(2).shl().loadI32(OFF_MPACK).tee(posSlot).i32c(511).and().get(l).geS().brIf(1);
            f0.get(j).i32c(2).shl().get(posSlot).storeI32(OFF_MPACK);
            f0.get(j).i32c(1).sub().set(j);
            f0.br(0);
          }));
          f0.get(j).i32c(2).shl().get(pk0).storeI32(OFF_MPACK);
          f0.get(mPtr).i32c(1).add().set(mPtr);
        });
        f0.br(0);
      }));
    });

    f0.get(i).i32c(1).add().set(i);
    f0.br(0);
  }));

  f0.get(n).i32c(2).shl().get(mPtr).storeI32(OFF_MOFF);
  f0.get(mPtr);

  // ---- Function 1: optimalParse(start, end) -> totalDpBits (f32) ----
  // 100% Exact Bucket-Match Cost-Pareto Filter + 8-Lane Unrolled SIMD128 Direct DP
  const f1 = new FnBuilder([I32, I32], [F32]);
  const pStart = 0, pEnd = 1;
  const pLen = f1.addLocal(I32);
  const rel = f1.addLocal(I32);
  const relBytes = f1.addLocal(I32);
  const pos = f1.addLocal(I32);
  const pRem = f1.addLocal(I32);
  const mStart = f1.addLocal(I32);
  const mEnd = f1.addLocal(I32);
  const mi = f1.addLocal(I32);
  const pk = f1.addLocal(I32);
  const pk2 = f1.addLocal(I32);
  const segEnd = f1.addLocal(I32);
  const prevL = f1.addLocal(I32);
  const distShift = f1.addLocal(I32);
  const pL = f1.addLocal(I32);
  const nxt = f1.addLocal(I32);
  const addr = f1.addLocal(I32);
  const lAddr = f1.addLocal(I32);
  const lEnd8 = f1.addLocal(I32);
  const lEnd4 = f1.addLocal(I32);
  const fCnt = f1.addLocal(I32);
  const fi = f1.addLocal(I32);
  const mCnt = f1.addLocal(I32);
  const base = f1.addLocal(F32);
  const lc = f1.addLocal(F32);
  const baseD = f1.addLocal(F32);
  const cand = f1.addLocal(F32);
  const dCost = f1.addLocal(F32);
  const dCost2 = f1.addLocal(F32);
  const minDC = f1.addLocal(F32);
  const minGlobalDC = f1.addLocal(F32);
  const vInf = f1.addLocal(V128);
  const v0123 = f1.addLocal(V128);
  const v4567 = f1.addLocal(V128);
  const v8888 = f1.addLocal(V128);
  const vBaseD = f1.addLocal(V128);
  const vBasePack0 = f1.addLocal(V128);
  const vBasePack1 = f1.addLocal(V128);
  const vCand0 = f1.addLocal(V128);
  const vDp0 = f1.addLocal(V128);
  const vMask0 = f1.addLocal(V128);
  const vCand1 = f1.addLocal(V128);
  const vDp1 = f1.addLocal(V128);
  const vMask1 = f1.addLocal(V128);
  const vPack = f1.addLocal(V128);

  f1.get(pEnd).get(pStart).sub().set(pLen);
  f1.i32c(120).loadF32(OFF_DIST_FULL).set(minGlobalDC);

  // SIMD128 init DP[0..pLen+4] = 1e30, then DP[0] = 0
  f1.v128Const(f32x4ConstBytes(1e30, 1e30, 1e30, 1e30)).set(vInf);
  f1.v128Const(i32x4ConstBytes(0, 1, 2, 3)).set(v0123);
  f1.v128Const(i32x4ConstBytes(4, 5, 6, 7)).set(v4567);
  f1.v128Const(i32x4ConstBytes(8, 8, 8, 8)).set(v8888);

  f1.i32c(0).set(addr);
  f1.get(pLen).i32c(4).add().i32c(2).shl().set(lEnd4);
  f1.block(() => f1.loop(() => {
    f1.get(addr).get(lEnd4).geS().brIf(1);
    f1.get(addr).get(vInf).storeV128(OFF_DP);
    f1.get(addr).i32c(16).add().set(addr);
    f1.br(0);
  }));
  f1.i32c(0).f32c(0).storeF32(OFF_DP);

  f1.i32c(0).set(rel);
  f1.block(() => f1.loop(() => {
    f1.get(rel).get(pLen).geS().brIf(1);

    f1.get(rel).i32c(2).shl().tee(relBytes).loadF32(OFF_DP).set(base);
    f1.get(pStart).get(rel).add().set(pos);
    f1.get(pLen).get(rel).sub().set(pRem);

    // Literal transition
    f1.get(base).get(pos).loadU8(OFF_DATA).i32c(2).shl().loadF32(OFF_LIT_COST).fadd().set(lc);
    f1.get(relBytes).i32c(4).add().set(nxt);
    f1.get(lc).get(nxt).loadF32(OFF_DP).flt().if_(() => {
      f1.get(nxt).get(lc).storeF32(OFF_DP);
      f1.get(nxt).i32c(1).storeI32(OFF_BACK);
    });

    f1.get(pos).i32c(2).shl().loadI32(OFF_MOFF).set(mStart);
    f1.get(pos).i32c(1).add().i32c(2).shl().loadI32(OFF_MOFF).set(mEnd);
    f1.get(mEnd).get(mStart).sub().set(mCnt);

    // 258-streak O(1) fast path (exact: requires pRem >= 516 & pos+258 identical mPack so border-bridging rowLen matches stay exact!)
    f1.get(mCnt).i32c(1).geS().get(mCnt).i32c(2).leS().and().get(pRem).i32c(516).geS().and().if_(() => {
      f1.get(mStart).i32c(2).shl().loadI32(OFF_MPACK).tee(pk).i32c(511).and().i32c(258).eq().if_(() => {
        f1.get(pos).i32c(258).add().i32c(2).shl().loadI32(OFF_MOFF).set(mi);
        f1.get(pos).i32c(259).add().i32c(2).shl().loadI32(OFF_MOFF).get(mi).sub().get(mCnt).eq().if_(() => {
          f1.get(mi).i32c(2).shl().loadI32(OFF_MPACK).get(pk).eq().if_(() => {
            f1.get(pk).i32c(25).shrU().i32c(2).shl().loadF32(OFF_DIST_FULL).set(dCost);
            f1.get(mCnt).i32c(2).eq().if_(() => {
              f1.get(mStart).i32c(1).add().i32c(2).shl().loadI32(OFF_MPACK).set(pk2);
              f1.get(pk2).i32c(511).and().i32c(258).eq().if_(() => {
                f1.get(pk2).i32c(25).shrU().i32c(2).shl().loadF32(OFF_DIST_FULL).tee(dCost2).get(dCost).flt().if_(() => {
                  f1.get(dCost2).set(dCost);
                  f1.get(pk2).set(pk);
                });
              });
            });
            f1.get(base).get(dCost).fadd().i32c(258 * 4).loadF32(OFF_LEN_FULL).fadd().set(cand);
            f1.get(relBytes).i32c(258 * 4).add().set(nxt);
            f1.get(cand).get(nxt).loadF32(OFF_DP).flt().if_(() => {
              f1.get(nxt).get(cand).storeF32(OFF_DP);
              f1.get(nxt).get(pk).i32c(0x01ffffff).and().storeI32(OFF_BACK);
            });
            f1.get(rel).i32c(1).add().set(rel);
            f1.br(4);
          });
        });
      });
    });

    // Helper to relax lengths [pL..segEnd] with (baseD, distShift) using 8-lane SIMD128 + scalar tail
    const emitRelaxRange = () => {
      // SIMD128 relaxation when >= 4 lengths in segment (vBasePack0/1 hoisted with v8888 increment!)
      f1.get(pL).i32c(3).add().get(segEnd).leS().if_(() => {
        f1.get(baseD).f32x4Splat().set(vBaseD);
        f1.get(distShift).get(pL).add().i32x4Splat().tee(vPack).get(v0123).i32x4Add().set(vBasePack0);
        f1.get(vPack).get(v4567).i32x4Add().set(vBasePack1);
        f1.get(pL).i32c(2).shl().set(lAddr);
        f1.get(relBytes).get(lAddr).add().set(addr);
        f1.get(segEnd).i32c(7).sub().i32c(2).shl().set(lEnd8);
        f1.get(segEnd).i32c(3).sub().i32c(2).shl().set(lEnd4);

        f1.block(() => f1.loop(() => {
          f1.get(lAddr).get(lEnd8).gtS().brIf(1);
          f1.get(vBaseD).get(lAddr).loadV128(OFF_LEN_FULL).f32x4Add().set(vCand0);
          f1.get(addr).loadV128(OFF_DP).set(vDp0);
          f1.get(vCand0).get(vDp0).f32x4Lt().set(vMask0);
          f1.get(vBaseD).get(lAddr).loadV128(OFF_LEN_FULL + 16).f32x4Add().set(vCand1);
          f1.get(addr).loadV128(OFF_DP + 16).set(vDp1);
          f1.get(vCand1).get(vDp1).f32x4Lt().set(vMask1);

          f1.get(vMask0).get(vMask1).v128Or().v128AnyTrue().if_(() => {
            f1.get(vMask0).v128AnyTrue().if_(() => {
              f1.get(addr).get(vCand0).get(vDp0).get(vMask0).v128Bitselect().storeV128(OFF_DP);
              f1.get(addr)
                .get(vBasePack0)
                .get(addr).loadV128(OFF_BACK).get(vMask0).v128Bitselect()
                .storeV128(OFF_BACK);
            });
            f1.get(vMask1).v128AnyTrue().if_(() => {
              f1.get(addr).get(vCand1).get(vDp1).get(vMask1).v128Bitselect().storeV128(OFF_DP + 16);
              f1.get(addr)
                .get(vBasePack1)
                .get(addr).loadV128(OFF_BACK + 16).get(vMask1).v128Bitselect()
                .storeV128(OFF_BACK + 16);
            });
          });
          f1.get(vBasePack0).get(v8888).i32x4Add().set(vBasePack0);
          f1.get(vBasePack1).get(v8888).i32x4Add().set(vBasePack1);
          f1.get(lAddr).i32c(32).add().set(lAddr);
          f1.get(addr).i32c(32).add().set(addr);
          f1.br(0);
        }));

        f1.get(lAddr).get(lEnd4).leS().if_(() => {
          f1.get(vBaseD).get(lAddr).loadV128(OFF_LEN_FULL).f32x4Add().set(vCand0);
          f1.get(addr).loadV128(OFF_DP).set(vDp0);
          f1.get(vCand0).get(vDp0).f32x4Lt().tee(vMask0).v128AnyTrue().if_(() => {
            f1.get(addr).get(vCand0).get(vDp0).get(vMask0).v128Bitselect().storeV128(OFF_DP);
            f1.get(addr)
              .get(vBasePack0)
              .get(addr).loadV128(OFF_BACK).get(vMask0).v128Bitselect()
              .storeV128(OFF_BACK);
          });
          f1.get(lAddr).i32c(16).add().set(lAddr);
          f1.get(addr).i32c(16).add().set(addr);
        });

        f1.get(lAddr).i32c(2).shrU().set(pL);
      });

      // Scalar tail
      f1.block(() => f1.loop(() => {
        f1.get(pL).get(segEnd).gtS().brIf(1);
        f1.get(baseD).get(pL).i32c(2).shl().loadF32(OFF_LEN_FULL).fadd().set(cand);
        f1.get(relBytes).get(pL).i32c(2).shl().add().set(nxt);
        f1.get(cand).get(nxt).loadF32(OFF_DP).flt().if_(() => {
          f1.get(nxt).get(cand).storeF32(OFF_DP);
          f1.get(nxt).get(distShift).get(pL).or().storeI32(OFF_BACK);
        });
        f1.get(pL).i32c(1).add().set(pL);
        f1.br(0);
      }));
    };

    // Fast bypass when mCnt <= 1, OR when longest bucket (mStart) already achieves minGlobalDC (fCnt == 1 guaranteed!)
    f1.get(mCnt).i32c(0).eq().if_(() => {
      f1.get(rel).i32c(1).add().set(rel);
      f1.br(1);
    });
    f1.get(mStart).i32c(2).shl().loadI32(OFF_MPACK).set(pk);
    f1.get(pk).i32c(25).shrU().i32c(2).shl().loadF32(OFF_DIST_FULL).set(dCost);
    f1.get(mCnt).i32c(1).eq().get(dCost).get(minGlobalDC).fle().or().if_(() => {
      f1.get(pk).i32c(511).and().set(segEnd);
      f1.get(segEnd).get(pRem).gtS().if_(() => { f1.get(pRem).set(segEnd); });
      f1.get(segEnd).i32c(3).geS().if_(() => {
        f1.get(base).get(dCost).fadd().set(baseD);
        f1.get(pk).i32c(0x01fffe00).and().set(distShift);
        // Exact lossless 258-streak fast path when segEnd == 258 & pRem >= 516
        f1.get(segEnd).i32c(258).eq().get(pRem).i32c(516).geS().and().if_(() => {
          f1.get(pos).i32c(258).add().i32c(2).shl().loadI32(OFF_MOFF).set(mi);
          f1.get(pos).i32c(259).add().i32c(2).shl().loadI32(OFF_MOFF).get(mi).sub().get(mCnt).eq().if_(() => {
            f1.get(mi).i32c(2).shl().loadI32(OFF_MPACK).get(pk).eq().if_(() => {
              f1.get(baseD).i32c(258 * 4).loadF32(OFF_LEN_FULL).fadd().set(cand);
              f1.get(relBytes).i32c(258 * 4).add().set(nxt);
              f1.get(cand).get(nxt).loadF32(OFF_DP).flt().if_(() => {
                f1.get(nxt).get(cand).storeF32(OFF_DP);
                f1.get(nxt).get(distShift).i32c(258).or().storeI32(OFF_BACK);
              });
              f1.get(rel).i32c(1).add().set(rel);
              f1.br(5);
            });
          });
        });
        f1.i32c(3).set(pL);
        emitRelaxRange();
      });
      f1.get(rel).i32c(1).add().set(rel);
      f1.br(1);
    });

    // Step 1: Build exact live cost-optimal Pareto frontier from length-descending buckets!
    f1.i32c(0).set(fCnt);
    f1.f32c(1e30).set(minDC);
    f1.get(mStart).set(mi);
    f1.block(() => f1.loop(() => {
      f1.get(mi).get(mEnd).geS().brIf(1);
      f1.get(mi).i32c(2).shl().loadI32(OFF_MPACK).set(pk);
      f1.get(pk).i32c(25).shrU().i32c(2).shl().loadF32(OFF_DIST_FULL).set(dCost);
      f1.get(dCost).get(minDC).flt().if_(() => {
        f1.get(pk).i32c(511).and().set(segEnd);
        f1.get(segEnd).get(pRem).gtS().if_(() => { f1.get(pRem).set(segEnd); });
        f1.get(segEnd).i32c(3).geS().if_(() => {
          f1.get(dCost).set(minDC);
          // If same clamped segEnd as previous frontier entry, overwrite it (strictly cheaper!)
          f1.get(fCnt).i32c(0).gtS().if_(
            () => {
              f1.get(fCnt).i32c(1).sub().i32c(2).shl().loadI32(OFF_FRONT_LEN).get(segEnd).eq().if_(
                () => {
                  f1.get(fCnt).i32c(1).sub().i32c(2).shl().set(nxt);
                  f1.get(nxt).get(base).get(dCost).fadd().storeF32(OFF_FRONT_COST);
                  f1.get(nxt).get(pk).i32c(0x01fffe00).and().storeI32(OFF_FRONT_SHIFT);
                },
                () => {
                  f1.get(fCnt).i32c(2).shl().set(nxt);
                  f1.get(nxt).get(segEnd).storeI32(OFF_FRONT_LEN);
                  f1.get(nxt).get(base).get(dCost).fadd().storeF32(OFF_FRONT_COST);
                  f1.get(nxt).get(pk).i32c(0x01fffe00).and().storeI32(OFF_FRONT_SHIFT);
                  f1.get(fCnt).i32c(1).add().set(fCnt);
                }
              );
            },
            () => {
              f1.i32c(0).get(segEnd).storeI32(OFF_FRONT_LEN);
              f1.i32c(0).get(base).get(dCost).fadd().storeF32(OFF_FRONT_COST);
              f1.i32c(0).get(pk).i32c(0x01fffe00).and().storeI32(OFF_FRONT_SHIFT);
              f1.i32c(1).set(fCnt);
            }
          );
          // Once minDC reaches global minimum distance cost, no shorter bucket can ever enter the frontier!
          f1.get(dCost).get(minGlobalDC).fle().brIf(3);
        });
      });
      f1.get(mi).i32c(1).add().set(mi);
      f1.br(0);
    }));

    // Generalized 258-streak fast path for ANY mCnt (keep pRem >= 516 + pos+258 when dCost > minGlobalDC so cheaper d=1/bpp switches stay exact!)
    f1.get(fCnt).i32c(1).eq().get(pRem).i32c(516).geS().and().if_(() => {
      f1.i32c(0).loadI32(OFF_FRONT_LEN).i32c(258).eq().if_(() => {
        f1.get(pos).i32c(258).add().i32c(2).shl().loadI32(OFF_MOFF).set(mi);
        f1.get(pos).i32c(259).add().i32c(2).shl().loadI32(OFF_MOFF).get(mi).sub().get(mCnt).eq().if_(() => {
          f1.get(mi).i32c(2).shl().loadI32(OFF_MPACK).get(mStart).i32c(2).shl().loadI32(OFF_MPACK).eq().if_(() => {
            f1.i32c(0).loadF32(OFF_FRONT_COST).i32c(258 * 4).loadF32(OFF_LEN_FULL).fadd().set(cand);
            f1.get(relBytes).i32c(258 * 4).add().set(nxt);
            f1.get(cand).get(nxt).loadF32(OFF_DP).flt().if_(() => {
              f1.get(nxt).get(cand).storeF32(OFF_DP);
              f1.get(nxt).i32c(0).loadI32(OFF_FRONT_SHIFT).i32c(258).or().storeI32(OFF_BACK);
            });
            f1.get(rel).i32c(1).add().set(rel);
            f1.br(4);
          });
        });
      });
    });

    // Step 2: Walk frontier from shortest (fCnt-1) up to longest (0) on disjoint segments using 8-lane SIMD128!
    f1.i32c(2).set(prevL);
    f1.get(fCnt).i32c(1).sub().set(fi);
    f1.block(() => f1.loop(() => {
      f1.get(fi).i32c(0).ltS().brIf(1);
      f1.get(fi).i32c(2).shl().set(nxt);
      f1.get(nxt).loadI32(OFF_FRONT_LEN).set(segEnd);
      f1.get(nxt).loadF32(OFF_FRONT_COST).set(baseD);
      f1.get(nxt).loadI32(OFF_FRONT_SHIFT).set(distShift);

      f1.get(prevL).i32c(1).add().set(pL);
      emitRelaxRange();

      f1.get(segEnd).set(prevL);
      f1.get(fi).i32c(1).sub().set(fi);
      f1.br(0);
    }));

    f1.get(rel).i32c(1).add().set(rel);
    f1.br(0);
  }));

  f1.get(pLen).i32c(2).shl().loadF32(OFF_DP);

  // ---- Function 2: collectStats(start, end) -> count ----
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
    0x60, 6, I32, I32, I32, I32, I32, I32, 1, I32,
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
    distFull: new Float32Array(buf, OFF_DIST_FULL, 31),
    strides: new Int32Array(buf, OFF_STRIDES, 32),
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
