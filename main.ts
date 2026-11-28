import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync } from 'node:zlib';
import { decodePng, encodePng, wrapZlib } from './png.mjs';
import { screenCandidates } from './filters.mjs';
import { deflateOptimal } from './deflate.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function squeeze(rgba, width, height) {
  const cands = screenCandidates(rgba, width, height, 2);
  const primary = cands[0];
  let bestPng = null;

  // Fast L1 fallback safeguard (zero-cost safety net; optimal DEFLATE always beats L5 by >10 KB)
  const z1d = new Uint8Array(deflateSync(primary.raw, { level: 1, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY }));
  bestPng = encodePng(width, height, primary.form, z1d);

  // Deterministic budget scaling (zero wall-clock reads; targets <= 20s Docker 1-CPU = <= 42s cloud gVisor!)
  // For flat palette images, only run a 2nd candidate when it uses a different filter family (since paletteOpt already optimizes slot order!)
  const runList = (primary.form.colourType === 3 && !primary.form.isGreyRamp && cands.length >= 2 && cands[1].family.split('/')[1] !== primary.family.split('/')[1])
    ? cands
    : [primary];
  for (let ci = 0; ci < runList.length; ci++) {
    const c = runList[ci];
    const isSmall = c.raw.length <= 1200000;
    let paletteOpt = null;
    if (c.form.colourType === 3 && c.form.plte && !c.form.isGreyRamp) {
      let canPermute = true, hasFilter2 = false;
      for (let y = 0; y < height; y++) {
        const ft = c.choices[y];
        if (ft === 0) continue;
        if (ft === 2) {
          hasFilter2 = true;
          const off = y * c.rowLen + 1;
          for (let x = 0; x < width; x++) if (c.raw[off + x] !== 0) { canPermute = false; break; }
          if (!canPermute) break;
        } else { canPermute = false; break; }
      }
      if (canPermute) {
        paletteOpt = { nColors: c.form.nColors, plte: c.form.plte, trnsLen: c.form.trns ? c.form.trns.length : 0, canPermute: true, hasFilter2 };
      }
    }
    const isPal = c.form.colourType === 3 && !c.form.isGreyRamp;
    const isTiny = isSmall && c.l9Total <= 35000;
    const isSmallComplex = isSmall && !isTiny;
    const isMediumLarge = !isSmall && c.l9Total <= 80000;
    const palDual = isPal && runList.length > 1;
    const defBytes = deflateOptimal(c.raw, {
      rowLen: c.rowLen,
      bpp: c.form.bpp,
      filterChoices: c.choices,
      structuralCuts: c.structuralCuts,
      maxDepthBT4: isTiny ? (palDual && ci === 0 ? 24 : 48) : (isSmallComplex ? 32 : 20),
      maxChainHC3: isTiny ? (palDual && ci === 0 ? 32 : 64) : (isSmallComplex ? 44 : (isMediumLarge || c.form.bpp === 4 ? 12 : 10)),
      globalIters: (c.form.bpp === 3 && isMediumLarge) ? 2 : 1,
      blockIters: isTiny ? (isPal ? (palDual ? (ci === 0 ? 5 : 12) : 12) : 10) : (isSmallComplex ? 8 : (isMediumLarge || c.form.bpp === 3 ? 5 : 4)),
      twoPassSplit: (isSmall && !(palDual && ci === 0)) || (!isSmall && c.l9Total <= 115000),
      paletteOpt,
    });
    const useRaw = (paletteOpt && paletteOpt.outRaw) ? paletteOpt.outRaw : c.raw;
    const useForm = (paletteOpt && paletteOpt.outPlte) ? { ...c.form, plte: paletteOpt.outPlte } : c.form;
    const zlibStream = wrapZlib(useRaw, defBytes);
    const pngOpt = encodePng(width, height, useForm, zlibStream);
    if (pngOpt.length < bestPng.length) bestPng = pngOpt;
  }
  return bestPng;
}

for (const id of readdirSync(I).sort()) {
  const src = new Uint8Array(readFileSync(join(I, id, 'image.png')));
  const { width, height, rgba } = decodePng(src);
  const out = squeeze(rgba, width, height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), out);
}
