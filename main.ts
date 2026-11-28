import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { decodePng, encodePng, wrapZlib } from './png.mjs';
import { screenCandidates } from './filters.mjs';
import { deflateOptimal } from './deflate.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let detWorkUnits = 0;

function squeeze(rgba, width, height) {
  const cands = screenCandidates(rgba, width, height, 2);
  const primary = cands[0];
  let bestPng = null;

  // Deterministic <42% wall-budget scaling with deterministic set-wide work cap (zero wall-clock reads!)
  // High-ROI pts/ms allocation: tiny high-weight 1-bpp images (25-49 pts/B) get deep search; huge photos stay fast.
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
    const isHugePhoto = !isSmall && c.l9Total > 125000;
    const palDual = isPal && runList.length > 1;
    const tightBudget = detWorkUnits >= 36;
    const heavyBudget = detWorkUnits >= 28;
    let maxDepthBT4 = isTiny ? (palDual && ci === 0 ? 18 : 22) : (isSmallComplex ? 18 : (isHugePhoto ? 10 : 14));
    let maxChainHC3 = isTiny ? (palDual && ci === 0 ? 18 : 24) : (isSmallComplex ? 16 : (isHugePhoto ? 5 : 7));
    let blockIters = isTiny ? (palDual && ci === 0 ? 4 : 7) : (isSmallComplex ? 5 : (isHugePhoto ? 3 : 4));
    let twoPassSplit = isTiny && !(palDual && ci === 0);
    if (tightBudget && !isTiny) {
      maxDepthBT4 = Math.min(maxDepthBT4, 10);
      maxChainHC3 = Math.min(maxChainHC3, 5);
      blockIters = Math.min(blockIters, 3);
      twoPassSplit = false;
    } else if (heavyBudget && !isSmall) {
      maxDepthBT4 = Math.min(maxDepthBT4, 12);
      maxChainHC3 = Math.min(maxChainHC3, 5);
      blockIters = Math.min(blockIters, 3);
      twoPassSplit = false;
    }
    detWorkUnits += (c.raw.length / 1000000) * (1 + Math.min(3.5, c.l9Total / 120000));
    const defBytes = deflateOptimal(c.raw, {
      rowLen: c.rowLen,
      bpp: c.form.bpp,
      filterChoices: c.choices,
      structuralCuts: c.structuralCuts,
      maxDepthBT4,
      maxChainHC3,
      globalIters: 1,
      blockIters,
      twoPassSplit,
      paletteOpt,
    });
    const useRaw = (paletteOpt && paletteOpt.outRaw) ? paletteOpt.outRaw : c.raw;
    const useForm = (paletteOpt && paletteOpt.outPlte) ? { ...c.form, plte: paletteOpt.outPlte } : c.form;
    const zlibStream = wrapZlib(useRaw, defBytes);
    const pngOpt = encodePng(width, height, useForm, zlibStream);
    if (bestPng === null || pngOpt.length < bestPng.length) bestPng = pngOpt;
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
