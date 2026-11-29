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
  const runDualPal = primary.form.colourType === 3 && !primary.form.isGreyRamp && cands.length >= 2 && cands[1].family.split('/')[1] !== primary.family.split('/')[1];
  const runList = runDualPal ? cands : [primary];
  for (let ci = 0; ci < runList.length; ci++) {
    const c = runList[ci];
    const isSmall = c.raw.length <= 1200000;
    let paletteOpt = null;
    if (c.form.colourType === 3 && c.form.plte && !c.form.isGreyRamp && !c.form.isScanlinePal) {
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
    const isTiny = isSmall && c.l9Total <= 38000;
    const isSmallComplex = isSmall && !isTiny;
    const isMedPhoto = !isSmall && c.l9Total > 110000 && c.l9Total <= 185000;
    const isMassivePhoto = !isSmall && c.l9Total > 185000;
    const palDual = isPal && runList.length > 1;
    const tightBudget = detWorkUnits >= 26;
    const heavyBudget = detWorkUnits >= 18;
    const isLightRGB = !isSmall && c.l9Total <= 80000;
    let maxDepthBT4 = isTiny ? (palDual && ci === 0 ? 24 : 44) : (isSmallComplex ? 14 : (isMassivePhoto ? 9 : (isMedPhoto ? 10 : (isLightRGB ? 13 : 11))));
    let maxChainHC3 = isTiny ? (palDual && ci === 0 ? 24 : 40) : (isSmallComplex ? 8 : (isMassivePhoto ? 4 : (isMedPhoto ? 5 : (isLightRGB ? 7 : 6))));
    let globalIters = 1;
    let blockIters = isTiny ? (palDual && ci === 0 ? 4 : 9) : 3;
    let twoPassSplit = isTiny && !(palDual && ci === 0);
    let exLimit = isTiny ? 6 : (isLightRGB ? 3 : 2);
    let splitGrid = isTiny ? 44 : (isSmallComplex ? 24 : (isMassivePhoto || isMedPhoto ? 22 : (isLightRGB ? 28 : 24)));
    let splitKCap = isTiny ? 64 : (isSmallComplex ? 36 : (isMassivePhoto || isMedPhoto ? 34 : (isLightRGB ? 42 : 36)));
    let exactDpMaxM = isTiny ? 50000 : (isSmallComplex ? 16000 : (isMassivePhoto || isMedPhoto ? 14000 : (isLightRGB ? 28000 : 18000)));
    let exactDpAllBpp = isTiny;
    let maxRePasses = 1;
    if (tightBudget && !isTiny) {
      maxDepthBT4 = Math.min(maxDepthBT4, 9);
      maxChainHC3 = Math.min(maxChainHC3, 5);
      globalIters = 1;
      blockIters = Math.min(blockIters, 3);
      twoPassSplit = false;
      exLimit = 2;
      splitGrid = 22;
      splitKCap = 34;
      exactDpMaxM = 16000;
      maxRePasses = 1;
    } else if (heavyBudget && !isSmall) {
      maxDepthBT4 = Math.min(maxDepthBT4, 11);
      maxChainHC3 = Math.min(maxChainHC3, 5);
      globalIters = 1;
      blockIters = Math.min(blockIters, 3);
      twoPassSplit = false;
      exLimit = 2;
      splitGrid = 26;
      splitKCap = 38;
      exactDpMaxM = 20000;
      maxRePasses = 1;
    }
    detWorkUnits += (c.raw.length / 1000000) * (1 + Math.min(3.5, c.l9Total / 120000));
    const defBytes = deflateOptimal(c.raw, {
      rowLen: c.rowLen,
      bpp: c.form.bpp,
      filterChoices: c.choices,
      structuralCuts: c.structuralCuts,
      maxDepthBT4,
      maxChainHC3,
      globalIters,
      blockIters,
      twoPassSplit,
      exLimit,
      splitGrid,
      splitKCap,
      exactDpMaxM,
      exactDpAllBpp,
      maxRePasses,
      paletteOpt,
      isPal,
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
