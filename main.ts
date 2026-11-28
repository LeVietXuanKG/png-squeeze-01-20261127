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

  // Fast L5 fallback safeguard
  const z5d = new Uint8Array(deflateSync(primary.raw, { level: 5, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY }));
  bestPng = encodePng(width, height, primary.form, z5d);
  if (primary.form.colourType !== 3) {
    const z5f = new Uint8Array(deflateSync(primary.raw, { level: 5, memLevel: 8, strategy: constants.Z_FILTERED }));
    if (z5f.length < z5d.length) {
      const png5f = encodePng(width, height, primary.form, z5f);
      if (png5f.length < bestPng.length) bestPng = png5f;
    }
  }

  // Deterministic budget scaling (zero wall-clock reads; targets <= 27s Docker 1-CPU = <= 37s cloud!)
  // For palette images, only run a 2nd candidate when it uses a different filter family (since paletteOpt already optimizes slot order!)
  const runList = (primary.form.colourType === 3 && cands.length >= 2 && cands[1].family.split('/')[1] !== primary.family.split('/')[1])
    ? cands
    : [primary];
  for (let ci = 0; ci < runList.length; ci++) {
    const c = runList[ci];
    const isSmall = c.raw.length <= 1200000;
    let paletteOpt = null;
    if (c.form.colourType === 3 && c.form.plte) {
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
    const defBytes = deflateOptimal(c.raw, {
      rowLen: c.rowLen,
      bpp: c.form.bpp,
      filterChoices: c.choices,
      structuralCuts: c.structuralCuts,
      maxDepthBT4: isSmall ? (ci === 0 ? 72 : 56) : 56,
      maxChainHC3: isSmall ? (ci === 0 ? 96 : 48) : (c.form.bpp === 4 ? 20 : 16),
      globalIters: isSmall ? 4 : 3,
      blockIters: isSmall ? (ci === 0 ? 11 : 8) : 8,
      twoPassSplit: true,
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
