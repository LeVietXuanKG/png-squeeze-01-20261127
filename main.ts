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

  // Deterministic budget scaling (zero wall-clock reads; targets <= 24s local Docker = <= 35s cloud!)
  const runList = (primary.isPalette && cands.length >= 2) ? cands : [primary];
  for (let ci = 0; ci < runList.length; ci++) {
    const c = runList[ci];
    const isSmall = c.raw.length <= 1200000;
    const defBytes = deflateOptimal(c.raw, {
      rowLen: c.rowLen,
      bpp: c.form.bpp,
      filterChoices: c.choices,
      structuralCuts: c.structuralCuts,
      maxDepthBT4: isSmall ? 50 : 32,
      maxChainHC3: isSmall ? 38 : 20,
      globalIters: 2,
      blockIters: isSmall ? 6 : 5,
      twoPassSplit: true,
    });
    const zlibStream = wrapZlib(c.raw, defBytes);
    const pngOpt = encodePng(width, height, c.form, zlibStream);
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
