import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync } from 'node:zlib';
import { decodePng, encodePng, wrapZlib } from './png.mjs';
import { screenCandidates } from './filters.mjs';
import { deflateOptimal } from './deflate.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function squeeze(rgba, width, height) {
  const c = screenCandidates(rgba, width, height, 1)[0];
  let bestPng = null;

  for (const st of [constants.Z_DEFAULT_STRATEGY, constants.Z_FILTERED]) {
    const z9 = new Uint8Array(deflateSync(c.raw, { level: 9, memLevel: 9, strategy: st }));
    const png9 = encodePng(width, height, c.form, z9);
    if (bestPng === null || png9.length < bestPng.length) bestPng = png9;
  }

  // Deterministic budget scaling strictly by input-derived metrics (100% L1 byte-deterministic!)
  const isSmall = c.raw.length <= 1200000;
  const isPalette = c.form.colourType === 3;
  const isHugeEntropy = c.monoL9 > 240000;
  const defBytes = deflateOptimal(c.raw, {
    rowLen: c.rowLen,
    bpp: c.form.bpp,
    filterChoices: c.choices,
    structuralCuts: c.structuralCuts,
    maxDepthBT4: isHugeEntropy ? 28 : isSmall ? 56 : 40,
    maxChainHC3: isHugeEntropy ? 10 : isSmall ? 16 : 14,
    globalIters: isPalette ? 2 : 1,
    blockIters: isHugeEntropy ? 4 : isPalette ? 8 : isSmall ? 6 : 5,
    basins: 2,
    twoPassSplit: isSmall,
  });
  const zlibStream = wrapZlib(c.raw, defBytes);
  const pngOpt = encodePng(width, height, c.form, zlibStream);
  if (pngOpt.length < bestPng.length) bestPng = pngOpt;
  return bestPng;
}

for (const id of readdirSync(I).sort()) {
  const src = new Uint8Array(readFileSync(join(I, id, 'image.png')));
  const { width, height, rgba } = decodePng(src);
  const out = squeeze(rgba, width, height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), out);
}
