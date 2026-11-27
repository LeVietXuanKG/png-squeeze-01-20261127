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

  // Fast L5 strategy probe (~10x faster than L9) to pick initial global basin + safety fallback
  const z5d = new Uint8Array(deflateSync(c.raw, { level: 5, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY }));
  bestPng = encodePng(width, height, c.form, z5d);
  let preferLitBasin = false;
  if (c.form.colourType !== 3) {
    const z5f = new Uint8Array(deflateSync(c.raw, { level: 5, memLevel: 8, strategy: constants.Z_FILTERED }));
    if (z5f.length < z5d.length) {
      preferLitBasin = true;
      const png5f = encodePng(width, height, c.form, z5f);
      if (png5f.length < bestPng.length) bestPng = png5f;
    }
  }

  // Deterministic budget scaling: ~21s local Docker (~38-42s cloud 1-CPU, ~20s safety margin under 60s!)
  const isSmall = c.raw.length <= 1200000;
  const isPalette = c.form.colourType === 3;
  const isHugeEntropy = c.monoL9 > 220000;
  const defBytes = deflateOptimal(c.raw, {
    rowLen: c.rowLen,
    bpp: c.form.bpp,
    filterChoices: c.choices,
    structuralCuts: c.structuralCuts,
    maxDepthBT4: isHugeEntropy ? 18 : isSmall ? 40 : 28,
    maxChainHC3: isHugeEntropy ? 6 : isSmall ? 12 : 10,
    globalIters: 2,
    blockIters: isHugeEntropy ? 3 : isPalette ? 6 : isSmall ? 5 : 4,
    basins: 2,
    globalBasin: preferLitBasin ? 0 : 1,
    twoPassSplit: false,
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
