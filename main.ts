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

  let z9dLen = 0, z9fLen = Infinity;
  const z9d = new Uint8Array(deflateSync(c.raw, { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY }));
  z9dLen = z9d.length;
  bestPng = encodePng(width, height, c.form, z9d);
  if (c.form.colourType !== 3) {
    const z9f = new Uint8Array(deflateSync(c.raw, { level: 9, memLevel: 9, strategy: constants.Z_FILTERED }));
    z9fLen = z9f.length;
    const png9f = encodePng(width, height, c.form, z9f);
    if (png9f.length < bestPng.length) bestPng = png9f;
  }

  // Deterministic budget scaling tuned for <=16s local Docker (~32-38s on slower 1-CPU cloud sandboxes, strict 60s cap!)
  const isSmall = c.raw.length <= 1200000;
  const isPalette = c.form.colourType === 3;
  const isHugeEntropy = c.monoL9 > 220000;
  const preferLitBasin = z9fLen < z9dLen;
  const defBytes = deflateOptimal(c.raw, {
    rowLen: c.rowLen,
    bpp: c.form.bpp,
    filterChoices: c.choices,
    structuralCuts: c.structuralCuts,
    maxDepthBT4: isHugeEntropy ? 16 : isSmall ? 36 : 24,
    maxChainHC3: isHugeEntropy ? 6 : isSmall ? 12 : 8,
    globalIters: 1,
    blockIters: isHugeEntropy ? 2 : isPalette ? 5 : isSmall ? 4 : 3,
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
