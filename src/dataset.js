// Synthetic 2D datasets, generated from a seed. Labels are binary (0/1).
import { makeRng } from './rng.js';

/**
 * Two overlapping Gaussian blobs. With the defaults the classes overlap
 * enough that a linear model tops out well below 100%, which is what makes
 * the learning curve (accuracy vs. number of labels) interesting.
 */
export function makeBlobs({ n = 400, seed = 42, sd = 1.0, separation = 0.8 } = {}) {
  const rng = makeRng(seed);
  const X = [], y = [];
  for (let i = 0; i < n; i++) {
    const label = i % 2; // exactly balanced
    const c = label === 1 ? separation : -separation;
    X.push([rng.gaussian(c, sd), rng.gaussian(c, sd)]);
    y.push(label);
  }
  return shufflePairs(X, y, rng);
}

/** Two interleaving half-moons (nonlinear; a linear model is misspecified). */
export function makeMoons({ n = 400, seed = 42, noise = 0.18 } = {}) {
  const rng = makeRng(seed);
  const X = [], y = [];
  for (let i = 0; i < n; i++) {
    const label = i % 2;
    const theta = rng() * Math.PI;
    let x, yy;
    if (label === 0) { x = Math.cos(theta); yy = Math.sin(theta); }
    else { x = 1 - Math.cos(theta); yy = 0.5 - Math.sin(theta); }
    X.push([x + rng.gaussian(0, noise), yy + rng.gaussian(0, noise)]);
    y.push(label);
  }
  return shufflePairs(X, y, rng);
}

function shufflePairs(X, y, rng) {
  const idx = rng.shuffle(X.map((_, i) => i));
  return { X: idx.map((i) => X[i]), y: idx.map((i) => y[i]) };
}

/** Split into a labeled seed set, an unlabeled pool, and a held-out test set. */
export function splitPoolTest(data, { testSize = 1000, seed = 7 } = {}) {
  // Test data is generated separately by callers; this helper only splits
  // one dataset into pool/test when a separate test set is not available.
  const rng = makeRng(seed);
  const idx = rng.shuffle(data.X.map((_, i) => i));
  const testIdx = idx.slice(0, testSize);
  const poolIdx = idx.slice(testSize);
  const pick = (ids) => ({ X: ids.map((i) => data.X[i]), y: ids.map((i) => data.y[i]) });
  return { pool: pick(poolIdx), test: pick(testIdx) };
}
