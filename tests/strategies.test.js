import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  diversityQuery, entropyQuery, leastConfidentQuery, marginQuery, randomQuery,
} from '../src/strategies.js';
import { makeRng } from '../src/rng.js';

// Hand-computed case: p = [0.5, 0.9, 0.1, 0.6]
// uncertainty order: 0.5 (idx0) > 0.6 (idx3) > 0.9/0.1 (idx1, idx2 tied).
const probs = [0.5, 0.9, 0.1, 0.6];

test('least-confident picks the point closest to p=0.5 first', () => {
  assert.deepEqual(leastConfidentQuery({ probs, batchSize: 2 }), [0, 3]);
});

test('margin picks the smallest top-two gap first', () => {
  assert.deepEqual(marginQuery({ probs, batchSize: 2 }), [0, 3]);
});

test('entropy picks the highest-entropy point first', () => {
  assert.deepEqual(entropyQuery({ probs, batchSize: 2 }), [0, 3]);
});

test('binary case: least-confident, margin and entropy rank identically', () => {
  const rng = makeRng(3);
  const ps = Array.from({ length: 50 }, () => rng());
  const a = leastConfidentQuery({ probs: ps, batchSize: 50 });
  const b = marginQuery({ probs: ps, batchSize: 50 });
  const c = entropyQuery({ probs: ps, batchSize: 50 });
  assert.deepEqual(a, b);
  assert.deepEqual(a, c);
});

test('random query is seeded, unique, and respects batch size', () => {
  const poolX = Array.from({ length: 20 }, (_, i) => [i, 0]);
  const a = randomQuery({ poolX, batchSize: 5, rng: makeRng(9) });
  const b = randomQuery({ poolX, batchSize: 5, rng: makeRng(9) });
  assert.deepEqual(a, b);
  assert.equal(new Set(a).size, 5);
});

test('diversity: seeds with most uncertain, then prefers far points', () => {
  // idx0 most uncertain at origin; idx1 equally uncertain but next door;
  // idx2 slightly less uncertain but far away -> diversity must pick idx2
  // second, while pure uncertainty would pick idx1.
  const poolX = [[0, 0], [0.01, 0], [5, 5], [0.02, 0.01]];
  const ps = [0.5, 0.5, 0.65, 0.52];
  const picked = diversityQuery({ poolX, probs: ps, batchSize: 2, labeledX: [] });
  assert.equal(picked[0], 0);
  assert.equal(picked[1], 2);
  assert.equal(leastConfidentQuery({ probs: ps, batchSize: 2 })[1], 1);
});

test('diversity respects already-labeled anchors', () => {
  const poolX = [[0, 0], [10, 0]];
  const ps = [0.5, 0.9];
  // Most uncertain is idx0 even though a labeled point sits on top of it:
  // the seed pick is pure uncertainty by design.
  const picked = diversityQuery({ poolX, probs: ps, batchSize: 2, labeledX: [[0, 0]] });
  assert.deepEqual(picked, [0, 1]);
});
