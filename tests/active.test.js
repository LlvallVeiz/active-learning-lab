import { test } from 'node:test';
import assert from 'node:assert/strict';
import { runActiveLearning, runExperiment } from '../src/active.js';
import { labelsToReach, normalizedAulc } from '../src/metrics.js';
import { experimentToCsv, summaryToCsv } from '../src/export.js';

test('one run: curve grows by batch size and accuracy improves overall', () => {
  const { curve } = runActiveLearning({ strategy: 'entropy', seed: 2 });
  assert.equal(curve.length, 11); // initial + 10 rounds
  assert.equal(curve[0].labeled, 10);
  assert.equal(curve[curve.length - 1].labeled, 110);
  assert.ok(curve[curve.length - 1].accuracy > 0.82);
  // A single seed can start lucky; improvement is a mean-over-seeds claim.
  const exp = runExperiment({ strategies: ['entropy'], seeds: [1, 2, 3, 4] });
  const mc = exp.results.entropy.meanCurve;
  assert.ok(mc[mc.length - 1].accuracy > mc[0].accuracy + 0.02,
    `mean ${mc[0].accuracy} -> ${mc[mc.length - 1].accuracy}`);
});

test('runs are deterministic given the seed', () => {
  const a = runActiveLearning({ strategy: 'diversity', seed: 4 });
  const b = runActiveLearning({ strategy: 'diversity', seed: 4 });
  assert.deepEqual(a.curve, b.curve);
});

test('unknown strategy throws', () => {
  assert.throws(() => runActiveLearning({ strategy: 'nope' }), /unknown strategy/);
});

test('multi-seed aggregate: mean curve shape and uncertainty beats random AULC', () => {
  const exp = runExperiment({ seeds: [1, 2, 3, 4], target: 0.85 });
  for (const r of Object.values(exp.results)) {
    assert.equal(r.meanCurve.length, 11);
    assert.ok(r.aulc > 0.7 && r.aulc < 1);
    assert.ok(r.meanCurve.every((p) => p.std >= 0));
  }
  // The point of active learning: informed querying reaches good accuracy
  // with fewer labels than random on average (area under the curve).
  assert.ok(exp.results.entropy.aulc > exp.results.random.aulc,
    `entropy AULC ${exp.results.entropy.aulc} vs random ${exp.results.random.aulc}`);
  assert.ok(exp.results.diversity.aulc > exp.results.random.aulc);
});

test('labelsToReach and normalizedAulc on hand-computed curves', () => {
  const curve = [
    { labeled: 10, accuracy: 0.7 },
    { labeled: 20, accuracy: 0.8 },
    { labeled: 30, accuracy: 0.9 },
  ];
  assert.equal(labelsToReach(curve, 0.85), 30);
  assert.equal(labelsToReach(curve, 0.95), null);
  // Trapezoids: 10*(0.75) + 10*(0.85) = 16, over span 20 -> 0.8
  assert.ok(Math.abs(normalizedAulc(curve) - 0.8) < 1e-12);
});

test('CSV export has one row per strategy per curve point', () => {
  const exp = runExperiment({ strategies: ['random', 'entropy'], seeds: [1] });
  const lines = experimentToCsv(exp).trim().split('\n');
  assert.equal(lines[0], 'strategy,labeled,mean_accuracy,std_accuracy');
  assert.equal(lines.length, 1 + 2 * 11);
  assert.equal(summaryToCsv(exp).trim().split('\n').length, 3);
});
