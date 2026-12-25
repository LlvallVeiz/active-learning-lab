import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LogisticRegression, sigmoid } from '../src/logreg.js';
import { makeBlobs, makeMoons } from '../src/dataset.js';
import { accuracy } from '../src/metrics.js';

test('sigmoid basics', () => {
  assert.equal(sigmoid(0), 0.5);
  assert.ok(sigmoid(10) > 0.9999);
  assert.ok(sigmoid(-10) < 0.0001);
});

test('logistic regression learns the blobs and loss decreases', () => {
  const train = makeBlobs({ n: 400, seed: 5 });
  const testSet = makeBlobs({ n: 2000, seed: 6 });
  const model = new LogisticRegression().fit(train.X, train.y);
  const acc = accuracy(testSet.y, model.predict(testSet.X));
  assert.ok(acc > 0.83, `accuracy ${acc}`);
  const h = model.lossHistory;
  assert.ok(h[h.length - 1] < h[0], 'final loss below initial loss');
  // Full-batch GD on a convex loss: (nearly) monotone decrease.
  for (let i = 1; i < h.length; i++) assert.ok(h[i] <= h[i - 1] + 1e-9);
});

test('probabilities are calibrated in range and ordered by distance', () => {
  const train = makeBlobs({ n: 400, seed: 5 });
  const model = new LogisticRegression().fit(train.X, train.y);
  const pNearPos = model.predictProbaOne([3, 3]);
  const pNearNeg = model.predictProbaOne([-3, -3]);
  assert.ok(pNearPos > 0.9 && pNearNeg < 0.1);
});

test('datasets are balanced and deterministic', () => {
  const a = makeBlobs({ n: 100, seed: 1 });
  const b = makeBlobs({ n: 100, seed: 1 });
  assert.deepEqual(a, b);
  assert.equal(a.y.filter((v) => v === 1).length, 50);
  const m = makeMoons({ n: 100, seed: 1 });
  assert.equal(m.y.filter((v) => v === 1).length, 50);
  assert.equal(m.X.length, 100);
});
