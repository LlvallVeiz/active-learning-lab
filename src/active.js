// The pool-based active learning loop and multi-seed aggregation.
import { makeBlobs } from './dataset.js';
import { LogisticRegression } from './logreg.js';
import { STRATEGIES } from './strategies.js';
import { accuracy, labelsToReach, mean, normalizedAulc, std } from './metrics.js';
import { makeRng } from './rng.js';

/**
 * One active learning run. Starts from a small random labeled seed set
 * (both classes guaranteed), then repeatedly: train -> score pool ->
 * query a batch -> reveal those labels -> retrain. Test accuracy is
 * recorded after every round, giving one learning curve.
 */
export function runActiveLearning({
  strategy = 'entropy',
  seed = 42,
  poolSize = 400,
  testSize = 2000,
  initialLabeled = 10,
  batchSize = 10,
  rounds = 10,
  modelOpts = {},
} = {}) {
  const query = STRATEGIES[strategy];
  if (!query) throw new Error(`unknown strategy: ${strategy}`);
  const rng = makeRng(seed * 100003 + 17);
  const poolData = makeBlobs({ n: poolSize, seed });
  const test = makeBlobs({ n: testSize, seed: seed + 99991 });

  // Initial labeled set: random, but resample until both classes appear —
  // logistic regression cannot learn a boundary from a single class.
  let labeledIdx = [];
  for (let attempt = 0; attempt < 100; attempt++) {
    labeledIdx = rng.shuffle(poolData.X.map((_, i) => i)).slice(0, initialLabeled);
    const classes = new Set(labeledIdx.map((i) => poolData.y[i]));
    if (classes.size === 2) break;
  }
  const labeled = new Set(labeledIdx);

  const curve = [];
  const trainAndScore = () => {
    const idx = [...labeled];
    const model = new LogisticRegression(modelOpts).fit(
      idx.map((i) => poolData.X[i]), idx.map((i) => poolData.y[i]));
    const acc = accuracy(test.y, model.predict(test.X));
    curve.push({ labeled: labeled.size, accuracy: acc });
    return model;
  };

  let model = trainAndScore();
  for (let round = 0; round < rounds; round++) {
    const poolIdx = poolData.X.map((_, i) => i).filter((i) => !labeled.has(i));
    if (poolIdx.length === 0) break;
    const poolX = poolIdx.map((i) => poolData.X[i]);
    const probs = model.predictProba(poolX);
    const labeledX = [...labeled].map((i) => poolData.X[i]);
    const picked = query({ poolX, probs, batchSize, rng, labeledX });
    for (const p of picked) labeled.add(poolIdx[p]);
    model = trainAndScore();
  }
  return { strategy, seed, curve };
}

/**
 * Run every strategy over several seeds and aggregate: mean ± std accuracy
 * at each labeled-set size, normalized area under the learning curve, and
 * label efficiency (labels needed for the MEAN curve to hit `target`).
 * All strategies share the same seed list, so comparisons are paired.
 */
export function runExperiment({
  strategies = Object.keys(STRATEGIES),
  seeds = [1, 2, 3, 4, 5, 6, 7, 8],
  target = 0.85,
  ...runOpts
} = {}) {
  const results = {};
  for (const strategy of strategies) {
    const runs = seeds.map((seed) => runActiveLearning({ strategy, seed, ...runOpts }));
    const sizes = runs[0].curve.map((p) => p.labeled);
    const meanCurve = sizes.map((labeled, k) => ({
      labeled,
      accuracy: mean(runs.map((r) => r.curve[k].accuracy)),
      std: std(runs.map((r) => r.curve[k].accuracy)),
    }));
    results[strategy] = {
      runs,
      meanCurve,
      aulc: normalizedAulc(meanCurve),
      labelsToTarget: labelsToReach(meanCurve, target),
      finalAccuracy: meanCurve[meanCurve.length - 1].accuracy,
    };
  }
  return { target, seeds, results };
}
