// Pool-based query strategies. Each strategy receives the unlabeled pool
// (features + model probabilities P(y=1)) and returns indices INTO the pool
// array, most-worth-labeling first. Pure uncertainty strategies are
// batch-naive: the top-k most uncertain points can be near-duplicates of
// each other, which is exactly what the diversity-aware strategy fixes.
import { binaryEntropy } from './metrics.js';

const byScoreDesc = (scores) =>
  scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).map(([, i]) => i);

/** Uniform random querying: the baseline every strategy must beat. */
export function randomQuery({ poolX, batchSize, rng }) {
  return rng.shuffle(poolX.map((_, i) => i)).slice(0, batchSize);
}

/** Least-confident: query where max(P(y=0), P(y=1)) is smallest. */
export function leastConfidentQuery({ probs, batchSize }) {
  const scores = probs.map((p) => 1 - Math.max(p, 1 - p));
  return byScoreDesc(scores).slice(0, batchSize);
}

/**
 * Margin sampling: query where the gap between the top two class
 * probabilities is smallest. For binary problems this ranks identically
 * to least-confident (margin = |2p - 1|); both are kept because they
 * diverge in the multi-class case and the equivalence is itself a check.
 */
export function marginQuery({ probs, batchSize }) {
  const scores = probs.map((p) => -Math.abs(p - (1 - p)));
  return byScoreDesc(scores).slice(0, batchSize);
}

/** Entropy sampling: query where predictive entropy H(p) is largest. */
export function entropyQuery({ probs, batchSize }) {
  const scores = probs.map((p) => binaryEntropy(p));
  return byScoreDesc(scores).slice(0, batchSize);
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/**
 * Diversity-aware querying (uncertainty-weighted greedy k-center, in the
 * spirit of core-set selection): seed the batch with the most uncertain
 * point, then repeatedly pick the point maximizing
 *   minDistance(point, labeled ∪ already-selected) * (0.5 + uncertainty)
 * where uncertainty = 1 - |2p - 1| ∈ [0, 1]. Distance keeps the batch
 * spread over the input space; the uncertainty factor keeps it near the
 * decision boundary instead of wasting labels on far-away outliers.
 */
export function diversityQuery({ poolX, probs, batchSize, labeledX = [] }) {
  const uncertainty = probs.map((p) => 1 - Math.abs(2 * p - 1));
  const selected = [];
  const anchors = labeledX.slice();
  const remaining = new Set(poolX.map((_, i) => i));

  // First pick: most uncertain point in the pool.
  let first = 0;
  for (let i = 1; i < poolX.length; i++) {
    if (uncertainty[i] > uncertainty[first]) first = i;
  }
  selected.push(first);
  remaining.delete(first);
  anchors.push(poolX[first]);

  while (selected.length < Math.min(batchSize, poolX.length)) {
    let best = -1, bestScore = -Infinity;
    for (const i of remaining) {
      let minD = Infinity;
      for (const a of anchors) minD = Math.min(minD, dist(poolX[i], a));
      const score = minD * (0.5 + uncertainty[i]);
      if (score > bestScore) { bestScore = score; best = i; }
    }
    selected.push(best);
    remaining.delete(best);
    anchors.push(poolX[best]);
  }
  return selected;
}

export const STRATEGIES = {
  random: randomQuery,
  'least-confident': leastConfidentQuery,
  margin: marginQuery,
  entropy: entropyQuery,
  diversity: diversityQuery,
};
