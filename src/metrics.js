// Small evaluation helpers.

export function accuracy(yTrue, yPred) {
  if (yTrue.length !== yPred.length) throw new Error('length mismatch');
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) if (yTrue[i] === yPred[i]) correct++;
  return correct / yTrue.length;
}

export const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

export function std(xs) {
  const m = mean(xs);
  return Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
}

/** Binary entropy in nats, clamped away from log(0). */
export function binaryEntropy(p) {
  const eps = 1e-12;
  const q = Math.min(1 - eps, Math.max(eps, p));
  return -(q * Math.log(q) + (1 - q) * Math.log(1 - q));
}

/**
 * Label efficiency: the first labeled-set size at which a learning curve
 * reaches `target` accuracy. Returns null if the target is never reached.
 * curve: [{ labeled, accuracy }, ...] sorted by labeled ascending.
 */
export function labelsToReach(curve, target) {
  for (const point of curve) if (point.accuracy >= target) return point.labeled;
  return null;
}

/** Area under the learning curve (trapezoid over labeled count), normalized. */
export function normalizedAulc(curve) {
  if (curve.length < 2) return curve[0]?.accuracy ?? 0;
  let area = 0;
  for (let i = 1; i < curve.length; i++) {
    const dx = curve[i].labeled - curve[i - 1].labeled;
    area += dx * (curve[i].accuracy + curve[i - 1].accuracy) / 2;
  }
  return area / (curve[curve.length - 1].labeled - curve[0].labeled);
}
