// CLI demo: compare all query strategies over multiple seeds.
// Usage: node examples/demo.js [--seeds 8] [--target 0.85] [--out results]
import { runExperiment } from '../src/active.js';
import { writeExperiment } from '../src/export.js';

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
};
const nSeeds = Number(opt('seeds', '8'));
const target = Number(opt('target', '0.85'));
const outDir = opt('out', 'results');
const seeds = Array.from({ length: nSeeds }, (_, i) => i + 1);

const experiment = runExperiment({ seeds, target });
const names = Object.keys(experiment.results);
const sizes = experiment.results[names[0]].meanCurve.map((p) => p.labeled);

console.log(`Pool-based active learning: 2 Gaussian blobs, logistic regression`);
console.log(`seeds=${nSeeds}  initial labeled=10  batch=10  rounds=10  target=${target}`);
console.log(`\nMean test accuracy by number of labeled examples:`);
console.log(['labeled', ...names].map((s) => s.padStart(16)).join(''));
for (let k = 0; k < sizes.length; k++) {
  const row = [String(sizes[k]),
    ...names.map((n) => experiment.results[n].meanCurve[k].accuracy.toFixed(4))];
  console.log(row.map((s) => s.padStart(16)).join(''));
}
console.log(`\nSummary (mean over ${nSeeds} seeds):`);
console.log(['strategy', 'final acc', 'AULC', `labels to ${target}`]
  .map((s) => s.padStart(16)).join(''));
for (const n of names) {
  const r = experiment.results[n];
  console.log([n, r.finalAccuracy.toFixed(4), r.aulc.toFixed(4),
    r.labelsToTarget === null ? 'not reached' : String(r.labelsToTarget)]
    .map((s) => s.padStart(16)).join(''));
}
const written = writeExperiment(experiment, outDir);
console.log(`\nWrote: ${written.join(', ')}`);
