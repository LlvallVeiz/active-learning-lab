// CSV / JSON export of experiment results (pure string builders + writer).
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export function experimentToCsv(experiment) {
  const lines = ['strategy,labeled,mean_accuracy,std_accuracy'];
  for (const [name, r] of Object.entries(experiment.results)) {
    for (const p of r.meanCurve) {
      lines.push(`${name},${p.labeled},${p.accuracy.toFixed(6)},${p.std.toFixed(6)}`);
    }
  }
  return lines.join('\n') + '\n';
}

export function summaryToCsv(experiment) {
  const lines = ['strategy,final_accuracy,aulc,labels_to_target'];
  for (const [name, r] of Object.entries(experiment.results)) {
    lines.push(`${name},${r.finalAccuracy.toFixed(6)},${r.aulc.toFixed(6)},${r.labelsToTarget ?? ''}`);
  }
  return lines.join('\n') + '\n';
}

export function experimentToJson(experiment) {
  const slim = { target: experiment.target, seeds: experiment.seeds, results: {} };
  for (const [name, r] of Object.entries(experiment.results)) {
    slim.results[name] = {
      meanCurve: r.meanCurve, aulc: r.aulc,
      labelsToTarget: r.labelsToTarget, finalAccuracy: r.finalAccuracy,
    };
  }
  return JSON.stringify(slim, null, 2) + '\n';
}

export function writeExperiment(experiment, outDir) {
  mkdirSync(outDir, { recursive: true });
  const files = {
    'learning_curves.csv': experimentToCsv(experiment),
    'summary.csv': summaryToCsv(experiment),
    'experiment.json': experimentToJson(experiment),
  };
  for (const [name, content] of Object.entries(files)) {
    writeFileSync(join(outDir, name), content);
  }
  return Object.keys(files).map((f) => join(outDir, f));
}
