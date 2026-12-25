# Active Learning Lab

Pool-based active learning implemented from scratch in dependency-free
JavaScript (Node ≥ 18): when labeling data is expensive, which unlabeled
examples should you label next? This lab trains a hand-written logistic
regression on two overlapping Gaussian blobs and compares five query
strategies by their learning curves (test accuracy vs. number of labels),
area under the learning curve (AULC), and label efficiency.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Query strategies

| Strategy | Idea |
|---|---|
| `random` | Uniform querying — the baseline to beat |
| `least-confident` | Query where `max(P(y=0), P(y=1))` is smallest |
| `margin` | Query where the top-two probability gap is smallest |
| `entropy` | Query where predictive entropy `H(p)` is largest |
| `diversity` | Uncertainty-weighted greedy k-center (core-set style): seed with the most uncertain point, then maximize `min-distance to labeled/selected × (0.5 + uncertainty)` |

In the binary case least-confident, margin, and entropy rank the pool
*identically* (all are monotone in `|p − 0.5|`) — the test suite asserts
this equivalence rather than pretending they are three different methods.
They only diverge in multi-class problems. The interesting binary
comparison is uncertainty vs. random vs. diversity-aware batching: pure
top-k uncertainty picks near-duplicates around one spot of the boundary,
while the k-center term spreads the batch out.

## Quick start

```bash
npm test          # 17 tests, node:test, no dependencies
npm run demo      # multi-seed strategy comparison + CSV/JSON export
node examples/demo.js --seeds 16 --target 0.86 --out results
```

The demo writes `results/learning_curves.csv`, `results/summary.csv`, and
`results/experiment.json` (git-ignored).

## Measured results

Actual output of `node examples/demo.js` (8 paired seeds, pool of 400,
10 initial labels, batches of 10 for 10 rounds, 2,000-point test set,
blob separation 0.8 so the Bayes ceiling is ≈ 87%):

| labeled | random | least-confident / margin / entropy | diversity |
|---:|---:|---:|---:|
| 10 | 0.8263 | 0.8263 | 0.8263 |
| 20 | 0.8461 | 0.8454 | 0.8484 |
| 30 | 0.8660 | 0.8630 | 0.8680 |
| 50 | 0.8626 | 0.8708 | 0.8694 |
| 110 | 0.8753 | 0.8724 | 0.8744 |

| strategy | final acc @110 labels | AULC | labels to 0.85 |
|---|---:|---:|---:|
| random | 0.8753 | 0.8638 | 30 |
| least-confident / margin / entropy | 0.8724 | 0.8647 | 30 |
| diversity | 0.8744 | 0.8667 | 30 |

Honest reading: on this easy, well-specified problem the gains are small.
Diversity-aware querying has the best AULC (it gets to good accuracy
earliest, e.g. 0.8680 already at 30 labels), uncertainty sampling only
edges out random on AULC, and random actually ends with the highest final
accuracy — boundary-focused querying spends labels on the noisiest,
most-overlapped region, which stops helping once the boundary is known.
Active learning pays off most when labels are scarce, the pool is large
and redundant, or the model class matches the problem; this lab makes
those trade-offs measurable instead of assumed.

## Project structure

```
src/rng.js         seeded PRNG (mulberry32) + Box-Muller Gaussians
src/dataset.js     Gaussian blobs + moons generators
src/logreg.js      logistic regression, full-batch gradient descent
src/strategies.js  random / least-confident / margin / entropy / diversity
src/active.js      pool-based loop + multi-seed aggregation
src/metrics.js     accuracy, entropy, AULC, label efficiency
src/export.js      CSV / JSON export
examples/demo.js   CLI comparison table
tests/             node:test suites (hand-computed strategy cases,
                   determinism, learning-curve aggregates)
docs/RESEARCH.md   background and references
```

## Skills demonstrated

Machine learning from first principles · active learning & query strategy
design · logistic regression & gradient descent · experimental design
(paired seeds, mean ± std, AULC, label efficiency) · JavaScript (ES
modules, `node:test`) · deterministic seeded simulation · CSV/JSON data
export

## References

See [docs/RESEARCH.md](docs/RESEARCH.md) — Settles (2012), Tong & Koller
(2001), Gal et al. (2017), Sener & Savarese (2018), Houlsby et al. (2011).

## License

MIT — see [LICENSE](LICENSE).
