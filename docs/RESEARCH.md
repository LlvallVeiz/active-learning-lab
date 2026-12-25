# Research notes — active learning

Pool-based active learning: a learner starts from a small labeled seed set
and repeatedly chooses which unlabeled pool examples are worth paying an
oracle to label. The question this lab measures is *label efficiency* — how
accuracy grows with the number of labels under different query strategies.

## Query strategies implemented

- **Least-confident / margin / entropy** — uncertainty sampling. Query the
  point the current model is least sure about. In the binary case all three
  rank the pool identically (least-confident score `1 - max(p, 1-p)`, margin
  `|2p - 1|`, and entropy `H(p)` are all monotone in `|p - 0.5|`); they only
  diverge for multi-class problems. The test suite asserts this equivalence
  instead of pretending they are three different binary methods.
- **Random** — the baseline. Any strategy that cannot beat random querying
  on area under the learning curve is not earning its complexity.
- **Diversity-aware (uncertainty-weighted greedy k-center)** — pure top-k
  uncertainty in a batch tends to pick near-duplicates around one spot of
  the decision boundary. Greedy k-center / core-set selection spreads the
  batch over the input space; here distance is weighted by uncertainty so
  the batch stays near the boundary instead of chasing far outliers.

## Caveats worth knowing

- Uncertainty sampling is biased toward the decision boundary and can be
  hurt by label noise / outliers sitting exactly there.
- With a misspecified model (e.g. logistic regression on moons), more
  boundary labels cannot fix a hypothesis class that cannot represent the
  boundary — active learning optimizes *which* labels, not model capacity.
- Learning curves are noisy for small seed sets; this lab reports mean ± std
  over multiple seeds with paired seeds across strategies.

## References

1. B. Settles, *Active Learning*, Synthesis Lectures on Artificial
   Intelligence and Machine Learning, Morgan & Claypool, 2012.
   DOI: [10.2200/S00429ED1V01Y201207AIM018](https://doi.org/10.2200/S00429ED1V01Y201207AIM018)
2. S. Tong and D. Koller, "Support Vector Machine Active Learning with
   Applications to Text Classification", *Journal of Machine Learning
   Research* 2, 2001. https://www.jmlr.org/papers/v2/tong01a.html
3. Y. Gal, R. Islam, and Z. Ghahramani, "Deep Bayesian Active Learning with
   Image Data", ICML 2017. arXiv: [1703.02910](https://arxiv.org/abs/1703.02910)
4. O. Sener and S. Savarese, "Active Learning for Convolutional Neural
   Networks: A Core-Set Approach", ICLR 2018.
   arXiv: [1708.00489](https://arxiv.org/abs/1708.00489)
5. N. Houlsby, F. Huszár, Z. Ghahramani, and M. Lengyel, "Bayesian Active
   Learning for Classification and Preference Learning", 2011.
   arXiv: [1112.5745](https://arxiv.org/abs/1112.5745)
