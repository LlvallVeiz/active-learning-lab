// Binary logistic regression trained by full-batch gradient descent,
// implemented from scratch (no ML libraries).

export const sigmoid = (z) => 1 / (1 + Math.exp(-z));

export class LogisticRegression {
  constructor({ lr = 0.5, epochs = 600, l2 = 1e-3 } = {}) {
    this.lr = lr; this.epochs = epochs; this.l2 = l2;
    this.w = null; this.b = 0; this.lossHistory = [];
  }

  fit(X, y) {
    const d = X[0].length;
    this.w = new Array(d).fill(0);
    this.b = 0;
    this.lossHistory = [];
    const n = X.length;
    for (let epoch = 0; epoch < this.epochs; epoch++) {
      const gradW = new Array(d).fill(0);
      let gradB = 0, loss = 0;
      for (let i = 0; i < n; i++) {
        const p = this.predictProbaOne(X[i]);
        const err = p - y[i]; // d(CE)/d(logit)
        for (let j = 0; j < d; j++) gradW[j] += err * X[i][j];
        gradB += err;
        const eps = 1e-12;
        loss += -(y[i] * Math.log(p + eps) + (1 - y[i]) * Math.log(1 - p + eps));
      }
      for (let j = 0; j < d; j++) {
        gradW[j] = gradW[j] / n + this.l2 * this.w[j];
        this.w[j] -= this.lr * gradW[j];
      }
      this.b -= this.lr * (gradB / n);
      this.lossHistory.push(loss / n);
    }
    return this;
  }

  predictProbaOne(x) {
    let z = this.b;
    for (let j = 0; j < x.length; j++) z += this.w[j] * x[j];
    return sigmoid(z); // P(y = 1)
  }

  predictProba(X) { return X.map((x) => this.predictProbaOne(x)); }
  predict(X) { return this.predictProba(X).map((p) => (p >= 0.5 ? 1 : 0)); }
}
