// Seeded PRNG (mulberry32) + Gaussian sampling via Box-Muller.
// Everything in this lab is deterministic given a seed.

export function makeRng(seed = 42) {
  let a = seed >>> 0;
  const rng = () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  rng.gaussian = (mean = 0, sd = 1) => {
    // Box-Muller; guard u1 away from 0 so log() stays finite.
    let u1 = 0;
    while (u1 === 0) u1 = rng();
    const u2 = rng();
    return mean + sd * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  rng.shuffle = (arr) => {
    const out = arr.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  };
  rng.int = (n) => Math.floor(rng() * n);
  return rng;
}
