// A small seeded random number generator (mulberry32 for uniform numbers, the
// Box-Muller transform for normal numbers). The uniform numbers use only 32-bit
// integer math, so a seed gives exactly the same sequence everywhere. normal()
// also calls Math.log, Math.sqrt, Math.sin and Math.cos; the JavaScript
// standard does not promise those are bit-identical across engines, so normal
// numbers can differ in the last digits between Node and a browser.

/**
 * @param {number} seed any integer (or number; it is truncated to 32 bits)
 * @returns {{ next: () => number, normal: () => number, int: (n: number) => number, shuffle: (arr: any[]) => any[] }}
 */
export function makeRng(seed = 1) {
  // Scramble the seed a little so that seeds 1, 2, 3 do not start alike.
  let state = (Math.floor(seed) * 2654435761 + 0x9e3779b9) >>> 0;
  let spare = null; // Box-Muller makes normals in pairs; keep the second one.

  /** Uniform number in [0, 1). */
  function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Standard normal number (mean 0, standard deviation 1). */
  function normal() {
    if (spare !== null) {
      const value = spare;
      spare = null;
      return value;
    }
    let u = next();
    while (u === 0) u = next(); // log(0) would be -Infinity
    const v = next();
    const radius = Math.sqrt(-2 * Math.log(u));
    spare = radius * Math.sin(2 * Math.PI * v);
    return radius * Math.cos(2 * Math.PI * v);
  }

  /** Integer in [0, n). */
  function int(n) {
    return Math.floor(next() * n);
  }

  /** Shuffle an array in place (Fisher-Yates) and return it. */
  function shuffle(arr) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = int(i + 1);
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  return { next, normal, int, shuffle };
}
