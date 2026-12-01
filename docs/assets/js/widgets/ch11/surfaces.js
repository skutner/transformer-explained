// The 2-D loss surfaces of chapter 11. DOM-free: Node tests import it.
//
// Each surface has a value f(x, y), an exact gradient grad(x, y) (written by hand, and checked against finite
// differences by the page's self-check), the places where the minimum is, a domain to draw, and a few suggested
// settings for the race. The race gives the gradient to the engine's own optimizers, so only the surface is ours.

// ---- 1. a long narrow valley: a rotated quadratic, f = 1/2 (a u^2 + b v^2), with u along the valley, v across it ----
export const VALLEY = { along: 1, across: 20, angleDeg: -28 };
const th = (VALLEY.angleDeg * Math.PI) / 180;
const cs = Math.cos(th), sn = Math.sin(th);
const uv = (x, y) => [cs * x + sn * y, -sn * x + cs * y];

const valley = {
  id: 'valley',
  domain: { x: [-4, 4], y: [-3, 3] },
  f(x, y) {
    const [u, v] = uv(x, y);
    return 0.5 * (VALLEY.along * u * u + VALLEY.across * v * v);
  },
  grad(x, y) {
    const [u, v] = uv(x, y);
    const du = VALLEY.along * u, dv = VALLEY.across * v;
    return [cs * du - sn * dv, sn * du + cs * dv];
  },
  minima: [[0, 0]],
  start: [-3, 2.5],
  // suggested learning rates: for plain gradient descent and momentum, and for Adam and AdamW
  lrSgd: 0.04, lrAdam: 0.15,
  // colour bands: t = log(1 + f / bandScale) spread over the bands
  bandScale: 0.5,
};

// ---- 2. the banana: f = (1 - x)^2 + 10 (y - x^2)^2 (Rosenbrock's function with 10 in place of 100) ----
export const BANANA_B = 10;
const banana = {
  id: 'banana',
  domain: { x: [-2, 2], y: [-1, 3] },
  f: (x, y) => (1 - x) ** 2 + BANANA_B * (y - x * x) ** 2,
  grad: (x, y) => [-2 * (1 - x) - 4 * BANANA_B * x * (y - x * x), 2 * BANANA_B * (y - x * x)],
  minima: [[1, 1]],
  start: [-1.2, 1.8],
  lrSgd: 0.015, lrAdam: 0.1,
  bandScale: 1,
};

// ---- 3. four valleys: Himmelblau's function, (x^2 + y - 11)^2 + (x + y^2 - 7)^2, four separate minima ----
const fourValleys = {
  id: 'four',
  domain: { x: [-5, 5], y: [-5, 5] },
  f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
  grad: (x, y) => [4 * x * (x * x + y - 11) + 2 * (x + y * y - 7), 2 * (x * x + y - 11) + 4 * y * (x + y * y - 7)],
  minima: [[3, 2], [-2.805118, 3.131312], [-3.779310, -3.283186], [3.584428, -1.848126]],
  start: [0.5, -0.5],
  lrSgd: 0.005, lrAdam: 0.15,
  bandScale: 20,
};

export const SURFACES = { valley, banana, four: fourValleys };
export const SURFACE_IDS = ['valley', 'banana', 'four'];

/** The largest and smallest curvature of the valley (the eigenvalues of its Hessian), for the learning-rate widget. */
export const valleyCurvature = () => ({ min: Math.min(VALLEY.along, VALLEY.across), max: Math.max(VALLEY.along, VALLEY.across) });

/** Gradient descent on the valley multiplies each coordinate by (1 - lr * curvature) per step: it converges when lr < 2 / max curvature. */
export function valleyRates(lr) {
  return { along: 1 - lr * VALLEY.along, across: 1 - lr * VALLEY.across };
}

/** Central finite-difference gradient, for the self-check. */
export function numericGrad(surface, x, y, h = 1e-6) {
  return [
    (surface.f(x + h, y) - surface.f(x - h, y)) / (2 * h),
    (surface.f(x, y + h) - surface.f(x, y - h)) / (2 * h),
  ];
}
