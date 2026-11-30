// Pan and zoom arithmetic for the graph surfaces (DOM-free, tested in Node).
// A transform { k, x, y } maps a world point (wx, wy) to the screen point (wx * k + x, wy * k + y).

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export const MIN_K = 0.06;
export const MAX_K = 4;

/** Scale and offset that show all of `content` ({w, h}) inside `view` ({w, h}), centered, never larger than maxK. */
export function fitTransform(content, view, { pad = 12, minK = MIN_K, maxK = 1.4 } = {}) {
  const kx = (view.w - 2 * pad) / Math.max(1, content.w);
  const ky = (view.h - 2 * pad) / Math.max(1, content.h);
  const k = clamp(Math.min(kx, ky), minK, maxK);
  return { k, x: (view.w - content.w * k) / 2, y: (view.h - content.h * k) / 2 };
}

/** Zoom by `factor` keeping the world point under the screen point (px, py) where it is. */
export function zoomAt(t, px, py, factor, { minK = MIN_K, maxK = MAX_K } = {}) {
  const k = clamp(t.k * factor, minK, maxK);
  const f = k / t.k;
  return { k, x: px - (px - t.x) * f, y: py - (py - t.y) * f };
}

export function panBy(t, dx, dy) {
  return { k: t.k, x: t.x + dx, y: t.y + dy };
}

/** Same scale, with the world point (wx, wy) in the middle of `view`. */
export function centerOn(t, wx, wy, view) {
  return { k: t.k, x: view.w / 2 - wx * t.k, y: view.h / 2 - wy * t.k };
}

/**
 * Smallest pan (same scale) that brings the world rectangle into `view`, with `pad` px to spare. If the rectangle is
 * larger than the view in an axis, it is centered in that axis.
 */
export function reveal(t, rect, view, pad = 24) {
  const axis = (pos, size, extent, offset) => {
    const lo = pos * t.k + offset, hi = (pos + size) * t.k + offset;
    if (size * t.k + 2 * pad > extent) return extent / 2 - (pos + size / 2) * t.k;
    if (lo < pad) return offset + (pad - lo);
    if (hi > extent - pad) return offset - (hi - (extent - pad));
    return offset;
  };
  return { k: t.k, x: axis(rect.x, rect.w, view.w, t.x), y: axis(rect.y, rect.h, view.h, t.y) };
}

/** Keeps at least `keep` px of the content on screen, so a pan cannot lose the graph. */
export function clampPan(t, content, view, keep = 64) {
  const w = content.w * t.k, h = content.h * t.k;
  return {
    k: t.k,
    x: clamp(t.x, keep - w, view.w - keep),
    y: clamp(t.y, keep - h, view.h - keep),
  };
}

/** The pinch between two points: scale change and the midpoint. */
export function pinch(a0, b0, a1, b1) {
  const d0 = Math.hypot(b0.x - a0.x, b0.y - a0.y) || 1;
  const d1 = Math.hypot(b1.x - a1.x, b1.y - a1.y) || 1;
  return {
    factor: d1 / d0,
    from: { x: (a0.x + b0.x) / 2, y: (a0.y + b0.y) / 2 },
    to: { x: (a1.x + b1.x) / 2, y: (a1.y + b1.y) / 2 },
  };
}

/** Apply a pinch gesture to the transform `t0` that was current when it began. */
export function applyPinch(t0, g, limits) {
  const z = zoomAt(t0, g.from.x, g.from.y, g.factor, limits);
  return panBy(z, g.to.x - g.from.x, g.to.y - g.from.y);
}

/**
 * The node to move to when an arrow key is pressed: among `nodes` ({id, x, y, w, h} in world coordinates) the nearest
 * one whose center lies in the 90-degree cone of the direction ('left' | 'right' | 'up' | 'down') from `from`.
 */
export function neighborInDirection(nodes, from, dir) {
  const cx = from.x + from.w / 2, cy = from.y + from.h / 2;
  const vec = { left: [-1, 0], right: [1, 0], up: [0, -1], down: [0, 1] }[dir];
  let best = null, bestScore = Infinity;
  for (const n of nodes) {
    if (n.id === from.id) continue;
    const dx = n.x + n.w / 2 - cx, dy = n.y + n.h / 2 - cy;
    const along = dx * vec[0] + dy * vec[1];
    if (along <= 0) continue;
    const across = Math.abs(dx * vec[1] - dy * vec[0]);
    if (across > along * 1.6) continue; // outside the cone (a little wider than 90 degrees: boxes are wide)
    const score = along + across * 2;
    if (score < bestScore || (score === bestScore && best && String(n.id) < String(best.id))) { bestScore = score; best = n; }
  }
  return best;
}
