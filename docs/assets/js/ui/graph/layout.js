// Layered graph layout (DOM-free, deterministic). Used by the graph view for the computation graph and for the block
// diagram, and tested in test/graph-layout.test.mjs.
//
//   1. Layers by longest path: a node sits one layer after its latest input. Leaves (no inputs) are then pulled up
//      to just before their first consumer, so a weight is drawn next to the operation that uses it.
//   2. An edge that skips layers gets one invisible "dummy" node in every layer it crosses, so that it takes part
//      in the ordering and the lines do not run through boxes.
//   3. Order inside each layer by barycenter sweeps (down, then up), then a pass of adjacent swaps; the ordering
//      with the fewest crossings seen is kept.
//   4. Positions across the layers: each node moves toward the average of its neighbors, with the order kept and a
//      minimum gap (an isotonic regression, solved exactly by pooling adjacent violators).
//
// Direction 'lr' puts layers in columns (the primary axis is x); 'tb' puts them in rows (the primary axis is y).

const DEFAULTS = { direction: 'lr', layerGap: 56, nodeGap: 16, lane: 12, padding: 12, sweeps: 14, rounds: 8 };

/**
 * @param {{id: any, inputs: any[], w: number, h: number}[]} nodes in a stable order (the tape order). `inputs` that are
 *   not in the list are ignored. The graph must be acyclic.
 * @param {Partial<typeof DEFAULTS>} [options]
 * @returns {{
 *   nodes: {id: any, x: number, y: number, w: number, h: number, layer: number, order: number}[],
 *   edges: {from: any, to: any, points: {x: number, y: number}[]}[],
 *   width: number, height: number, layerCount: number, crossings: number, naiveCrossings: number,
 * }}
 */
export function layoutGraph(nodes, options = {}) {
  const o = { ...DEFAULTS, ...options };
  const lr = o.direction !== 'tb';
  const n = nodes.length;
  if (n === 0) return { nodes: [], edges: [], width: 0, height: 0, layerCount: 0, crossings: 0, naiveCrossings: 0 };

  const index = new Map(nodes.map((nd, i) => [nd.id, i]));
  if (index.size !== n) throw new Error('layoutGraph: node ids must be unique');
  const preds = nodes.map((nd) => [...new Set(nd.inputs.map((id) => index.get(id)).filter((i) => i !== undefined))]);
  const succs = nodes.map(() => []);
  preds.forEach((ps, i) => { for (const p of ps) succs[p].push(i); });

  // --- 1. layers -------------------------------------------------------------------------------
  const layer = new Array(n).fill(0);
  const indeg = preds.map((ps) => ps.length);
  const queue = [];
  for (let i = 0; i < n; i++) if (indeg[i] === 0) queue.push(i);
  let done = 0;
  for (let head = 0; head < queue.length; head++) {
    const u = queue[head];
    done++;
    for (const v of succs[u]) {
      layer[v] = Math.max(layer[v], layer[u] + 1);
      if (--indeg[v] === 0) queue.push(v);
    }
  }
  if (done !== n) throw new Error('layoutGraph: the graph has a cycle');
  for (let i = 0; i < n; i++) {
    if (preds[i].length === 0 && succs[i].length > 0) layer[i] = Math.min(...succs[i].map((v) => layer[v])) - 1;
  }
  const minLayer = Math.min(...layer);
  for (let i = 0; i < n; i++) layer[i] -= minLayer;

  // --- 2. dummy nodes for long edges ------------------------------------------------------------
  // Items 0..n-1 are the real nodes; dummies follow. Each item has a layer and, per adjacent layer, neighbor lists.
  const itemLayer = layer.slice();
  const up = nodes.map(() => []); // neighbors in the previous layer
  const down = nodes.map(() => []); // neighbors in the next layer
  const edgeChains = []; // per edge: [from item, dummy..., to item]
  const lanes = []; // dummy -> true
  for (let v = 0; v < n; v++) {
    for (const u of preds[v]) {
      const chain = [u];
      for (let l = layer[u] + 1; l < layer[v]; l++) {
        const d = itemLayer.length;
        itemLayer.push(l);
        up.push([]);
        down.push([]);
        lanes[d] = true;
        chain.push(d);
      }
      chain.push(v);
      for (let k = 0; k + 1 < chain.length; k++) {
        down[chain[k]].push(chain[k + 1]);
        up[chain[k + 1]].push(chain[k]);
      }
      edgeChains.push({ from: u, to: v, chain });
    }
  }
  const items = itemLayer.length;
  const layerCount = Math.max(...itemLayer) + 1;

  // --- 3. ordering ------------------------------------------------------------------------------
  const layers = Array.from({ length: layerCount }, () => []);
  for (let i = 0; i < items; i++) layers[itemLayer[i]].push(i); // real nodes in tape order, then dummies in edge order
  const pos = new Array(items).fill(0);
  const setPos = () => { for (const l of layers) l.forEach((it, k) => { pos[it] = k; }); };
  setPos();
  const naiveCrossings = countAll(layers, down, pos);

  let best = layers.map((l) => l.slice());
  let bestCross = naiveCrossings;
  const bary = (it, nbrs, fallback) => {
    const ns = nbrs[it];
    if (ns.length === 0) return fallback;
    let s = 0;
    for (const x of ns) s += pos[x];
    return s / ns.length;
  };
  for (let sweep = 0; sweep < o.sweeps && bestCross > 0; sweep++) {
    if (sweep % 2 === 0) {
      for (let l = 1; l < layerCount; l++) reorder(layers[l], (it) => bary(it, up, pos[it]), pos);
    } else {
      for (let l = layerCount - 2; l >= 0; l--) reorder(layers[l], (it) => bary(it, down, pos[it]), pos);
    }
    transpose(layers, up, down, pos);
    const c = countAll(layers, down, pos);
    if (c < bestCross) { bestCross = c; best = layers.map((l) => l.slice()); }
  }
  for (let l = 0; l < layerCount; l++) layers[l] = best[l].slice();
  setPos();
  const crossings = countAll(layers, down, pos);

  // --- 4. coordinates ---------------------------------------------------------------------------
  const crossSize = (it) => (it >= n ? o.lane : lr ? nodes[it].h : nodes[it].w);
  const primarySize = (it) => (it >= n ? 0 : lr ? nodes[it].w : nodes[it].h);
  const cross = new Array(items).fill(0); // center on the cross axis
  // start: stack each layer from 0
  for (const l of layers) {
    let c = 0;
    for (const it of l) { cross[it] = c + crossSize(it) / 2; c += crossSize(it) + o.nodeGap; }
  }
  const settle = (l, desired) => {
    const sizes = l.map(crossSize);
    const placed = isotonic(desired, sizes, o.nodeGap);
    l.forEach((it, k) => { cross[it] = placed[k]; });
  };
  const target = (it, nbrs) => {
    const ns = nbrs(it);
    if (ns.length === 0) return cross[it];
    let s = 0;
    for (const x of ns) s += cross[x];
    return s / ns.length;
  };
  for (let round = 0; round < o.rounds; round++) {
    for (let l = 1; l < layerCount; l++) settle(layers[l], layers[l].map((it) => target(it, (x) => up[x])));
    for (let l = layerCount - 2; l >= 0; l--) settle(layers[l], layers[l].map((it) => target(it, (x) => down[x])));
  }
  for (let l = 0; l < layerCount; l++) settle(layers[l], layers[l].map((it) => target(it, (x) => [...up[x], ...down[x]])));

  // extent on the cross axis
  let lo = Infinity, hi = -Infinity;
  for (let it = 0; it < n; it++) { lo = Math.min(lo, cross[it] - crossSize(it) / 2); hi = Math.max(hi, cross[it] + crossSize(it) / 2); }
  for (let it = n; it < items; it++) { lo = Math.min(lo, cross[it] - crossSize(it) / 2); hi = Math.max(hi, cross[it] + crossSize(it) / 2); }
  const shiftCross = o.padding - lo;
  for (let it = 0; it < items; it++) cross[it] += shiftCross;

  // primary axis: each layer is as thick as its thickest node
  const thick = layers.map((l) => Math.max(0, ...l.map(primarySize)));
  const start = new Array(layerCount);
  let p = o.padding;
  for (let l = 0; l < layerCount; l++) { start[l] = p; p += thick[l] + o.layerGap; }
  const primaryEnd = p - o.layerGap + o.padding;
  const crossEnd = hi + shiftCross + o.padding;

  const outNodes = nodes.map((nd, i) => {
    const w = nd.w, h = nd.h;
    const primary = start[layer[i]] + (thick[layer[i]] - primarySize(i)) / 2; // centered in its layer
    const c = cross[i] - crossSize(i) / 2;
    return {
      id: nd.id, layer: layer[i], order: pos[i], w, h,
      x: lr ? primary : c,
      y: lr ? c : primary,
    };
  });
  const pt = (it) => {
    const prim = start[itemLayer[it]] + thick[itemLayer[it]] / 2;
    return lr ? { x: prim, y: cross[it] } : { x: cross[it], y: prim };
  };
  const outEdges = edgeChains.map(({ from, to, chain }) => {
    const a = outNodes[from], b = outNodes[to];
    const points = [];
    points.push(lr ? { x: a.x + a.w, y: a.y + a.h / 2 } : { x: a.x + a.w / 2, y: a.y + a.h });
    for (let k = 1; k + 1 < chain.length; k++) points.push(pt(chain[k]));
    points.push(lr ? { x: b.x, y: b.y + b.h / 2 } : { x: b.x + b.w / 2, y: b.y });
    return { from: nodes[from].id, to: nodes[to].id, points };
  });

  return {
    nodes: outNodes,
    edges: outEdges,
    width: lr ? primaryEnd : crossEnd,
    height: lr ? crossEnd : primaryEnd,
    layerCount,
    crossings,
    naiveCrossings,
  };
}

// Sort one layer by `key`, keeping the old order for ties, and refresh positions.
function reorder(layerItems, key, pos) {
  const keyed = layerItems.map((it, k) => ({ it, k, b: key(it) }));
  keyed.sort((a, b) => a.b - b.b || a.k - b.k);
  keyed.forEach((e, k) => { layerItems[k] = e.it; pos[e.it] = k; });
}

// Number of crossings between layer l and l+1 for the current positions.
function crossingsBetween(upper, down, pos) {
  const es = [];
  for (const u of upper) for (const v of down[u]) es.push([pos[u], pos[v]]);
  let c = 0;
  for (let i = 0; i < es.length; i++) {
    for (let j = i + 1; j < es.length; j++) {
      const du = es[i][0] - es[j][0], dv = es[i][1] - es[j][1];
      if (du * dv < 0) c++;
    }
  }
  return c;
}

function countAll(layers, down, pos) {
  let c = 0;
  for (let l = 0; l + 1 < layers.length; l++) c += crossingsBetween(layers[l], down, pos);
  return c;
}

// Crossings the edges of items a and b (a left of b, in the same layer) make with each other, towards both sides.
function pairCrossings(a, b, up, down, pos) {
  let c = 0;
  for (const nbrs of [up, down]) {
    for (const x of nbrs[a]) for (const y of nbrs[b]) if (pos[x] > pos[y]) c++;
  }
  return c;
}

// Swap neighbors in a layer while that removes crossings.
function transpose(layers, up, down, pos) {
  let improved = true;
  let guard = 0;
  while (improved && guard++ < 12) {
    improved = false;
    for (const l of layers) {
      for (let k = 0; k + 1 < l.length; k++) {
        const a = l[k], b = l[k + 1];
        if (pairCrossings(b, a, up, down, pos) < pairCrossings(a, b, up, down, pos)) {
          l[k] = b; l[k + 1] = a;
          pos[b] = k; pos[a] = k + 1;
          improved = true;
        }
      }
    }
  }
}

/**
 * Centers closest (in least squares) to `desired` that keep their order and are at least
 * (size_i + size_j) / 2 + gap apart. Pool adjacent violators on the shifted values.
 */
export function isotonic(desired, sizes, gap) {
  const m = desired.length;
  const offset = new Array(m).fill(0);
  for (let i = 1; i < m; i++) offset[i] = offset[i - 1] + (sizes[i - 1] + sizes[i]) / 2 + gap;
  const blocks = []; // { sum, count }
  for (let i = 0; i < m; i++) {
    blocks.push({ sum: desired[i] - offset[i], count: 1 });
    while (blocks.length > 1) {
      const b = blocks[blocks.length - 1], a = blocks[blocks.length - 2];
      if (a.sum / a.count <= b.sum / b.count) break;
      blocks.splice(blocks.length - 2, 2, { sum: a.sum + b.sum, count: a.count + b.count });
    }
  }
  const out = [];
  let i = 0;
  for (const b of blocks) {
    const v = b.sum / b.count;
    for (let k = 0; k < b.count; k++, i++) out.push(v + offset[i]);
  }
  return out;
}

/** Node box size from its label lines (an estimate: the layout is DOM-free). */
export function boxSize(lines, { charWidth = 7.4, padX = 24, minW = 96, maxW = 188, lineH = 17, padY = 12 } = {}) {
  const longest = Math.max(...lines.map((s) => String(s).length));
  return { w: Math.min(maxW, Math.max(minW, Math.ceil(longest * charWidth + padX))), h: Math.ceil(lines.length * lineH + padY) };
}
