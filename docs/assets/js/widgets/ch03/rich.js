// Plain-text strings write subscripts as d_k or W_Q. rich() turns them into text and <sub> nodes (never innerHTML).

/** "d_k and W_Q" -> ["d", <sub>k</sub>, " and W", <sub>Q</sub>] */
export function rich(str) {
  const out = [];
  const re = /([A-Za-z])_([A-Za-z]\w*)/g;
  let last = 0, m;
  const s = String(str);
  while ((m = re.exec(s))) {
    out.push(s.slice(last, m.index) + m[1]);
    const sub = document.createElement('sub');
    sub.textContent = m[2];
    out.push(sub);
    last = m.index + m[0].length;
  }
  out.push(s.slice(last));
  return out;
}

/** Replace the content of `node` with the rich form of `str`. */
export function setRich(node, str) {
  node.replaceChildren(...rich(str));
  return node;
}
