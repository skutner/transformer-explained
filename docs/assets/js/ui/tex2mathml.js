// tex2mathml.js: a small TeX-subset to MathML Core converter.
//
//   texToMathML(tex, { display = false })  ->  '<math xmlns="..." display="block|inline">...</math>'
//
// Pure string building: no DOM, no dependencies, runs in Node and in browsers.
// Never throws: unknown commands become <merror><mtext>\cmd</mtext></merror>.
// The supported subset is listed in DEVELOPMENT.md section 3 (plus a few
// harmless extras, see the tables below).

const NS = 'http://www.w3.org/1998/Math/MathML';

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// ---------------------------------------------------------------- tables

const GREEK_LOWER = {
  alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ϵ', varepsilon: 'ε', zeta: 'ζ', eta: 'η',
  theta: 'θ', vartheta: 'ϑ', iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ',
  pi: 'π', varpi: 'ϖ', rho: 'ρ', varrho: 'ϱ', sigma: 'σ', varsigma: 'ς', tau: 'τ', upsilon: 'υ',
  phi: 'ϕ', varphi: 'φ', chi: 'χ', psi: 'ψ', omega: 'ω',
};
// Only the capitals that differ from Latin letters; TeX sets them upright.
const GREEK_UPPER = {
  Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ', Pi: 'Π', Sigma: 'Σ',
  Upsilon: 'Υ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
};
// Symbols that are identifiers (mi). true = keep the browser's italic rule off.
const SYMBOL_MI = {
  ell: ['ℓ', false], infty: ['∞', true], partial: ['∂', false], nabla: ['∇', true],
  top: ['⊤', true], bot: ['⊥', true], hbar: ['ℏ', false], emptyset: ['∅', true],
};
// Operators and relations (mo, class 'op').
const OPERATORS = {
  cdot: '⋅', times: '×', odot: '⊙', oplus: '⊕', otimes: '⊗', pm: '±', mp: '∓', circ: '∘',
  le: '≤', leq: '≤', ge: '≥', geq: '≥', ne: '≠', neq: '≠', approx: '≈', sim: '∼', propto: '∝',
  equiv: '≡', ll: '≪', gg: '≫', in: '∈', notin: '∉', subset: '⊂', subseteq: '⊆', supset: '⊃',
  cup: '∪', cap: '∩', to: '→', rightarrow: '→', leftarrow: '←', leftrightarrow: '↔',
  Rightarrow: '⇒', Leftarrow: '⇐', Leftrightarrow: '⇔', mapsto: '↦', mid: '∣', forall: '∀', exists: '∃',
  setminus: '∖',
};
// Ordinary dots (mo, class 'ord').
const DOTS = { ldots: '…', dots: '…', cdots: '⋯', vdots: '⋮', ddots: '⋱' };
// Named operators. Second field: takes limits (under/over) in display mode.
const FUNCTIONS = {
  sin: 0, cos: 0, tan: 0, sinh: 0, cosh: 0, tanh: 0, log: 0, ln: 0, exp: 0, arg: 0, deg: 0, dim: 0,
  ker: 0, softmax: 0, gcd: 1, max: 1, min: 1, lim: 1, sup: 1, inf: 1, det: 1, Pr: 1, argmax: 1, argmin: 1,
};
const SPACES = {
  ',': '0.1667em', ';': '0.2778em', ':': '0.2222em', '!': '-0.1667em', quad: '1em', qquad: '2em',
  ' ': '0.2222em',
};
const ACCENTS = { hat: '^', tilde: '˜', bar: '¯', vec: '→', dot: '˙', ddot: '¨', overline: '¯' };
const CMD_DELIM = {
  '{': '{', '}': '}', '|': '‖', langle: '⟨', rangle: '⟩', lfloor: '⌊', rfloor: '⌋', lceil: '⌈',
  rceil: '⌉', vert: '|', Vert: '‖', lbrace: '{', rbrace: '}', lVert: '‖', rVert: '‖',
};
const LITERAL_ESCAPES = { '%': '%', '$': '$', '#': '#', '&': '&', _: '_' };
const BB_UPPER_EXC = { C: 'ℂ', H: 'ℍ', N: 'ℕ', P: 'ℙ', Q: 'ℚ', R: 'ℝ', Z: 'ℤ' };
const CAL_UPPER_EXC = { B: 'ℬ', E: 'ℰ', F: 'ℱ', H: 'ℋ', I: 'ℐ', L: 'ℒ', M: 'ℳ', R: 'ℛ' };
const CAL_LOWER_EXC = { e: 'ℯ', g: 'ℊ', o: 'ℴ' };
const FONT_COMMANDS = {
  mathbf: 'bf', boldsymbol: 'bf', bm: 'bf', mathbb: 'bb', mathcal: 'cal', mathrm: 'rm', mathit: 'it',
};

function mapAlpha(ch, font) {
  const c = ch.codePointAt(0);
  const up = c >= 65 && c <= 90, lo = c >= 97 && c <= 122, dg = c >= 48 && c <= 57;
  if (font === 'bf') {
    if (up) return String.fromCodePoint(0x1D400 + c - 65);
    if (lo) return String.fromCodePoint(0x1D41A + c - 97);
    if (dg) return String.fromCodePoint(0x1D7CE + c - 48);
  } else if (font === 'bb') {
    if (up) return BB_UPPER_EXC[ch] ?? String.fromCodePoint(0x1D538 + c - 65);
    if (lo) return String.fromCodePoint(0x1D552 + c - 97);
    if (dg) return String.fromCodePoint(0x1D7D8 + c - 48);
  } else if (font === 'cal') {
    if (up) return CAL_UPPER_EXC[ch] ?? String.fromCodePoint(0x1D49C + c - 65);
    if (lo) return CAL_LOWER_EXC[ch] ?? String.fromCodePoint(0x1D4B6 + c - 97);
  }
  return ch;
}

// ---------------------------------------------------------------- node helpers
// A node is { ml: string, kind, limits? }.
// kind: ord | op (binary or relation) | open | close | punct | fn | large | group | space

const node = (ml, kind = 'ord', extra) => ({ ml, kind, ...extra });
const miNode = (text, attrs = '') => node(`<mi${attrs}>${esc(text)}</mi>`);
const moNode = (text, kind, attrs = '') => node(`<mo${attrs}>${esc(text)}</mo>`, kind);
const mspace = (w) => `<mspace width="${w}"/>`;
const errNode = (text) => node(`<merror><mtext>${esc(text)}</mtext></merror>`);
const rowOf = (nodes) =>
  nodes.length === 1 ? nodes[0].ml : `<mrow>${nodes.map((n) => n.ml).join('')}</mrow>`;
const innerOf = (nodes) => nodes.map((n) => n.ml).join('');

function readCmd(s, i) {
  const re = /[A-Za-z]+/y;
  re.lastIndex = i + 1;
  const m = re.exec(s);
  if (m) return { name: m[0], end: i + 1 + m[0].length };
  if (i + 1 < s.length) {
    const cp = String.fromCodePoint(s.codePointAt(i + 1));
    return { name: cp, end: i + 1 + cp.length };
  }
  return { name: '', end: i + 1 };
}

function findClose(s, i, open = '[', close = ']') {
  let depth = 0;
  for (let j = i + 1; j < s.length; j++) {
    const c = s[j];
    if (c === '\\') { j++; continue; }
    if (c === '{') depth++;
    else if (c === '}') depth--;
    else if (c === close && depth === 0) return j;
  }
  return -1;
}

// TeX sets no operator spacing in script style; browsers keep the dictionary
// spacing, so zero it for plain operators inside sub/superscripts.
const tightOps = (ml) => ml.replace(/<mo( form="prefix")?>/g, '<mo$1 lspace="0" rspace="0">');

const primeText = (n) => (n === 1 ? '′' : n === 2 ? '″' : n === 3 ? '‴' : '′'.repeat(n));

// ---------------------------------------------------------------- parser

class Parser {
  constructor(src, display) {
    this.s = src;
    this.i = 0;
    this.display = display;
    this.font = null;
    this.depth = 0;
  }

  eof() { return this.i >= this.s.length; }

  skipWs() {
    while (this.i < this.s.length && /\s/.test(this.s[this.i])) this.i++;
  }

  // Which list-ending token is at the cursor (not consumed), or null.
  peekStop() {
    this.skipWs();
    const c = this.s[this.i];
    if (c === '}') return '}';
    if (c === '&') return '&';
    if (c === '\\') {
      const { name } = readCmd(this.s, this.i);
      if (name === '\\') return 'cr';
      if (name === 'right') return 'right';
      if (name === 'end') return 'end';
    }
    return null;
  }

  // Consume a list-ending token that the current context did not expect.
  stray() {
    const t = this.peekStop();
    if (t === '}' || t === '&') { this.i++; return errNode(t); }
    const { end } = readCmd(this.s, this.i);
    this.i = end;
    return errNode(t === 'cr' ? '\\\\' : `\\${t}`);
  }

  // Parse atoms into `out` until one of the tokens in `terminators` or the end.
  // Returns the terminator found (cursor on it) or null at end of input.
  parseUntil(out, terminators) {
    if (++this.depth > 150) throw new Error('nesting too deep');
    try {
      for (;;) {
        this.skipWs();
        if (this.eof()) return null;
        const stop = this.peekStop();
        if (stop) {
          if (terminators.has(stop)) return stop;
          out.push(this.stray());
          continue;
        }
        this.pushNode(out, this.parseScripted(out.length ? out[out.length - 1].kind : 'start'));
      }
    } finally {
      this.depth--;
    }
  }

  pushNode(out, nd) {
    const prev = out[out.length - 1];
    // Thin space before a named operator after an operand (x \log y), and after
    // it when an operand follows (\log p).
    if (prev && nd.kind === 'fn' && ['ord', 'close', 'group'].includes(prev.kind)) {
      out.push(node(mspace('0.1667em'), 'space'));
    }
    if (prev && prev.kind === 'fn' && ['ord', 'fn', 'large'].includes(nd.kind)) {
      out.push(node(mspace('0.1667em'), 'space'));
    }
    out.push(nd);
  }

  parseAll() {
    const out = [];
    this.parseUntil(out, new Set());
    return out;
  }

  fragment(str) {
    const p = new Parser(str, this.display);
    p.font = this.font;
    return rowOf(p.parseAll());
  }

  // One atom with its scripts: ^ _ and primes.
  parseScripted(prev) {
    this.skipWs();
    const c0 = this.s[this.i];
    let base;
    if (c0 === '^' || c0 === '_' || c0 === "'") base = node('<mrow></mrow>');
    else base = this.parseAtom(prev);
    let sub = null, sup = null, primes = 0;
    for (;;) {
      this.skipWs();
      const c = this.s[this.i];
      if (c === '^') { this.i++; sup = tightOps(this.parseArg()); }
      else if (c === '_') { this.i++; sub = tightOps(this.parseArg()); }
      else if (c === "'") { this.i++; primes++; }
      else break;
    }
    if (primes) {
      const p = `<mo>${primeText(primes)}</mo>`;
      sup = sup === null ? p : `<mrow>${p}${sup}</mrow>`;
    }
    if (sub === null && sup === null) return base;
    const useLimits = base.limits && this.display;
    let ml;
    if (useLimits) {
      if (sub !== null && sup !== null) ml = `<munderover>${base.ml}${sub}${sup}</munderover>`;
      else if (sub !== null) ml = `<munder>${base.ml}${sub}</munder>`;
      else ml = `<mover>${base.ml}${sup}</mover>`;
    } else if (sub !== null && sup !== null) ml = `<msubsup>${base.ml}${sub}${sup}</msubsup>`;
    else if (sub !== null) ml = `<msub>${base.ml}${sub}</msub>`;
    else ml = `<msup>${base.ml}${sup}</msup>`;
    return node(ml, base.kind === 'op' ? 'ord' : base.kind);
  }

  // An argument: a {group} or one bare atom. Returns MathML string.
  parseArg() {
    this.skipWs();
    if (this.eof()) return '<mrow></mrow>';
    if (this.s[this.i] === '{') {
      this.i++;
      const out = [];
      if (this.parseUntil(out, new Set(['}'])) === '}') this.i++;
      return rowOf(out);
    }
    if (this.peekStop()) return '<mrow></mrow>';
    return this.parseAtom('start', true).ml;
  }

  parseAtom(prev, single = false) {
    const s = this.s;
    const c = s[this.i];

    if (c === '{') {
      this.i++;
      const out = [];
      if (this.parseUntil(out, new Set(['}'])) === '}') this.i++;
      return node(rowOf(out), 'ord');
    }
    if (c === '\\') return this.parseCommand(prev);

    if (/[0-9]/.test(c) || (c === '.' && /[0-9]/.test(s[this.i + 1] ?? ''))) {
      let text;
      if (single) text = c;
      else {
        const re = /\d*\.?\d+|\d+/y;
        re.lastIndex = this.i;
        text = re.exec(s)[0];
      }
      this.i += text.length;
      if (this.font === 'bf' || this.font === 'bb') text = [...text].map((d) => mapAlpha(d, this.font)).join('');
      return node(`<mn>${esc(text)}</mn>`);
    }

    const cp = String.fromCodePoint(s.codePointAt(this.i));
    if (/\p{L}/u.test(cp)) return this.letter(cp);

    this.i += cp.length;
    switch (cp) {
      case '+':
      case '-': {
        const text = cp === '-' ? '−' : '+';
        const prefix = ['start', 'op', 'open', 'punct', 'large'].includes(prev);
        return moNode(text, 'op', prefix ? ' form="prefix"' : '');
      }
      case '=': case '<': case '>': return moNode(cp, 'op');
      case ',': case ';': return moNode(cp, 'punct');
      case ':': return moNode(':', 'op');
      case '!': case '/': case '?': case '.': return moNode(cp, 'ord');
      case '*': return moNode('∗', 'op');
      case '(': case '[': return moNode(cp, 'open', ' stretchy="false"');
      case ')': case ']': return moNode(cp, 'close', ' stretchy="false"');
      case '|': return moNode('|', 'ord', ' stretchy="false"');
      case '~': return node(mspace('0.25em'), 'space');
      default: return moNode(cp, 'ord');
    }
  }

  letter(cp) {
    const f = this.font;
    if (f === 'rm') {
      let run = '';
      let j = this.i;
      while (j < this.s.length) {
        const ch = String.fromCodePoint(this.s.codePointAt(j));
        if (!/\p{L}/u.test(ch)) break;
        run += ch;
        j += ch.length;
      }
      this.i = j;
      return [...run].length === 1 ? miNode(run, ' mathvariant="normal"') : miNode(run);
    }
    this.i += cp.length;
    if (f === 'bf' || f === 'bb' || f === 'cal') return miNode(mapAlpha(cp, f));
    return miNode(cp);
  }

  readDelim() {
    this.skipWs();
    if (this.eof()) return '';
    const c = this.s[this.i];
    if (c === '\\') {
      const { name, end } = readCmd(this.s, this.i);
      this.i = end;
      return CMD_DELIM[name] ?? '';
    }
    this.i++;
    return c === '.' ? '' : c;
  }

  parseCommand(prev) {
    const { name, end } = readCmd(this.s, this.i);
    this.i = end;

    if (Object.hasOwn(GREEK_LOWER, name)) return miNode(GREEK_LOWER[name]);
    if (Object.hasOwn(GREEK_UPPER, name)) return miNode(GREEK_UPPER[name], ' mathvariant="normal"');
    if (Object.hasOwn(SYMBOL_MI, name)) {
      const [ch, upright] = SYMBOL_MI[name];
      return miNode(ch, upright ? ' mathvariant="normal"' : '');
    }
    if (Object.hasOwn(OPERATORS, name)) {
      const text = OPERATORS[name];
      const unary = (name === 'pm' || name === 'mp') && ['start', 'op', 'open', 'punct', 'large'].includes(prev);
      return moNode(text, 'op', unary ? ' form="prefix"' : '');
    }
    if (Object.hasOwn(DOTS, name)) return moNode(DOTS[name], 'ord', ' lspace="0" rspace="0"');
    if (Object.hasOwn(FUNCTIONS, name)) {
      const nd = miNode(name);
      nd.kind = 'fn';
      if (FUNCTIONS[name]) nd.limits = true;
      return nd;
    }
    if (Object.hasOwn(SPACES, name)) return node(mspace(SPACES[name]), 'space');
    if (Object.hasOwn(CMD_DELIM, name)) {
      return moNode(CMD_DELIM[name], 'ord', ' stretchy="false"');
    }
    if (Object.hasOwn(LITERAL_ESCAPES, name)) return moNode(LITERAL_ESCAPES[name], 'ord');
    if (Object.hasOwn(FONT_COMMANDS, name)) {
      const saved = this.font;
      this.font = FONT_COMMANDS[name] === 'it' ? null : FONT_COMMANDS[name];
      const ml = this.parseArg();
      this.font = saved;
      return node(ml);
    }
    if (Object.hasOwn(ACCENTS, name)) {
      const base = this.parseArg();
      const stretch = name === 'bar' || name === 'overline' ? 'true' : 'false';
      return node(`<mover accent="true">${base}<mo stretchy="${stretch}">${ACCENTS[name]}</mo></mover>`);
    }

    switch (name) {
      case 'prime': return moNode('′', 'ord');
      case 'sum': return largeOp('∑', true);
      case 'prod': return largeOp('∏', true);
      case 'int': return largeOp('∫', false);
      case 'frac':
      case 'dfrac':
      case 'tfrac': {
        const a = this.parseArg();
        const b = this.parseArg();
        return node(`<mfrac>${a}${b}</mfrac>`);
      }
      case 'sqrt': {
        this.skipWs();
        let index = null;
        if (this.s[this.i] === '[') {
          const close = findClose(this.s, this.i);
          if (close > 0) {
            index = this.fragment(this.s.slice(this.i + 1, close));
            this.i = close + 1;
          }
        }
        const body = this.parseArg();
        return node(index !== null ? `<mroot>${body}${index}</mroot>` : `<msqrt>${body}</msqrt>`);
      }
      case 'text':
      case 'textrm':
      case 'mbox': return this.parseText();
      case 'operatorname': {
        const saved = this.font;
        this.font = 'rm';
        const ml = this.parseArg();
        this.font = saved;
        return node(ml, 'fn');
      }
      case 'left': return this.parseLeftRight();
      case 'begin': return this.parseEnv();
      default:
        return errNode(`\\${name}`);
    }
  }

  parseText() {
    this.skipWs();
    let text;
    if (this.s[this.i] === '{') {
      let depth = 0, j = this.i;
      for (; j < this.s.length; j++) {
        if (this.s[j] === '{') depth++;
        else if (this.s[j] === '}' && --depth === 0) break;
      }
      text = this.s.slice(this.i + 1, j);
      this.i = Math.min(j + 1, this.s.length);
    } else {
      text = this.s[this.i] ?? '';
      this.i += text.length;
    }
    text = text.replace(/^ +| +$/g, (m) => ' '.repeat(m.length));
    return node(`<mtext>${esc(text)}</mtext>`);
  }

  parseLeftRight() {
    const open = this.readDelim();
    const out = [];
    const found = this.parseUntil(out, new Set(['right']));
    let close = '';
    if (found === 'right') {
      this.i = readCmd(this.s, this.i).end;
      close = this.readDelim();
    }
    const fence = (ch, form) =>
      ch ? `<mo fence="true" stretchy="true" form="${form}">${esc(ch)}</mo>` : '';
    return node(`<mrow>${fence(open, 'prefix')}${innerOf(out)}${fence(close, 'postfix')}</mrow>`, 'group');
  }

  parseEnv() {
    this.skipWs();
    let envName = '';
    if (this.s[this.i] === '{') {
      const close = this.s.indexOf('}', this.i);
      if (close > 0) {
        envName = this.s.slice(this.i + 1, close).trim();
        this.i = close + 1;
      }
    }
    const rows = [[]];
    let cell = [];
    for (;;) {
      const stop = this.parseUntil(cell, new Set(['&', 'cr', 'end']));
      if (stop === '&') { this.i++; rows[rows.length - 1].push(cell); cell = []; continue; }
      if (stop === 'cr') {
        this.i = readCmd(this.s, this.i).end;
        rows[rows.length - 1].push(cell);
        rows.push([]);
        cell = [];
        continue;
      }
      if (stop === 'end') {
        this.i = readCmd(this.s, this.i).end;
        this.skipWs();
        if (this.s[this.i] === '{') {
          const close = this.s.indexOf('}', this.i);
          if (close > 0) this.i = close + 1;
        }
      }
      rows[rows.length - 1].push(cell);
      break;
    }
    // Drop the empty row left by a trailing \\.
    const last = rows[rows.length - 1];
    if (rows.length > 1 && last.length === 1 && last[0].length === 0) rows.pop();

    const leftAlign = envName === 'cases';
    const tdAttr = leftAlign ? ' style="text-align: left"' : '';
    const table = `<mtable>${rows
      .map((r) => `<mtr>${r.map((c) => `<mtd${tdAttr}>${rowOf(c)}</mtd>`).join('')}</mtr>`)
      .join('')}</mtable>`;
    const fence = (ch, form) => `<mo fence="true" stretchy="true" form="${form}">${esc(ch)}</mo>`;
    const delims = { bmatrix: ['[', ']'], pmatrix: ['(', ')'], vmatrix: ['|', '|'], Bmatrix: ['{', '}'],
      cases: ['{', ''], matrix: ['', ''] };
    if (!Object.hasOwn(delims, envName)) {
      return node(`<mrow>${errNode(`\\begin{${envName}}`).ml}${table}</mrow>`, 'group');
    }
    const [l, r] = delims[envName];
    return node(`<mrow>${l ? fence(l, 'prefix') : ''}${table}${r ? fence(r, 'postfix') : ''}</mrow>`, 'group');
  }
}

function largeOp(ch, limits) {
  return node(`<mo largeop="true" stretchy="false">${ch}</mo>`, 'large', { limits });
}

// ---------------------------------------------------------------- public API

export function texToMathML(tex, { display = false } = {}) {
  const src = String(tex ?? '');
  const open = `<math xmlns="${NS}" display="${display ? 'block' : 'inline'}">`;
  let body;
  try {
    body = innerOf(new Parser(src, !!display).parseAll());
  } catch {
    body = `<merror><mtext>${esc(src)}</mtext></merror>`;
  }
  return `${open}${body}</math>`;
}
