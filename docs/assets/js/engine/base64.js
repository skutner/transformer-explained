// Base64 for typed arrays, written by hand so it works in Node and in a Web
// Worker alike (no Buffer, no btoa/atob needed).

const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const LOOKUP = new Int16Array(128).fill(-1);
for (let i = 0; i < ALPHABET.length; i++) LOOKUP[ALPHABET.charCodeAt(i)] = i;

/** Uint8Array -> base64 string. */
export function bytesToBase64(bytes) {
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
    out += ALPHABET[b0 >> 2];
    out += ALPHABET[((b0 & 3) << 4) | (b1 >> 4)];
    out += i + 1 < bytes.length ? ALPHABET[((b1 & 15) << 2) | (b2 >> 6)] : '=';
    out += i + 2 < bytes.length ? ALPHABET[b2 & 63] : '=';
  }
  return out;
}

/** base64 string -> Uint8Array. */
export function base64ToBytes(text) {
  let padding = 0;
  if (text.endsWith('==')) padding = 2;
  else if (text.endsWith('=')) padding = 1;
  const bytes = new Uint8Array((text.length / 4) * 3 - padding);
  let o = 0;
  for (let i = 0; i < text.length; i += 4) {
    const c0 = LOOKUP[text.charCodeAt(i)];
    const c1 = LOOKUP[text.charCodeAt(i + 1)];
    const c2 = text[i + 2] === '=' ? 0 : LOOKUP[text.charCodeAt(i + 2)];
    const c3 = text[i + 3] === '=' ? 0 : LOOKUP[text.charCodeAt(i + 3)];
    if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) throw new Error('base64ToBytes: bad character');
    if (o < bytes.length) bytes[o++] = (c0 << 2) | (c1 >> 4);
    if (o < bytes.length) bytes[o++] = ((c1 & 15) << 4) | (c2 >> 2);
    if (o < bytes.length) bytes[o++] = ((c2 & 3) << 6) | c3;
  }
  return bytes;
}

/** Float array -> base64 of its values as little-endian Float32 bytes. */
export function float32ToBase64(values) {
  const view = new DataView(new ArrayBuffer(values.length * 4));
  for (let i = 0; i < values.length; i++) view.setFloat32(i * 4, values[i], true);
  return bytesToBase64(new Uint8Array(view.buffer));
}

/** Inverse of float32ToBase64. Returns a plain Float32Array. */
export function base64ToFloat32(text) {
  const bytes = base64ToBytes(text);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(bytes.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}
