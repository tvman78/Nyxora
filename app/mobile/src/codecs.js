// Audio file helpers for the on-device engine: header sniffing (so decoding keeps the source sample rate),
// WAV writing (16/24/32-bit PCM, 32-bit float) and a lossless FLAC encoder (16/24-bit).

// ------------------------------------------------------------------ sniffing
const ascii = (v, o, n) => String.fromCharCode(...new Uint8Array(v.buffer, v.byteOffset + o, n));

/** Returns { format, sr, channels, subtype, frames? } from the first bytes of a file (best effort). */
export function sniff(buf) {
  const v = new DataView(buf instanceof ArrayBuffer ? buf : buf.buffer, buf.byteOffset || 0);
  const len = v.byteLength;
  const out = { format: "unknown", sr: 0, channels: 0, subtype: "PCM_24" };
  if (len < 12) return out;
  const tag = ascii(v, 0, 4);
  if ((tag === "RIFF" || tag === "RF64") && ascii(v, 8, 4) === "WAVE") {
    out.format = "WAV";
    for (let o = 12; o + 8 <= len;) {
      const id = ascii(v, o, 4), size = v.getUint32(o + 4, true);
      if (id === "fmt ") {
        let fmt = v.getUint16(o + 8, true);
        out.channels = v.getUint16(o + 10, true); out.sr = v.getUint32(o + 12, true);
        const bits = v.getUint16(o + 22, true);
        if (fmt === 0xfffe && size >= 40) fmt = v.getUint16(o + 32, true);
        out.subtype = fmt === 3 ? "FLOAT" : bits <= 16 ? "PCM_16" : bits <= 24 ? "PCM_24" : "PCM_32";
      }
      if (id === "data") { if (out.channels) out.frames = Math.floor(size / (out.channels * ({ PCM_16: 2, PCM_24: 3 }[out.subtype] || 4))); break; }
      o += 8 + size + (size & 1);
    }
    return out;
  }
  if (tag === "fLaC") {
    // STREAMINFO: 20 bits sample rate, 3 bits channels-1, 5 bits bps-1, 36 bits total samples
    const b = new Uint8Array(v.buffer, v.byteOffset + 8 + 10, 8);
    out.format = "FLAC";
    out.sr = (b[0] << 12) | (b[1] << 4) | (b[2] >> 4);
    out.channels = ((b[2] >> 1) & 7) + 1;
    const bps = (((b[2] & 1) << 4) | (b[3] >> 4)) + 1;
    out.subtype = bps <= 16 ? "PCM_16" : "PCM_24";
    out.frames = (b[3] & 15) * 2 ** 32 + ((b[4] << 24) >>> 0) + (b[5] << 16) + (b[6] << 8) + b[7];
    return out;
  }
  if (tag === "OggS") {
    for (let o = 0; o + 20 < Math.min(len, 4096); o++) {
      if (ascii(v, o, 8) === "OpusHead") { out.format = "OGG"; out.channels = v.getUint8(o + 9); out.sr = 48000; return out; }
      if (v.getUint8(o) === 1 && ascii(v, o + 1, 6) === "vorbis") { out.format = "OGG"; out.channels = v.getUint8(o + 11); out.sr = v.getUint32(o + 12, true); return out; }
    }
    return out;
  }
  if (ascii(v, 4, 4) === "ftyp") return mp4(v, out);
  // MP3: skip an ID3v2 tag, then read the first frame header
  let o = 0;
  if (ascii(v, 0, 3) === "ID3") o = 10 + ((v.getUint8(6) << 21) | (v.getUint8(7) << 14) | (v.getUint8(8) << 7) | v.getUint8(9));
  for (; o + 4 < Math.min(len, o + 65536); o++) {
    if (v.getUint8(o) !== 0xff || (v.getUint8(o + 1) & 0xe0) !== 0xe0) continue;
    const h = v.getUint8(o + 1), ver = (h >> 3) & 3, layer = (h >> 1) & 3, ri = (v.getUint8(o + 2) >> 2) & 3;
    if (ver === 1 || layer === 0 || ri === 3) continue;
    const base = [44100, 48000, 32000][ri];
    out.format = "MP3"; out.sr = ver === 3 ? base : ver === 2 ? base / 2 : base / 4;
    out.channels = (v.getUint8(o + 3) >> 6) === 3 ? 1 : 2;
    return out;
  }
  return out;
}

function mp4(v, out) {
  out.format = "MP4";
  const walk = (start, end, depth) => {
    for (let o = start; o + 8 <= end;) {
      let size = v.getUint32(o), hdr = 8;
      const type = ascii(v, o + 4, 4);
      if (size === 1) { size = Number(v.getBigUint64(o + 8)); hdr = 16; }
      if (size === 0) size = end - o;
      if (size < hdr || o + size > v.byteLength + 1e9) return;
      if (["moov", "trak", "mdia", "minf", "stbl"].includes(type)) walk(o + hdr, Math.min(o + size, v.byteLength), depth + 1);
      if (type === "stsd" && o + 16 + 36 <= v.byteLength) {
        const e = o + 16; // first sample entry
        const fmt = ascii(v, e + 4, 4);
        if (["mp4a", "alac", "Opus", "fLaC", "ac-3", "ec-3"].includes(fmt)) {
          out.channels = v.getUint16(e + 24); out.sr = v.getUint32(e + 32) >>> 16;
          if (fmt === "alac") out.subtype = "PCM_24";
        }
      }
      o += size;
      if (out.sr) return;
    }
  };
  walk(8 + v.getUint32(0) - 8, v.byteLength, 0);
  return out;
}

// ------------------------------------------------------------------ WAV
function tpdf(bits, seed = 0x9e3779b9) {
  let a = seed >>> 0;
  const r = () => { a ^= a << 13; a >>>= 0; a ^= a >>> 17; a ^= a << 5; a >>>= 0; return a / 4294967296; };
  const lsb = 1 / 2 ** (bits - 1);
  return () => (r() - r()) * lsb;
}
/** Quantise to integers (TPDF dither for 16-bit, like the desktop engine). */
export function toInt(channels, bits) {
  const max = 2 ** (bits - 1), dither = bits === 16 ? tpdf(16) : null;
  return channels.map((c) => {
    const o = new Int32Array(c.length);
    for (let i = 0; i < c.length; i++) {
      let v = c[i] + (dither ? dither() : 0);
      v = Math.max(-1, Math.min(1, v));
      o[i] = Math.max(-max, Math.min(max - 1, Math.round(v * max)));
    }
    return o;
  });
}
export function encodeWav(channels, sr, subtype = "PCM_24") {
  const nc = channels.length, n = channels[0].length;
  const bytes = { PCM_16: 2, PCM_24: 3, PCM_32: 4, FLOAT: 4 }[subtype] || 3;
  const dataLen = n * nc * bytes, buf = new ArrayBuffer(44 + dataLen), v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + dataLen, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, subtype === "FLOAT" ? 3 : 1, true); v.setUint16(22, nc, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * nc * bytes, true); v.setUint16(32, nc * bytes, true); v.setUint16(34, bytes * 8, true);
  w(36, "data"); v.setUint32(40, dataLen, true);
  let o = 44;
  if (subtype === "FLOAT") {
    for (let i = 0; i < n; i++) for (let c = 0; c < nc; c++) { v.setFloat32(o, channels[c][i], true); o += 4; }
  } else {
    const ints = toInt(channels, bytes * 8);
    for (let i = 0; i < n; i++) for (let c = 0; c < nc; c++) {
      const s = ints[c][i];
      if (bytes === 2) v.setInt16(o, s, true);
      else if (bytes === 3) { v.setUint8(o, s & 255); v.setUint8(o + 1, (s >> 8) & 255); v.setUint8(o + 2, (s >> 16) & 255); }
      else v.setInt32(o, s, true);
      o += bytes;
    }
  }
  return new Uint8Array(buf);
}

// ------------------------------------------------------------------ FLAC (lossless)
class BitWriter {
  constructor(cap = 1 << 16) { this.buf = new Uint8Array(cap); this.pos = 0; this.cur = 0; this.nbits = 0; }
  ensure(extra) { if (this.pos + extra >= this.buf.length) { const b = new Uint8Array(Math.max(this.buf.length * 2, this.pos + extra + 1024)); b.set(this.buf); this.buf = b; } }
  /** Append the low `bits` bits of a non-negative integer value (bits <= 32), most significant first. */
  write(value, bits) {
    while (bits > 0) {
      const take = Math.min(bits, 8 - this.nbits), shift = bits - take, p = 2 ** shift;
      const part = Math.floor(value / p);
      this.cur = (this.cur << take) | part; this.nbits += take; bits -= take;
      value -= part * p;
      if (this.nbits === 8) { this.ensure(1); this.buf[this.pos++] = this.cur; this.cur = 0; this.nbits = 0; }
    }
  }
  signed(value, bits) { this.write(value < 0 ? value + 2 ** bits : value, bits); }
  unary(q) { while (q >= 24) { this.write(0, 24); q -= 24; } this.write(1, q + 1); }
  align() { if (this.nbits) this.write(0, 8 - this.nbits); }
  bytes() { return this.buf.subarray(0, this.pos); }
}const CRC8 = new Uint8Array(256), CRC16 = new Uint16Array(256);
for (let i = 0; i < 256; i++) {
  let c = i; for (let k = 0; k < 8; k++) c = c & 0x80 ? ((c << 1) ^ 0x07) & 255 : (c << 1) & 255; CRC8[i] = c;
  let d = i << 8; for (let k = 0; k < 8; k++) d = d & 0x8000 ? ((d << 1) ^ 0x8005) & 0xffff : (d << 1) & 0xffff; CRC16[i] = d;
}
const crc8 = (b, s, e) => { let c = 0; for (let i = s; i < e; i++) c = CRC8[c ^ b[i]]; return c; };
const crc16 = (b, s, e) => { let c = 0; for (let i = s; i < e; i++) c = ((c << 8) & 0xffff) ^ CRC16[(c >> 8) ^ b[i]]; return c; };

function residual(x, order, out) { // fixed predictors (FLAC spec)
  const n = x.length;
  for (let i = order; i < n; i++) {
    switch (order) {
      case 0: out[i] = x[i]; break;
      case 1: out[i] = x[i] - x[i - 1]; break;
      case 2: out[i] = x[i] - 2 * x[i - 1] + x[i - 2]; break;
      case 3: out[i] = x[i] - 3 * x[i - 1] + 3 * x[i - 2] - x[i - 3]; break;
      default: out[i] = x[i] - 4 * x[i - 1] + 6 * x[i - 2] - 4 * x[i - 3] + x[i - 4];
    }
  }
}
const zig = (v) => (v >= 0 ? 2 * v : -2 * v - 1);
function riceCost(res, start, end) { // best parameter and bit cost for one partition
  let sum = 0;
  for (let i = start; i < end; i++) sum += zig(res[i]);
  const cnt = end - start;
  let best = 0, bestBits = Infinity;
  const mean = cnt ? sum / cnt : 0;
  const guess = mean > 0 ? Math.max(0, Math.floor(Math.log2(mean))) : 0;
  for (let k = Math.max(0, guess - 1); k <= Math.min(30, guess + 1); k++) {
    let bits = cnt * (k + 1);
    for (let i = start; i < end; i++) bits += Math.floor(zig(res[i]) / 2 ** k);
    if (bits < bestBits) { bestBits = bits; best = k; }
  }
  return [best, bestBits];
}
function planSubframe(x, bps, scratch) {
  const n = x.length;
  let constant = true;
  for (let i = 1; i < n && constant; i++) if (x[i] !== x[0]) constant = false;
  if (constant) return { type: "constant", bits: bps };
  let best = { type: "verbatim", bits: n * bps };
  for (let order = 0; order <= Math.min(4, n - 1); order++) {
    residual(x, order, scratch);
    for (let porder = 0; porder <= 6; porder++) {
      const parts = 1 << porder;
      if (n % parts || n / parts <= order) break;
      const psize = n / parts;
      let bits = order * bps + 4 + 6, params = [];
      for (let p = 0; p < parts; p++) {
        const s = p === 0 ? order : p * psize, e = (p + 1) * psize;
        const [k, b] = riceCost(scratch, s, e);
        if (k > 14) { bits = Infinity; break; } // keep the 4-bit Rice parameter form
        params.push(k); bits += 4 + b;
      }
      if (bits < best.bits) best = { type: "fixed", order, porder, params, bits };
    }
  }
  return best;
}
function writeSubframe(bw, x, bps, plan, scratch) {
  const n = x.length;
  if (plan.type === "constant") { bw.write(0, 8); bw.signed(x[0], bps); return; }
  if (plan.type === "verbatim") { bw.write(1 << 1, 8); for (let i = 0; i < n; i++) bw.signed(x[i], bps); return; }
  const { order, porder, params } = plan;
  bw.write((8 | order) << 1, 8);
  for (let i = 0; i < order; i++) bw.signed(x[i], bps);
  residual(x, order, scratch);
  bw.write(0, 2); bw.write(porder, 4);
  const psize = n >> porder;
  for (let p = 0; p < 1 << porder; p++) {
    const k = params[p];
    bw.write(k, 4);
    const s = p === 0 ? order : p * psize, e = (p + 1) * psize;
    for (let i = s; i < e; i++) {
      const u = zig(scratch[i]), q = Math.floor(u / 2 ** k);
      bw.unary(q);
      if (k) bw.write(u - q * 2 ** k, k);
    }
  }
}
function utf8Number(bw, v) {
  if (v < 0x80) { bw.write(v, 8); return; }
  const bytes = [];
  let lead = 0xc0, n = 2;
  if (v < 0x800) n = 2; else if (v < 0x10000) n = 3; else if (v < 0x200000) n = 4; else if (v < 0x4000000) n = 5; else n = 6;
  for (let i = 0; i < n - 1; i++) { bytes.unshift(0x80 | (v & 0x3f)); v = Math.floor(v / 64); }
  lead = (0xff << (8 - n)) & 0xff;
  bw.write(lead | v, 8);
  for (const b of bytes) bw.write(b, 8);
}
/** Encode integer-quantised channels (from toInt) as FLAC. bps 16 or 24. */
export function encodeFlac(channels, sr, subtype = "PCM_24", blockSize = 4096) {
  const bps = subtype === "PCM_16" ? 16 : 24;
  const ints = toInt(channels, bps);
  const nc = ints.length, n = ints[0].length;
  const bw = new BitWriter(Math.max(1 << 16, Math.ceil(n * nc * bps / 8 * 0.7)));
  // header + STREAMINFO (MD5 left zero = "not computed", which the format allows)
  for (const c of "fLaC") bw.write(c.charCodeAt(0), 8);
  bw.write(0x80, 8); bw.write(34, 24);
  bw.write(blockSize, 16); bw.write(blockSize, 16); bw.write(0, 24); bw.write(0, 24);
  bw.write(sr, 20); bw.write(nc - 1, 3); bw.write(bps - 1, 5);
  bw.write(Math.floor(n / 2 ** 32), 4); bw.write(n % 2 ** 32, 32);
  for (let i = 0; i < 16; i++) bw.write(0, 8);
  const scratch = new Int32Array(blockSize), mid = new Int32Array(blockSize), side = new Int32Array(blockSize);
  const srCode = { 88200: 1, 176400: 2, 192000: 3, 8000: 4, 16000: 5, 22050: 6, 24000: 7, 32000: 8, 44100: 9, 48000: 10, 96000: 11 }[sr];
  for (let start = 0, frame = 0; start < n; start += blockSize, frame++) {
    const bs = Math.min(blockSize, n - start);
    const blocks = ints.map((c) => c.subarray(start, start + bs));
    // stereo: choose independent or mid/side by estimated size
    let assign = nc - 1, subs = blocks, sideBps = [bps, bps];
    if (nc === 2) {
      const m = mid.subarray(0, bs), s = side.subarray(0, bs);
      for (let i = 0; i < bs; i++) { const l = blocks[0][i], r = blocks[1][i]; m[i] = (l + r) >> 1; s[i] = l - r; }
      const sc = scratch.subarray(0, bs);
      const lr = planSubframe(blocks[0], bps, sc).bits + planSubframe(blocks[1], bps, sc).bits;
      const ms = planSubframe(m, bps, sc).bits + planSubframe(s, bps + 1, sc).bits;
      if (ms < lr) { assign = 10; subs = [m, s]; sideBps = [bps, bps + 1]; }
    }
    const fstart = bw.pos;
    bw.write(0x3ffe, 14); bw.write(0, 1); bw.write(0, 1);
    const bsCode = bs === blockSize && blockSize === 4096 ? 12 : 7;
    bw.write(bsCode, 4); bw.write(srCode || 0, 4);
    bw.write(assign, 4); bw.write(bps === 16 ? 4 : 6, 3); bw.write(0, 1);
    utf8Number(bw, frame);
    if (bsCode === 7) bw.write(bs - 1, 16);
    bw.write(crc8(bw.buf, fstart, bw.pos), 8);
    subs.forEach((x, ci) => {
      const b = nc === 2 && assign === 10 ? sideBps[ci] : bps;
      const sc = scratch.subarray(0, bs);
      writeSubframe(bw, x, b, planSubframe(x, b, sc), sc);
    });
    bw.align();
    bw.write(crc16(bw.buf, fstart, bw.pos), 16);
  }
  return bw.bytes().slice();
}
