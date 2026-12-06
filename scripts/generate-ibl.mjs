#!/usr/bin/env node
/**
 * Generates a compact, seamless 1024x512 equirectangular HDR-tone-mapped
 * cinema twilight IBL environment map at `public/assets/cinema_ibl.png`.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const outPath = path.join(rootDir, 'public/assets/cinema_ibl.png');

const WIDTH = 1024;
const HEIGHT = 512;

function clamp01(v) {
  return v < 0 ? 0 : Math.min(v, 1);
}

function smoothstep(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

// Deterministic hash for subtle starfield & micro-dither (eliminates 8-bit sky banding).
function hash2(x, y) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function buildIblRgb() {
  const rgb = new Uint8Array(WIDTH * HEIGHT * 3);

  for (let y = 0; y < HEIGHT; y++) {
    // v = 0 at zenith (+Y), v = 1 at nadir (-Y)
    const v = (y + 0.5) / HEIGHT;
    const elev = (0.5 - v) * Math.PI; // +pi/2 .. -pi/2
    const sinEl = Math.sin(elev);

    for (let x = 0; x < WIDTH; x++) {
      const u = (x + 0.5) / WIDTH;
      const az = (u - 0.5) * Math.PI * 2; // -pi .. +pi (seamless periodic)

      // Distant layered silhouette ridge around the horizon for 360 VR spatial grounding
      const ridge1 =
        0.045 +
        0.032 * Math.sin(az * 2.0 + 0.6) +
        0.018 * Math.cos(az * 5.0 - 0.4) +
        0.01 * Math.sin(az * 9.0 + 1.3);
      const ridge2 = 0.018 + 0.022 * Math.cos(az * 3.0 - 1.1) + 0.011 * Math.sin(az * 7.0 + 0.2);

      // Base twilight sky dome gradient (calm dark theater luminance, rich color depth)
      let r;
      let g;
      let b;
      if (sinEl >= 0) {
        const horizonFactor = (1 - sinEl) ** 3.2;
        const midFactor = (1 - sinEl) ** 1.45;
        // Deep midnight zenith -> cool twilight azure -> warm ambient theater cove near horizon
        r = 0.018 + 0.045 * midFactor + 0.095 * horizonFactor;
        g = 0.028 + 0.068 * midFactor + 0.105 * horizonFactor;
        b = 0.062 + 0.125 * midFactor + 0.155 * horizonFactor;

        // Soft warm cinema cove glow on left/right periphery & subtle cool key behind screen (-Z)
        const sideGlow = Math.abs(Math.cos(az)) ** 2.5 * horizonFactor;
        r += sideGlow * 0.075;
        g += sideGlow * 0.042;
        b += sideGlow * 0.028;

        const frontHalo = Math.max(0, -Math.sin(az)) ** 3.0 * horizonFactor;
        r += frontHalo * 0.025;
        g += frontHalo * 0.055;
        b += frontHalo * 0.095;

        // Subtle arched nebula band across upper sky
        const nebulaCoord = sinEl - 0.35 - 0.18 * Math.sin(az + 0.9);
        const nebula =
          Math.exp(-nebulaCoord * nebulaCoord * 24.0) *
          (0.5 + 0.5 * Math.cos(az * 2.0 - 0.5)) *
          smoothstep(0.18, 0.55, sinEl);
        r += nebula * 0.032;
        g += nebula * 0.042;
        b += nebula * 0.078;

        // Distant calm alpine/amphitheater silhouette bands near horizon
        if (sinEl < ridge1) {
          const ridgeMask = smoothstep(ridge1, ridge1 - 0.008, sinEl);
          r = r * (1 - ridgeMask * 0.58) + 0.016 * ridgeMask * 0.58;
          g = g * (1 - ridgeMask * 0.58) + 0.026 * ridgeMask * 0.58;
          b = b * (1 - ridgeMask * 0.58) + 0.052 * ridgeMask * 0.58;
        }
        if (sinEl < ridge2) {
          const nearMask = smoothstep(ridge2, ridge2 - 0.006, sinEl);
          r = r * (1 - nearMask * 0.72) + 0.012 * nearMask * 0.72;
          g = g * (1 - nearMask * 0.72) + 0.018 * nearMask * 0.72;
          b = b * (1 - nearMask * 0.72) + 0.034 * nearMask * 0.72;
        }

        // Crisp subtle stars in upper sky (above silhouette ridges)
        if (sinEl > ridge1 + 0.06) {
          const h = hash2(x, y);
          if (h > 0.9968) {
            const starStrength = ((h - 0.9968) / 0.0032) * smoothstep(ridge1 + 0.06, 0.35, sinEl);
            const tint = hash2(x + 17, y + 31);
            r += starStrength * (0.42 + tint * 0.28);
            g += starStrength * (0.48 + tint * 0.22);
            b += starStrength * (0.62 + (1 - tint) * 0.28);
          }
        }
      } else {
        // Ground/floor hemisphere for grounded downward IBL bounce
        const groundFade = (1 + sinEl) ** 2.2;
        r = 0.014 + 0.032 * groundFade;
        g = 0.022 + 0.046 * groundFade;
        b = 0.038 + 0.072 * groundFade;
      }

      // Soft filmic tone curve + 1-LSB dither to prevent smooth gradient banding
      const dither = (hash2(x * 3 + 1, y * 5 + 7) - 0.5) / 255;
      const idx = (y * WIDTH + x) * 3;
      rgb[idx] = Math.round(clamp01(clamp01(r) ** 0.92 + dither) * 255);
      rgb[idx + 1] = Math.round(clamp01(clamp01(g) ** 0.92 + dither) * 255);
      rgb[idx + 2] = Math.round(clamp01(clamp01(b) ** 0.92 + dither) * 255);
    }
  }
  return rgb;
}

// CRC32 table for valid PNG chunks
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) {
    c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC_TABLE[n] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type, data) {
  const typeBytes = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBytes, data])), 0);
  return Buffer.concat([lenBuf, typeBytes, data, crcBuf]);
}

function encodePngRgb(width, height, rgb) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = width * 3;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    const dst = y * (stride + 1);
    raw[dst] = 1; // Sub filter compresses horizontal sky gradients cleanly
    const src = y * stride;
    for (let x = 0; x < stride; x++) {
      const prev = x >= 3 ? rgb[src + x - 3] : 0;
      raw[dst + 1 + x] = (rgb[src + x] - prev) & 0xff;
    }
  }
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    sig,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', idat),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
}

fs.mkdirSync(path.dirname(outPath), { recursive: true });
const png = encodePngRgb(WIDTH, HEIGHT, buildIblRgb());
fs.writeFileSync(outPath, png);
console.log(
  `Generated packaged IBL environment: ${outPath} (${WIDTH}x${HEIGHT}, ${(png.length / 1024).toFixed(1)} KB)`,
);
