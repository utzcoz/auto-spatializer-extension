import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { deflateSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const ICONS_DIR = join(ROOT, 'public/icons');
mkdirSync(ICONS_DIR, { recursive: true });

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crc]);
}

function encodePng(width, height, rgba) {
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const raw = Buffer.alloc(height * (1 + width * 4));
  for (let y = 0; y < height; y++) {
    raw[y * (1 + width * 4)] = 0;
    rgba.copy(raw, y * (1 + width * 4) + 1, y * width * 4, (y + 1) * width * 4);
  }
  const idat = deflateSync(raw, { level: 9 });
  return Buffer.concat([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function renderIcon(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const cx = (size - 1) / 2;
  const cy = (size - 1) / 2;
  const rCorner = size * 0.22;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const dx = Math.max(0, Math.abs(x - cx) - (size * 0.5 - rCorner));
      const dy = Math.max(0, Math.abs(y - cy) - (size * 0.5 - rCorner));
      const dist = Math.hypot(dx, dy);
      if (dist > rCorner + 0.5) {
        continue;
      }
      const alpha = Math.round(255 * Math.min(1, Math.max(0, rCorner + 0.5 - dist)));

      // Deep slate-indigo gradient background
      const t = (x + y) / (2 * size);
      let r = Math.round(18 + 38 * t);
      let g = Math.round(24 + 52 * t);
      let b = Math.round(58 + 125 * t);

      // Stylized twin-lens 3D XR visor silhouette with cyan-magenta stereo accent
      const nx = (x - cx) / (size * 0.38);
      const ny = (y - cy) / (size * 0.24);
      const inVisor = Math.abs(nx) <= 1 && Math.abs(ny) <= 1 &&
        !(ny > 0.35 && Math.abs(nx) < 0.22);
      const inBorder = Math.abs(nx) <= 1.12 && Math.abs(ny) <= 1.15 && !inVisor;

      if (inBorder) {
        r = 215;
        g = 235;
        b = 255;
      } else if (inVisor) {
        if (nx < 0) {
          r = 45;
          g = 212;
          b = 240; // Left cyan eye
        } else {
          r = 244;
          g = 90;
          b = 175; // Right magenta eye
        }
      }

      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = alpha;
    }
  }
  return encodePng(size, size, rgba);
}

for (const size of [16, 48, 128]) {
  writeFileSync(join(ICONS_DIR, `icon${size}.png`), renderIcon(size));
}
console.log('Generated PNG icons in public/icons/');
