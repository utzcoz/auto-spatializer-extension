#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const CRX3_MAGIC = Buffer.from('Cr24', 'ascii');
const CRX3_VERSION = 3;
const CRX3_SIGNED_DATA_PREFIX = Buffer.from('CRX3 SignedData\0', 'ascii');

function encodeVarint(value) {
  let n = value >>> 0;
  const out = [];
  while (n >= 0x80) {
    out.push((n & 0x7f) | 0x80);
    n >>>= 7;
  }
  out.push(n);
  return Buffer.from(out);
}

function encodeLengthDelimitedField(fieldNumber, payload) {
  const tag = encodeVarint((fieldNumber << 3) | 2);
  const len = encodeVarint(payload.length);
  return Buffer.concat([tag, len, payload]);
}

function uint32LE(value) {
  const buf = Buffer.alloc(4);
  buf.writeUInt32LE(value >>> 0, 0);
  return buf;
}

export function deriveExtensionId(crxIdBytes) {
  let id = '';
  for (const byte of crxIdBytes) {
    id += String.fromCharCode(97 + ((byte >> 4) & 0x0f));
    id += String.fromCharCode(97 + (byte & 0x0f));
  }
  return id;
}

/**
 * Normalizes a PEM private key supplied via file or CI secret (supports
 * multi-line PEM, CRLF, literal escaped `\n`, or base64-encoded PEM).
 */
export function normalizePemKey(rawKey) {
  if (typeof rawKey !== 'string' || rawKey.trim().length === 0) {
    throw new Error('Missing signing key: set CRX_PRIVATE_KEY or pass --key <key.pem>.');
  }
  let normalized = rawKey.trim().replace(/\r\n/g, '\n');
  if (!normalized.includes('\n') && normalized.includes('\\n')) {
    normalized = normalized.replace(/\\n/g, '\n');
  }
  if (!normalized.includes('-----BEGIN')) {
    const decoded = Buffer.from(normalized, 'base64').toString('utf8').trim();
    if (decoded.includes('-----BEGIN')) {
      normalized = decoded.replace(/\r\n/g, '\n');
    }
  }
  if (!normalized.includes('-----BEGIN')) {
    throw new Error('Invalid CRX_PRIVATE_KEY: expected an RSA private key in PEM format.');
  }
  return `${normalized}\n`;
}

/**
 * Packages a Chrome extension ZIP buffer into a signed CRX3 (.crx) binary
 * using the supplied RSA private key PEM.
 */
export function packCrx3(zipBuffer, privateKeyPem) {
  if (
    !Buffer.isBuffer(zipBuffer) ||
    zipBuffer.length < 4 ||
    zipBuffer.subarray(0, 2).toString('ascii') !== 'PK'
  ) {
    throw new Error('Invalid extension ZIP buffer: expected a valid PKZIP archive.');
  }

  const pem = normalizePemKey(privateKeyPem);
  const privateKey = crypto.createPrivateKey(pem);
  if (privateKey.asymmetricKeyType !== 'rsa') {
    throw new Error(
      `Unsupported CRX_PRIVATE_KEY type "${privateKey.asymmetricKeyType ?? 'unknown'}": expected RSA.`,
    );
  }
  const publicKey = crypto.createPublicKey(privateKey);
  const publicKeyDer = publicKey.export({ type: 'spki', format: 'der' });
  const crxId = crypto.createHash('sha256').update(publicKeyDer).digest().subarray(0, 16);

  // SignedData { optional bytes crx_id = 1; }
  const signedHeaderData = encodeLengthDelimitedField(1, crxId);

  const signer = crypto.createSign('RSA-SHA256');
  signer.update(CRX3_SIGNED_DATA_PREFIX);
  signer.update(uint32LE(signedHeaderData.length));
  signer.update(signedHeaderData);
  signer.update(zipBuffer);
  const signature = signer.sign(privateKey);

  // Self-verify signature before writing output artifact.
  const verifier = crypto.createVerify('RSA-SHA256');
  verifier.update(CRX3_SIGNED_DATA_PREFIX);
  verifier.update(uint32LE(signedHeaderData.length));
  verifier.update(signedHeaderData);
  verifier.update(zipBuffer);
  if (!verifier.verify(publicKey, signature)) {
    throw new Error('CRX3 signature self-verification failed.');
  }

  // AsymmetricKeyProof { optional bytes public_key = 1; optional bytes signature = 2; }
  const asymmetricKeyProof = Buffer.concat([
    encodeLengthDelimitedField(1, publicKeyDer),
    encodeLengthDelimitedField(2, signature),
  ]);

  // CrxFileHeader {
  //   repeated AsymmetricKeyProof sha256_with_rsa = 2;
  //   optional bytes signed_header_data = 10000;
  // }
  const crxFileHeader = Buffer.concat([
    encodeLengthDelimitedField(2, asymmetricKeyProof),
    encodeLengthDelimitedField(10000, signedHeaderData),
  ]);

  const crxBuffer = Buffer.concat([
    CRX3_MAGIC,
    uint32LE(CRX3_VERSION),
    uint32LE(crxFileHeader.length),
    crxFileHeader,
    zipBuffer,
  ]);

  return {
    crxBuffer,
    extensionId: deriveExtensionId(crxId),
    headerLength: crxFileHeader.length,
  };
}

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--zip' || token === '--out' || token === '--key') {
      args[token.slice(2)] = argv[++i];
    }
  }
  return args;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = parseArgs(process.argv.slice(2));
  if (!args.zip || !args.out) {
    console.error('Usage: node scripts/pack-crx.mjs --zip <in.zip> --out <out.crx> [--key <key.pem>]');
    process.exit(1);
  }
  const zipBuffer = fs.readFileSync(args.zip);
  const pem = args.key ? fs.readFileSync(args.key, 'utf8') : process.env.CRX_PRIVATE_KEY || '';
  const result = packCrx3(zipBuffer, pem);
  fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
  fs.writeFileSync(args.out, result.crxBuffer);
  const sizeMb = (result.crxBuffer.length / (1024 * 1024)).toFixed(2);
  console.log(`Packed signed CRX3 ${args.out} (${sizeMb} MB, id=${result.extensionId})`);
}
