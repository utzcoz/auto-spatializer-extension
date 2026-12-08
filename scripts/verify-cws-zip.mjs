#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { isValidCwsVersion } from './sync-manifest-version.mjs';

const MAX_CWS_ZIP_BYTES = 2 * 1024 * 1024 * 1024; // 2 GB Chrome Web Store upload limit
const MAX_NAME_LENGTH = 75;
const MAX_DESCRIPTION_LENGTH = 132;
const MAX_VERSION_NAME_LENGTH = 64;
const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const EOCD_SIGNATURE = 0x06054b50;
const CD_SIGNATURE = 0x02014b50;
const LOCAL_SIGNATURE = 0x04034b50;

const FORBIDDEN_CDN_PATTERNS = [
  /https?:\/\/cdn\.jsdelivr\.net\b/i,
  /https?:\/\/unpkg\.com\b/i,
  /https?:\/\/cdnjs\.cloudflare\.com\b/i,
];

/**
 * Parses a PKZIP archive into a Map of entry path -> raw uncompressed Buffer.
 * Supports Store (0) and Deflate (8) compression with zero external dependencies.
 */
export function readZipEntries(zipBuffer) {
  if (!Buffer.isBuffer(zipBuffer) || zipBuffer.length < 22) {
    throw new Error('Archive is not a valid PKZIP file (too small).');
  }
  if (zipBuffer.subarray(0, 2).toString('ascii') !== 'PK') {
    throw new Error('Archive does not start with PKZIP signature.');
  }

  // Locate End of Central Directory (EOCD) record scanning backwards.
  const minEocdOffset = Math.max(0, zipBuffer.length - 65557);
  let eocdOffset = -1;
  for (let i = zipBuffer.length - 22; i >= minEocdOffset; i--) {
    if (zipBuffer.readUInt32LE(i) === EOCD_SIGNATURE) {
      const commentLen = zipBuffer.readUInt16LE(i + 20);
      if (i + 22 + commentLen === zipBuffer.length) {
        eocdOffset = i;
        break;
      }
    }
  }
  if (eocdOffset < 0) {
    throw new Error('Invalid ZIP archive: End of Central Directory record not found.');
  }

  const totalEntries = zipBuffer.readUInt16LE(eocdOffset + 10);
  const cdSize = zipBuffer.readUInt32LE(eocdOffset + 12);
  const cdOffset = zipBuffer.readUInt32LE(eocdOffset + 16);
  if (cdOffset + cdSize > eocdOffset) {
    throw new Error('Invalid ZIP archive: Central Directory extends past EOCD.');
  }

  const entries = new Map();
  let cursor = cdOffset;
  for (let idx = 0; idx < totalEntries; idx++) {
    if (cursor + 46 > zipBuffer.length || zipBuffer.readUInt32LE(cursor) !== CD_SIGNATURE) {
      throw new Error(`Invalid ZIP Central Directory header at entry ${idx}.`);
    }
    const compressionMethod = zipBuffer.readUInt16LE(cursor + 10);
    const compressedSize = zipBuffer.readUInt32LE(cursor + 20);
    const nameLen = zipBuffer.readUInt16LE(cursor + 28);
    const extraLen = zipBuffer.readUInt16LE(cursor + 30);
    const commentLen = zipBuffer.readUInt16LE(cursor + 32);
    const localHeaderOffset = zipBuffer.readUInt32LE(cursor + 42);
    const name = zipBuffer.subarray(cursor + 46, cursor + 46 + nameLen).toString('utf8');
    cursor += 46 + nameLen + extraLen + commentLen;

    if (name.endsWith('/')) {
      entries.set(name, null);
      continue;
    }

    if (
      localHeaderOffset + 30 > zipBuffer.length ||
      zipBuffer.readUInt32LE(localHeaderOffset) !== LOCAL_SIGNATURE
    ) {
      throw new Error(`Invalid ZIP local file header for "${name}".`);
    }
    const localNameLen = zipBuffer.readUInt16LE(localHeaderOffset + 26);
    const localExtraLen = zipBuffer.readUInt16LE(localHeaderOffset + 28);
    const dataStart = localHeaderOffset + 30 + localNameLen + localExtraLen;
    const compressedData = zipBuffer.subarray(dataStart, dataStart + compressedSize);

    let data;
    if (compressionMethod === 0) {
      data = Buffer.from(compressedData);
    } else if (compressionMethod === 8) {
      data = zlib.inflateRawSync(compressedData);
    } else {
      throw new Error(`Unsupported ZIP compression method ${compressionMethod} for "${name}".`);
    }
    entries.set(name, data);
  }
  return entries;
}

function readPngDimensions(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 24) {
    return null;
  }
  if (!buf.subarray(0, 8).equals(PNG_MAGIC)) {
    return null;
  }
  if (buf.subarray(12, 16).toString('ascii') !== 'IHDR') {
    return null;
  }
  return {
    width: buf.readUInt32BE(16),
    height: buf.readUInt32BE(20),
  };
}

function isValidContentMatchPattern(pattern) {
  if (typeof pattern !== 'string') {
    return false;
  }
  if (pattern === '<all_urls>') {
    return true;
  }
  if (pattern.startsWith('file://')) {
    // Chrome requires 3 slashes for file:// match patterns (no host component).
    return pattern.startsWith('file:///') && !pattern.startsWith('file://*');
  }
  return /^(?:https?|ftp|\*):\/\/(?:\*|\*\.[^/*]+|[^/*]+)\/.*$/.test(pattern);
}

function isValidWebAccessibleMatchPattern(pattern) {
  if (typeof pattern !== 'string') {
    return false;
  }
  if (pattern === '<all_urls>') {
    return true;
  }
  // MV3 web_accessible_resources matches must be origin-only web patterns
  // (ending in "/*") and must not use file:// schemes.
  return /^(?:https?|\*):\/\/(?:\*|\*\.[^/*]+|[^/*]+)\/\*$/.test(pattern);
}

function normalizeManifestPath(p) {
  return p.replace(/^\/+/, '');
}

/**
 * Validates that a ZIP buffer satisfies Chrome Web Store upload requirements.
 * Returns `{ ok, errors, warnings, summary }`.
 */
export function validateCwsZipBuffer(zipBuffer) {
  const errors = [];
  const warnings = [];

  if (!Buffer.isBuffer(zipBuffer) || zipBuffer.length === 0) {
    return {
      ok: false,
      errors: ['ZIP archive is empty or unreadable.'],
      warnings,
      summary: null,
    };
  }
  if (zipBuffer.length > MAX_CWS_ZIP_BYTES) {
    errors.push(`ZIP archive exceeds Chrome Web Store 2 GB limit (${zipBuffer.length} bytes).`);
  }

  let entries;
  try {
    entries = readZipEntries(zipBuffer);
  } catch (err) {
    return {
      ok: false,
      errors: [err instanceof Error ? err.message : String(err)],
      warnings,
      summary: null,
    };
  }

  const fileEntries = new Map();
  for (const [entryName, data] of entries.entries()) {
    if (entryName.includes('\\')) {
      errors.push(`ZIP entry uses backslash path separator: "${entryName}".`);
    }
    if (entryName.startsWith('./') || entryName.startsWith('/') || entryName.includes('..')) {
      errors.push(`ZIP entry has non-normalized path: "${entryName}".`);
    }
    const segments = entryName.split('/').filter(Boolean);
    if (
      segments.some(
        (seg) =>
          seg === '__MACOSX' ||
          seg === '.DS_Store' ||
          seg === 'Thumbs.db' ||
          seg.startsWith('.git') ||
          seg.startsWith('.'),
      )
    ) {
      errors.push(`ZIP contains forbidden hidden/OS junk entry: "${entryName}".`);
    }
    if (entryName.endsWith('.map')) {
      errors.push(`ZIP must not contain source map files: "${entryName}".`);
    }
    if (data !== null) {
      fileEntries.set(entryName, data);
    }
  }

  const manifestBuf = fileEntries.get('manifest.json');
  if (!manifestBuf) {
    const nested = [...fileEntries.keys()].find((k) => k.endsWith('/manifest.json'));
    if (nested) {
      errors.push(`manifest.json must be at ZIP root, but was found nested at "${nested}".`);
    } else {
      errors.push('Missing manifest.json at ZIP root.');
    }
    return { ok: false, errors, warnings, summary: null };
  }

  if (
    manifestBuf.length >= 3 &&
    manifestBuf[0] === 0xef &&
    manifestBuf[1] === 0xbb &&
    manifestBuf[2] === 0xbf
  ) {
    errors.push('manifest.json must be UTF-8 without BOM.');
  }

  let manifest;
  try {
    manifest = JSON.parse(manifestBuf.toString('utf8'));
  } catch (err) {
    errors.push(`manifest.json is not valid JSON: ${err instanceof Error ? err.message : String(err)}`);
    return { ok: false, errors, warnings, summary: null };
  }

  // Required MV3 core fields & CWS length limits
  if (manifest.manifest_version !== 3) {
    errors.push(`manifest_version must be 3 (found ${JSON.stringify(manifest.manifest_version)}).`);
  }
  if (typeof manifest.name !== 'string' || manifest.name.trim().length === 0) {
    errors.push('manifest.name must be a non-empty string.');
  } else if (manifest.name.length > MAX_NAME_LENGTH) {
    errors.push(
      `manifest.name exceeds Chrome Web Store ${MAX_NAME_LENGTH}-char limit (${manifest.name.length}).`,
    );
  }
  if (typeof manifest.description !== 'string' || manifest.description.trim().length === 0) {
    errors.push('manifest.description must be a non-empty string.');
  } else if (manifest.description.length > MAX_DESCRIPTION_LENGTH) {
    errors.push(
      `manifest.description exceeds CWS ${MAX_DESCRIPTION_LENGTH}-char limit ` +
        `(${manifest.description.length}).`,
    );
  }
  if (!isValidCwsVersion(manifest.version)) {
    errors.push(
      `manifest.version "${manifest.version}" is invalid ` +
        '(need 1-4 integers 0..65535, no leading zeros, non-zero).',
    );
  }
  if (manifest.version_name !== undefined) {
    if (typeof manifest.version_name !== 'string' || manifest.version_name.trim().length === 0) {
      errors.push('manifest.version_name must be a non-empty string when present.');
    } else if (manifest.version_name.length > MAX_VERSION_NAME_LENGTH) {
      const len = manifest.version_name.length;
      errors.push(`manifest.version_name exceeds ${MAX_VERSION_NAME_LENGTH} chars (${len}).`);
    }
  }

  // CWS-disallowed manifest fields
  if ('key' in manifest) {
    errors.push('manifest.key must be omitted in Chrome Web Store upload packages.');
  }
  if ('update_url' in manifest) {
    errors.push('manifest.update_url must be omitted in Chrome Web Store upload packages.');
  }

  // Icons: 16, 48, 128 must exist and be valid PNGs with matching dimensions
  if (!manifest.icons || typeof manifest.icons !== 'object') {
    errors.push('manifest.icons is required (must include 16, 48, and 128 px PNG icons).');
  } else {
    for (const size of ['16', '48', '128']) {
      const iconPath = manifest.icons[size];
      if (typeof iconPath !== 'string' || iconPath.length === 0) {
        errors.push(`manifest.icons["${size}"] is missing.`);
        continue;
      }
      const norm = normalizeManifestPath(iconPath);
      const iconBuf = fileEntries.get(norm);
      if (!iconBuf) {
        errors.push(`Referenced icon "${norm}" is missing from ZIP.`);
        continue;
      }
      const dims = readPngDimensions(iconBuf);
      const expected = Number(size);
      if (!dims) {
        errors.push(`Icon "${norm}" is not a valid PNG image.`);
      } else if (dims.width !== expected || dims.height !== expected) {
        errors.push(`Icon "${norm}" is ${dims.width}x${dims.height}, expected ${expected}x${expected}.`);
      }
    }
  }

  // Background service worker
  if (manifest.background) {
    const sw = manifest.background.service_worker;
    if (typeof sw !== 'string' || sw.length === 0) {
      errors.push('manifest.background.service_worker must be specified in MV3.');
    } else if (!fileEntries.has(normalizeManifestPath(sw))) {
      errors.push(`Referenced service worker "${sw}" is missing from ZIP.`);
    }
  }

  // Action popup & icons
  if (manifest.action) {
    if (typeof manifest.action.default_popup === 'string') {
      const popupPath = normalizeManifestPath(manifest.action.default_popup);
      if (!fileEntries.has(popupPath)) {
        errors.push(`Referenced action.default_popup "${popupPath}" is missing from ZIP.`);
      }
    }
    if (manifest.action.default_icon && typeof manifest.action.default_icon === 'object') {
      for (const [size, iconPath] of Object.entries(manifest.action.default_icon)) {
        const norm = normalizeManifestPath(String(iconPath));
        if (!fileEntries.has(norm)) {
          errors.push(`Referenced action.default_icon["${size}"] "${norm}" is missing from ZIP.`);
        }
      }
    }
  }

  // Content scripts
  if (Array.isArray(manifest.content_scripts)) {
    for (let i = 0; i < manifest.content_scripts.length; i++) {
      const cs = manifest.content_scripts[i];
      for (const file of [...(cs.js || []), ...(cs.css || [])]) {
        const norm = normalizeManifestPath(file);
        if (!fileEntries.has(norm)) {
          errors.push(`content_scripts[${i}] references missing file "${norm}".`);
        }
      }
      if (!Array.isArray(cs.matches) || cs.matches.length === 0) {
        errors.push(`content_scripts[${i}].matches must be a non-empty array.`);
      } else {
        for (const pattern of cs.matches) {
          if (!isValidContentMatchPattern(pattern)) {
            errors.push(`Invalid content_scripts[${i}] match pattern: "${pattern}".`);
          }
        }
      }
    }
  }

  // Web accessible resources (MV3 object-array syntax + origin-only web matches)
  if (manifest.web_accessible_resources !== undefined) {
    if (!Array.isArray(manifest.web_accessible_resources)) {
      errors.push('manifest.web_accessible_resources must be an array.');
    } else {
      for (let i = 0; i < manifest.web_accessible_resources.length; i++) {
        const entry = manifest.web_accessible_resources[i];
        if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
          errors.push(`web_accessible_resources[${i}] must be an MV3 resource object.`);
          continue;
        }
        for (const res of entry.resources || []) {
          if (!res.includes('*')) {
            const norm = normalizeManifestPath(res);
            if (!fileEntries.has(norm)) {
              errors.push(`web_accessible_resources[${i}] references missing file "${norm}".`);
            }
          }
        }
        for (const pattern of entry.matches || []) {
          if (!isValidWebAccessibleMatchPattern(pattern)) {
            errors.push(`Invalid web_accessible_resources[${i}] match pattern for CWS: "${pattern}".`);
          }
        }
      }
    }
  }

  // Content Security Policy (MV3 object format, no unsafe-eval / unsafe-inline / remote scripts)
  if (manifest.content_security_policy !== undefined) {
    if (
      !manifest.content_security_policy ||
      typeof manifest.content_security_policy !== 'object' ||
      typeof manifest.content_security_policy.extension_pages !== 'string'
    ) {
      errors.push('MV3 content_security_policy must be an object with extension_pages string.');
    } else {
      const csp = manifest.content_security_policy.extension_pages;
      if (/'unsafe-eval'/i.test(csp)) {
        errors.push("content_security_policy.extension_pages cannot include 'unsafe-eval' in MV3.");
      }
      if (/'unsafe-inline'/i.test(csp)) {
        errors.push("content_security_policy.extension_pages cannot include 'unsafe-inline' in MV3.");
      }
      if (/https?:\/\//i.test(csp)) {
        errors.push('content_security_policy.extension_pages cannot allow remote script origins in MV3.');
      }
    }
  }

  // Scan bundled JS/MJS files for dangling sourceMappingURL comments & external JS CDNs
  for (const [entryName, buf] of fileEntries.entries()) {
    if (!entryName.endsWith('.js') && !entryName.endsWith('.mjs')) {
      continue;
    }
    const text = buf.toString('utf8');
    if (/\/\/[#@]\s*sourceMappingURL=/m.test(text)) {
      errors.push(
        `Bundle "${entryName}" contains a dangling sourceMappingURL comment (build with --no-sourcemap).`,
      );
    }
    for (const cdnRe of FORBIDDEN_CDN_PATTERNS) {
      if (cdnRe.test(text)) {
        errors.push(
          `Bundle "${entryName}" references remote CDN "${cdnRe.source}" (MV3 RHC violation risk).`,
        );
      }
    }
  }

  // Validate bundled in-extension release-notes.json when present
  const releaseNotesBuf = fileEntries.get('release-notes.json');
  if (releaseNotesBuf) {
    try {
      const notesJson = JSON.parse(releaseNotesBuf.toString('utf8'));
      if (notesJson.version !== manifest.version) {
        errors.push(
          `release-notes.json version "${notesJson.version}" ` +
            `does not match manifest.version "${manifest.version}".`,
        );
      }
      if (
        !Array.isArray(notesJson.notes) ||
        notesJson.notes.length === 0 ||
        notesJson.notes.some((item) => typeof item !== 'string' || item.trim().length === 0)
      ) {
        errors.push('release-notes.json must contain a non-empty string array in "notes".');
      }
      if (notesJson.releases !== undefined) {
        if (
          !Array.isArray(notesJson.releases) ||
          notesJson.releases.length === 0 ||
          notesJson.releases.length > 5
        ) {
          errors.push('release-notes.json "releases" must contain 1 to 5 recent version entries.');
        } else {
          for (const rel of notesJson.releases) {
            if (
              !rel ||
              typeof rel.tag !== 'string' ||
              rel.tag.trim().length === 0 ||
              !Array.isArray(rel.notes) ||
              rel.notes.length === 0
            ) {
              errors.push('Each entry in release-notes.json "releases" needs non-empty tag & notes.');
              break;
            }
          }
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      errors.push(`release-notes.json is not valid JSON: ${msg}`);
    }
  }

  const totalUncompressedBytes = [...fileEntries.values()].reduce((sum, b) => sum + b.length, 0);
  return {
    ok: errors.length === 0,
    errors,
    warnings,
    summary: {
      name: manifest.name,
      version: manifest.version,
      versionName: manifest.version_name ?? null,
      descriptionLength: manifest.description?.length ?? 0,
      fileCount: fileEntries.size,
      zipBytes: zipBuffer.length,
      uncompressedBytes: totalUncompressedBytes,
    },
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const zipPath = process.argv[2];
  if (!zipPath) {
    console.error('Usage: node scripts/verify-cws-zip.mjs <extension.zip>');
    process.exit(1);
  }
  const zipBuf = fs.readFileSync(zipPath);
  const result = validateCwsZipBuffer(zipBuf);
  if (result.warnings.length > 0) {
    for (const w of result.warnings) {
      console.warn(`WARN: ${w}`);
    }
  }
  if (!result.ok) {
    console.error(`Chrome Web Store ZIP validation FAILED for ${zipPath}:`);
    for (const err of result.errors) {
      console.error(`  - ${err}`);
    }
    process.exit(1);
  }
  const zipMb = (result.summary.zipBytes / (1024 * 1024)).toFixed(2);
  const rawMb = (result.summary.uncompressedBytes / (1024 * 1024)).toFixed(2);
  console.log(
    `Chrome Web Store ZIP validation PASSED: ${zipPath} ` +
      `(v${result.summary.version}, desc=${result.summary.descriptionLength}ch, ` +
      `${result.summary.fileCount} files, ${zipMb} MB zipped / ${rawMb} MB unpacked)`,
  );
}
