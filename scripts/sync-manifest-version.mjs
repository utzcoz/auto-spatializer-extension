#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const MAX_VERSION_PART = 65535;
const MAX_VERSION_NAME_LENGTH = 64;

/**
 * Validates a Chrome Web Store manifest `version` string:
 * 1 to 4 dot-separated integers in [0, 65535], no leading zeros on non-zero
 * parts, and at least one non-zero component.
 */
export function isValidCwsVersion(version) {
  if (typeof version !== 'string' || !/^\d+(?:\.\d+){0,3}$/.test(version)) {
    return false;
  }
  const parts = version.split('.');
  let hasNonZero = false;
  for (const part of parts) {
    if (part.length > 1 && part.startsWith('0')) {
      return false;
    }
    const num = Number(part);
    if (!Number.isInteger(num) || num < 0 || num > MAX_VERSION_PART) {
      return false;
    }
    if (num > 0) {
      hasNonZero = true;
    }
  }
  return hasNonZero;
}

/**
 * Syncs `manifest.version` (and optional `manifest.version_name`) from a
 * release tag while enforcing Chrome Web Store upload rules.
 */
export function syncManifestVersionObject(manifest, tag) {
  const next = { ...manifest };
  const trimmedTag = typeof tag === 'string' ? tag.trim() : '';

  if (trimmedTag.length > 0) {
    const stripped = trimmedTag.replace(/^v/i, '');
    const numericMatch = stripped.match(/^(\d+(?:\.\d+)*)(.*)$/);
    if (numericMatch) {
      const rawParts = numericMatch[1].split('.');
      const suffix = numericMatch[2];
      if (rawParts.length > 4) {
        throw new Error(
          `Tag "${trimmedTag}" has ${rawParts.length} numeric components (Chrome Web Store max is 4).`,
        );
      }
      const parts = rawParts.map(Number);
      if (parts.some((n) => !Number.isInteger(n) || n < 0 || n > MAX_VERSION_PART)) {
        throw new Error(`Tag "${trimmedTag}" has a version component outside 0..${MAX_VERSION_PART}.`);
      }
      if (!parts.some((n) => n > 0)) {
        throw new Error(
          `Tag "${trimmedTag}" resolves to an all-zero version, which Chrome Web Store rejects.`,
        );
      }
      next.version = parts.join('.');

      // Set version_name only when the tag carries a prerelease/build suffix
      // (avoid redundant "v1.0.0" display when version is already "1.0.0").
      if (suffix.length > 0) {
        if (trimmedTag.length > MAX_VERSION_NAME_LENGTH) {
          throw new Error(
            `Tag "${trimmedTag}" exceeds Chrome Web Store version_name limit (${MAX_VERSION_NAME_LENGTH}).`,
          );
        }
        next.version_name = trimmedTag;
      } else {
        delete next.version_name;
      }
    } else {
      if (trimmedTag.length > MAX_VERSION_NAME_LENGTH) {
        throw new Error(
          `Tag "${trimmedTag}" exceeds Chrome Web Store version_name limit (${MAX_VERSION_NAME_LENGTH}).`,
        );
      }
      next.version_name = trimmedTag;
    }
  }

  if (!isValidCwsVersion(next.version)) {
    throw new Error(`Resulting manifest.version "${next.version}" is invalid for Chrome Web Store.`);
  }
  return next;
}

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--manifest' || token === '--tag') {
      args[token.slice(2)] = argv[++i];
    }
  }
  return args;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = parseArgs(process.argv.slice(2));
  const manifestPath = args.manifest || 'dist/manifest.json';
  const tag = args.tag ?? process.env.TAG ?? '';
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const updated = syncManifestVersionObject(manifest, tag);
  fs.writeFileSync(manifestPath, `${JSON.stringify(updated, null, 2)}\n`);
  const suffix = updated.version_name ? `, version_name=${updated.version_name}` : '';
  console.log(`Manifest version synced: version=${updated.version}${suffix}`);
}
