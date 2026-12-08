#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Extracts the markdown section matching a release tag (e.g. `v1.0.1` or `1.0.1`)
 * from a Keep-a-Changelog style CHANGELOG.md string. Returns null if not found
 * or if the matched section body is empty.
 */
export function extractReleaseNotesFromChangelog(changelogText, tag) {
  if (typeof changelogText !== 'string' || typeof tag !== 'string' || tag.trim().length === 0) {
    return null;
  }
  const trimmedTag = tag.trim();
  const bareTag = trimmedTag.replace(/^v/i, '');
  const candidates = [...new Set([trimmedTag, bareTag, `v${bareTag}`])];
  const candidatePattern = candidates.map(escapeRegExp).join('|');
  const headingRe = new RegExp(`^##\\s+\\[?(?:${candidatePattern})\\]?(?:\\s+-\\s+.*|\\s*)$`, 'i');

  const lines = changelogText.replace(/\r\n/g, '\n').split('\n');
  let startIndex = -1;
  for (let i = 0; i < lines.length; i++) {
    if (headingRe.test(lines[i].trim())) {
      startIndex = i + 1;
      break;
    }
  }
  if (startIndex < 0) {
    return null;
  }

  let endIndex = lines.length;
  for (let i = startIndex; i < lines.length; i++) {
    if (/^##\s+/.test(lines[i])) {
      endIndex = i;
      break;
    }
  }

  const body = lines.slice(startIndex, endIndex).join('\n').trim();
  return body.length > 0 ? body : null;
}

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--changelog' || token === '--tag' || token === '--out') {
      args[token.slice(2)] = argv[++i];
    }
  }
  return args;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = parseArgs(process.argv.slice(2));
  const changelogPath = args.changelog || 'CHANGELOG.md';
  const tag = args.tag ?? process.env.TAG ?? '';
  if (!fs.existsSync(changelogPath)) {
    process.exit(1);
  }
  const notes = extractReleaseNotesFromChangelog(fs.readFileSync(changelogPath, 'utf8'), tag);
  if (!notes) {
    process.exit(1);
  }
  if (args.out) {
    fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
    fs.writeFileSync(args.out, `${notes}\n`);
  } else {
    process.stdout.write(`${notes}\n`);
  }
}
