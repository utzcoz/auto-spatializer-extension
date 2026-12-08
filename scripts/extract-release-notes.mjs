#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Finds the first versioned heading (or Unreleased fallback) in CHANGELOG.md.
 */
export function findLatestChangelogTag(changelogText) {
  if (typeof changelogText !== 'string') {
    return null;
  }
  const lines = changelogText.replace(/\r\n/g, '\n').split('\n');
  let hasUnreleased = false;
  for (const line of lines) {
    const match = line.trim().match(/^##\s+\[?([^\]\s]+)\]?(?:\s+-\s+.*|\s*)$/);
    if (!match) {
      continue;
    }
    const label = match[1];
    if (/^unreleased$/i.test(label)) {
      hasUnreleased = true;
      continue;
    }
    return label;
  }
  return hasUnreleased ? 'Unreleased' : null;
}

/**
 * Extracts the markdown section matching a release tag (e.g. `v1.0.1`, `1.0.1`,
 * or `Unreleased`) from a Keep-a-Changelog style CHANGELOG.md string.
 * Returns null if not found or if the matched section body is empty.
 */
export function extractReleaseNotesFromChangelog(changelogText, tag) {
  if (typeof changelogText !== 'string' || typeof tag !== 'string' || tag.trim().length === 0) {
    return null;
  }
  const trimmedTag = tag.trim();
  const bareTag = trimmedTag.replace(/^v/i, '');
  const candidates = /^unreleased$/i.test(trimmedTag)
    ? ['Unreleased']
    : [...new Set([trimmedTag, bareTag, `v${bareTag}`])];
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

/**
 * Builds a concise Chrome Web Store & GitHub Actions release summary markdown
 * from CHANGELOG.md and manifest.json.
 */
export function buildReleaseSummaryMarkdown({
  changelogText,
  manifest,
  tag,
  archiveName = null,
  zipBytes = null,
}) {
  const resolvedTag = tag && tag.trim().length > 0 ? tag.trim() : findLatestChangelogTag(changelogText);
  const notes =
    (resolvedTag ? extractReleaseNotesFromChangelog(changelogText, resolvedTag) : null) ||
    extractReleaseNotesFromChangelog(changelogText, 'Unreleased') ||
    '- No matching CHANGELOG.md entry found.';

  const plainBullets = notes
    .split('\n')
    .map((line) => line.replace(/`([^`]+)`/g, '$1').trim())
    .filter(Boolean)
    .join('\n');

  const sizeLabel =
    typeof zipBytes === 'number' && zipBytes > 0 ? `${(zipBytes / (1024 * 1024)).toFixed(2)} MB` : 'n/a';
  const permissions = Array.isArray(manifest?.permissions) ? manifest.permissions.join(', ') : 'none';
  const hostPerms = Array.isArray(manifest?.host_permissions) ? manifest.host_permissions.join(', ') : 'none';
  const desc = typeof manifest?.description === 'string' ? manifest.description : '';

  const lines = [
    `## Release Summary (${resolvedTag ?? manifest?.version ?? 'unknown'})`,
    '',
    '### What’s New (from CHANGELOG.md)',
    '',
    notes,
    '',
    '### Chrome Web Store Upload Info',
    '',
    '| Field | Value |',
    '| --- | --- |',
    `| **Package ZIP** | \`${archiveName ?? 'auto-spatializer-extension-<tag>.zip'}\` (${sizeLabel}) |`,
    `| **Manifest Name** | ${manifest?.name ?? 'n/a'} |`,
    `| **Manifest Version** | \`${manifest?.version ?? 'n/a'}\` |`,
    `| **Store Summary (${desc.length}/132)** | ${desc} |`,
    `| **Permissions** | \`${permissions}\` |`,
    `| **Host Permissions** | \`${hostPerms}\` |`,
    '| **Remote Code** | No (all JS & ORT WASM bundled locally) |',
    '| **Data Collection** | None (100% local on-device inference, zero telemetry) |',
    '',
    '### Plain-Text What’s New (Copy-Paste)',
    '',
    '```text',
    plainBullets,
    '```',
  ];

  return `${lines.join('\n')}\n`;
}

function parseArgs(argv) {
  const args = { summary: false };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--summary') {
      args.summary = true;
    } else if (
      token === '--changelog' ||
      token === '--tag' ||
      token === '--out' ||
      token === '--manifest' ||
      token === '--zip'
    ) {
      args[token.slice(2)] = argv[++i];
    }
  }
  return args;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = parseArgs(process.argv.slice(2));
  const changelogPath = args.changelog || 'CHANGELOG.md';
  const tag = args.tag ?? process.env.TAG ?? '';

  if (args.summary) {
    const changelogText = fs.existsSync(changelogPath) ? fs.readFileSync(changelogPath, 'utf8') : '';
    const manifestPath =
      args.manifest || (fs.existsSync('dist/manifest.json') ? 'dist/manifest.json' : 'public/manifest.json');
    const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, 'utf8')) : {};
    const zipStat = args.zip && fs.existsSync(args.zip) ? fs.statSync(args.zip) : null;
    const summary = buildReleaseSummaryMarkdown({
      changelogText,
      manifest,
      tag,
      archiveName: args.zip ? path.basename(args.zip) : null,
      zipBytes: zipStat ? zipStat.size : null,
    });
    if (args.out) {
      fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
      fs.writeFileSync(args.out, summary);
    } else {
      process.stdout.write(summary);
    }
    process.exit(0);
  }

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
