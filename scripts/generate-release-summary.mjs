#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const MAX_CWS_DETAILED_DESC_CHARS = 16000;
const CWS_BASE_DESCRIPTION = [
  'Turn any 2D web video, image, canvas, SVG, or CSS background into real-time stereoscopic 3D',
  'and 6DoF WebXR — 100% locally on your device without modifying host web pages.',
  '',
  'Key Features:',
  '- Non-breaking detection: Hover any video, image, canvas, SVG, or CSS background and click 3D WebXR.',
  '- Viewing modes: 3D Parallax, Side-by-Side (SBS), Anaglyph, and direct WebXR (VR / AR).',
  '- Local on-device AI depth: Runs Depth Anything V2/V3, MoGe-2, or Distill-Any-Depth locally',
  '  via WebGPU / WebAssembly (model weights download on first use and cache locally).',
  '- Live 1080p GPU upscaling & tear-free stereo: WebGL2 two-layer rendering with <1080p -> 1080p',
  '  upscaling, optional paused/still AI super-resolution, 3 VR environments, and spatial audio.',
  '- Private by design: Zero telemetry, zero cloud frame uploads, split Incognito support.',
].join('\n');

function runGit(args, cwd) {
  try {
    return execFileSync('git', args, {
      cwd,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
  } catch {
    return '';
  }
}

/**
 * Resolves the previous git tag before `targetRef` (e.g. `v0.0.4^` -> `v0.0.3`,
 * or `HEAD` -> latest reachable tag).
 */
export function resolvePreviousTag(targetRef = 'HEAD', cwd = process.cwd()) {
  const refToSearch = targetRef === 'HEAD' ? 'HEAD' : `${targetRef}^`;
  const prev = runGit(['describe', '--tags', '--abbrev=0', refToSearch], cwd);
  return prev.length > 0 ? prev : null;
}

/**
 * Collects commit bullet lines and diff stat between `prevTag` and `targetRef`.
 */
export function collectTagDiff(targetRef = 'HEAD', prevTag = null, cwd = process.cwd()) {
  const resolvedPrev = prevTag ?? resolvePreviousTag(targetRef, cwd);
  const range = resolvedPrev ? `${resolvedPrev}..${targetRef}` : targetRef;
  const baseArgs = resolvedPrev
    ? ['log', range, '--no-merges', '--pretty=format:- %s (%h)']
    : ['log', targetRef, '-n', '50', '--no-merges', '--pretty=format:- %s (%h)'];
  let rawLog = runGit(baseArgs, cwd);
  if (!rawLog && resolvedPrev) {
    rawLog = runGit(['log', range, '--pretty=format:- %s (%h)'], cwd);
  }
  const commits = rawLog
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);
  const diffStat = resolvedPrev ? runGit(['diff', '--shortstat', range], cwd) : '';
  return { prevTag: resolvedPrev, targetRef, range, commits, diffStat };
}

/**
 * Converts git commit bullets into plain-text user-facing Chrome Web Store lines
 * (strips commit hashes, markdown syntax, and release-bump boilerplate).
 */
export function formatCwsPlainBullets(commits = []) {
  const cleaned = [];
  for (const raw of commits) {
    const text = raw
      .replace(/^\s*[-*]\s*/, '')
      .replace(/\s+\([0-9a-f]{7,12}\)$/i, '')
      .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
      .replace(/[`*_]/g, '')
      .trim();
    if (!text || /^chore\(release\):/i.test(text)) {
      continue;
    }
    cleaned.push(`- ${text}`);
  }
  return cleaned.length > 0 ? cleaned : ['- Stability and performance improvements.'];
}

/**
 * Builds plain-text Chrome Web Store listing text (base description + What's New)
 * directly pasteable into Chrome Web Store Detailed Description (no Markdown, <= 16,000 chars).
 */
export function buildCwsPlainTextReleaseNotes({ tag, commits = [] }) {
  const label = tag || 'Latest';
  const bullets = formatCwsPlainBullets(commits);
  const whatsNew = [`What's New in ${label}:`, ...bullets].join('\n');
  const fullListing = `${CWS_BASE_DESCRIPTION}\n\n${whatsNew}`;
  if (fullListing.length <= MAX_CWS_DETAILED_DESC_CHARS) {
    return `${fullListing}\n`;
  }
  return `${fullListing.slice(0, MAX_CWS_DETAILED_DESC_CHARS - 1).trimEnd()}\n`;
}

/**
 * Builds GitHub Release notes markdown from a git version/tag diff.
 */
export function buildTagDiffNotesMarkdown({
  tag,
  prevTag = null,
  commits = [],
  diffStat = '',
  repoSlug = null,
}) {
  const bullets = commits.length > 0 ? commits.join('\n') : '- Maintenance release.';
  const lines = ["## What's Changed", '', bullets];
  if (diffStat) {
    lines.push('', `**Diff Summary:** ${diffStat}`);
  }
  if (prevTag && tag) {
    const compare = repoSlug
      ? `[${prevTag}...${tag}](https://github.com/${repoSlug}/compare/${prevTag}...${tag})`
      : `\`${prevTag}...${tag}\``;
    lines.push('', `**Full Changelog:** ${compare}`);
  }
  return `${lines.join('\n')}\n`;
}

/**
 * Builds a concise Chrome Web Store & GitHub Actions release summary markdown
 * from a git version/tag diff and manifest.json.
 */
export function buildTagDiffSummaryMarkdown({
  tag,
  prevTag = null,
  commits = [],
  diffStat = '',
  manifest = {},
  archiveName = null,
  zipBytes = null,
  repoSlug = null,
}) {
  const label = tag || `v${manifest?.version ?? 'unknown'}`;
  const rangeLabel = prevTag ? `\`${prevTag}..${label}\`` : `\`${label}\``;
  const bullets = commits.length > 0 ? commits : ['- Maintenance release.'];
  const cwsListingText = buildCwsPlainTextReleaseNotes({ tag: label, commits }).trimEnd();

  const sizeLabel =
    typeof zipBytes === 'number' && zipBytes > 0 ? `${(zipBytes / (1024 * 1024)).toFixed(2)} MB` : 'n/a';
  const permissions = Array.isArray(manifest?.permissions) ? manifest.permissions.join(', ') : 'none';
  const hostPerms = Array.isArray(manifest?.host_permissions) ? manifest.host_permissions.join(', ') : 'none';
  const desc = typeof manifest?.description === 'string' ? manifest.description : '';

  const lines = [`## Release Summary (${label})`, '', `### What’s Changed (${rangeLabel})`, '', ...bullets];
  if (diffStat) {
    lines.push('', `**Diff Summary:** ${diffStat}`);
  }
  if (prevTag && tag && repoSlug) {
    lines.push(
      '',
      `**Compare:** [${prevTag}...${tag}](https://github.com/${repoSlug}/compare/${prevTag}...${tag})`,
    );
  }
  lines.push(
    '',
    '### Chrome Web Store Upload Info',
    '',
    '| Field | Value |',
    '| --- | --- |',
    `| **Package ZIP** | \`${archiveName ?? `auto-spatializer-extension-${label}.zip`}\` (${sizeLabel}) |`,
    `| **Manifest Name** | ${manifest?.name ?? 'n/a'} |`,
    `| **Manifest Version** | \`${manifest?.version ?? 'n/a'}\` |`,
    `| **Store Summary (${desc.length}/132)** | ${desc} |`,
    `| **Permissions** | \`${permissions}\` |`,
    `| **Host Permissions** | \`${hostPerms}\` |`,
    '| **Remote Code** | No (all JS & ORT WASM bundled locally) |',
    '| **Data Collection** | None (100% local on-device inference, zero telemetry) |',
    '',
    `### Chrome Web Store Detailed Description (${cwsListingText.length}/${MAX_CWS_DETAILED_DESC_CHARS})`,
    '',
    '```text',
    cwsListingText,
    '```',
  );
  return `${lines.join('\n')}\n`;
}

function parseRepoSlug(cwd) {
  if (process.env.GITHUB_REPOSITORY) {
    return process.env.GITHUB_REPOSITORY;
  }
  const remote = runGit(['remote', 'get-url', 'origin'], cwd);
  const match = remote.match(/github\.com[:/]([^/]+\/[^/.]+?)(?:\.git)?$/i);
  return match ? match[1] : null;
}

function parseArgs(argv) {
  const args = { summary: false, cwsText: false };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--summary') {
      args.summary = true;
    } else if (token === '--cws-text') {
      args.cwsText = true;
    } else if (
      token === '--tag' ||
      token === '--prev-tag' ||
      token === '--ref' ||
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
  const cwd = process.cwd();
  const args = parseArgs(process.argv.slice(2));
  const tag = (args.tag ?? process.env.TAG ?? '').trim();
  const targetRef = args.ref || (tag && runGit(['rev-parse', '-q', '--verify', tag], cwd) ? tag : 'HEAD');
  const diff = collectTagDiff(targetRef, args['prev-tag'] || null, cwd);
  const repoSlug = parseRepoSlug(cwd);

  let output;
  if (args.cwsText) {
    output = buildCwsPlainTextReleaseNotes({
      tag: tag || targetRef,
      commits: diff.commits,
    });
  } else if (args.summary) {
    const manifestPath =
      args.manifest || (fs.existsSync('dist/manifest.json') ? 'dist/manifest.json' : 'public/manifest.json');
    const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, 'utf8')) : {};
    const zipStat = args.zip && fs.existsSync(args.zip) ? fs.statSync(args.zip) : null;
    output = buildTagDiffSummaryMarkdown({
      tag: tag || `v${manifest.version || 'next'}`,
      prevTag: diff.prevTag,
      commits: diff.commits,
      diffStat: diff.diffStat,
      manifest,
      archiveName: args.zip ? path.basename(args.zip) : null,
      zipBytes: zipStat ? zipStat.size : null,
      repoSlug,
    });
  } else {
    output = buildTagDiffNotesMarkdown({
      tag: tag || targetRef,
      prevTag: diff.prevTag,
      commits: diff.commits,
      diffStat: diff.diffStat,
      repoSlug,
    });
  }

  if (args.out) {
    fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
    fs.writeFileSync(args.out, output);
  } else {
    process.stdout.write(output);
  }
}
