#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const MAX_CWS_DETAILED_DESC_CHARS = 16000;
const MAX_POPUP_RELEASE_NOTES = 8;
const MAX_RECENT_RELEASES = 5;
const MAX_PREV_VERSION_NOTES = 5;
const AGENT_TIMEOUT_MS = 90000;
const DEFAULT_RELEASE_NOTES_DIR = 'release-notes';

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

function commandExists(cmd) {
  try {
    execFileSync('which', [cmd], { stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
}

/**
 * Extracts curated `- ...` / `* ...` release note bullets from a git commit
 * body or annotated tag message (ignoring PGP blocks and git trailers).
 */
export function parseCuratedBulletLines(messageText) {
  if (typeof messageText !== 'string' || messageText.trim().length === 0) {
    return [];
  }
  const bullets = [];
  let inSignature = false;
  for (const rawLine of messageText.replace(/\r\n/g, '\n').split('\n')) {
    const line = rawLine.trim();
    if (line.startsWith('-----BEGIN PGP SIGNATURE-----')) {
      inSignature = true;
      continue;
    }
    if (line.startsWith('-----END PGP SIGNATURE-----')) {
      inSignature = false;
      continue;
    }
    if (inSignature || !line) {
      continue;
    }
    if (/^(?:Signed-off-by|Co-authored-by|Reviewed-by|Change-Id):/i.test(line)) {
      continue;
    }
    const match = line.match(/^[-*•]\s+(.+)$/);
    if (match) {
      bullets.push(`- ${match[1].trim()}`);
    }
  }
  return bullets;
}

/**
 * Finds a per-version release note file inside `notesDir` whose filename uses
 * the version/tag as its prefix (e.g. `v0.0.4.md`, `0.0.4.md`, `v0.0.4-notes.md`).
 * Ensures `v0.0.4` does not falsely match `v0.0.40.md`.
 */
export function findVersionReleaseNoteFile({
  tag = '',
  version = '',
  notesDir = DEFAULT_RELEASE_NOTES_DIR,
  cwd = process.cwd(),
} = {}) {
  const absDir = path.isAbsolute(notesDir) ? notesDir : path.join(cwd, notesDir);
  if (!fs.existsSync(absDir)) {
    return null;
  }
  const raw = (tag || version || '').trim();
  if (!raw) {
    return null;
  }
  const bare = raw.replace(/^v/i, '');
  const prefixes = [...new Set([raw, `v${bare}`, bare])].map((p) => p.toLowerCase());
  const entries = fs
    .readdirSync(absDir)
    .filter((name) => /\.(?:md|txt)$/i.test(name))
    .sort();

  let fallbackMatch = null;
  for (const name of entries) {
    const stem = name.replace(/\.(?:md|txt)$/i, '').toLowerCase();
    for (const prefix of prefixes) {
      if (stem === prefix) {
        return path.join(absDir, name);
      }
      if (!fallbackMatch && stem.startsWith(prefix) && /^[-_.]/.test(stem.slice(prefix.length))) {
        fallbackMatch = path.join(absDir, name);
      }
    }
  }
  return fallbackMatch;
}

/**
 * Reads curated bullets from a per-version `release-notes/<version>*.md` file.
 * Returns `{ source: 'file', filePath, bullets }` or `null`.
 */
export function readVersionReleaseNoteFile({
  tag = '',
  version = '',
  notesDir = DEFAULT_RELEASE_NOTES_DIR,
  cwd = process.cwd(),
} = {}) {
  const filePath = findVersionReleaseNoteFile({ tag, version, notesDir, cwd });
  if (!filePath) {
    return null;
  }
  const content = fs.readFileSync(filePath, 'utf8');
  const bullets = parseCuratedBulletLines(content);
  if (bullets.length === 0) {
    return null;
  }
  return { source: 'file', filePath, bullets };
}

/**
 * Formats a standalone per-version release note file (`release-notes/<version>.md`)
 * using ONLY the version prefix heading and clean `- ...` bullets.
 */
export function buildVersionReleaseNoteMarkdown({ tag, bullets = [] }) {
  const label = tag || 'v1.0.0';
  const cleanBullets = formatCwsPlainBullets(bullets);
  return `## ${label}\n\n${cleanBullets.join('\n')}\n`;
}

/**
 * Reads curated release notes for `tag`/`targetRef` with priority:
 *   1) Per-version file in `release-notes/` matching version prefix (e.g. `v0.0.4.md`)
 *   2) Annotated git tag message (`refs/tags/<tag>`)
 *   3) Target commit message body (`git log -1 --format=%b <ref>`)
 * Returns `{ source, bullets, filePath? }` or `null` when none are found.
 */
export function readCuratedNotesFromGit({
  tag = '',
  version = '',
  targetRef = 'HEAD',
  notesDir = DEFAULT_RELEASE_NOTES_DIR,
  cwd = process.cwd(),
} = {}) {
  const fromFile = readVersionReleaseNoteFile({ tag, version, notesDir, cwd });
  if (fromFile) {
    return fromFile;
  }

  const trimmedTag = typeof tag === 'string' ? tag.trim() : '';
  if (trimmedTag) {
    const objType = runGit(['for-each-ref', '--format=%(objecttype)', `refs/tags/${trimmedTag}`], cwd);
    if (objType === 'tag') {
      const tagContents = runGit(['for-each-ref', '--format=%(contents)', `refs/tags/${trimmedTag}`], cwd);
      const tagBullets = parseCuratedBulletLines(tagContents);
      if (tagBullets.length > 0) {
        return { source: 'tag', bullets: tagBullets };
      }
    }
  }

  const commitBody = runGit(['log', '-1', '--format=%b', targetRef], cwd);
  const bodyBullets = parseCuratedBulletLines(commitBody);
  if (bodyBullets.length > 0) {
    return { source: 'commit', bullets: bodyBullets };
  }
  return null;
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
 * Collects commit bullet lines, changed files, and diff stat between `prevTag` and `targetRef`.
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
  const rawFiles = resolvedPrev ? runGit(['diff', '--name-only', range], cwd) : '';
  const changedFiles = rawFiles
    .split('\n')
    .map((f) => f.trim())
    .filter(Boolean);
  return { prevTag: resolvedPrev, targetRef, range, commits, diffStat, changedFiles };
}

/**
 * Converts git commit or curated bullets into plain-text user-facing lines
 * (strips commit hashes, markdown syntax, and release-bump boilerplate).
 */
export function formatCwsPlainBullets(commits = []) {
  const cleaned = [];
  for (const raw of commits) {
    const text = raw
      .replace(/^\s*[-*•]\s*/, '')
      .replace(/\s+\([0-9a-f]{7,12}\)$/i, '')
      .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
      .replace(/[`*]/g, '')
      .replace(/(^|\s)_([^_\n]+)_(?=\s|[.,!?;:]|$)/g, '$1$2')
      .trim();
    if (!text || /^(?:chore|ci|docs|style|test|build)(?:\([^)]*\))?:\s*/i.test(text)) {
      continue;
    }
    cleaned.push(`- ${text}`);
  }
  return cleaned.length > 0 ? cleaned : ['- Stability and performance improvements.'];
}

function normalizeReleaseNotesList(commits, maxItems) {
  const bullets = formatCwsPlainBullets(commits)
    .map((line) => line.replace(/^\s*-\s*/, '').trim())
    .filter(Boolean);
  const deduped = [...new Set(bullets)].slice(0, maxItems);
  return deduped.length > 0 ? deduped : ['Stability and performance improvements.'];
}

/**
 * Builds a concise prompt for an AI coding agent to synthesize clean, accurate
 * user-facing release notes from a git tag diff.
 */
export function buildAgentReleasePrompt({
  tag,
  prevTag = null,
  commits = [],
  diffStat = '',
  changedFiles = [],
}) {
  const label = tag || 'next release';
  const rangeLabel = prevTag ? `${prevTag}..${label}` : label;
  const commitLines = commits.length > 0 ? commits.join('\n') : '- (no commits found)';
  const userFacingFiles = changedFiles.filter(
    (f) =>
      !f.startsWith('.github/') &&
      !f.startsWith('tests/') &&
      !f.startsWith('scripts/') &&
      !/^(?:README|ARCHITECTURE|CHANGELOG|LICENSE)\b/i.test(f),
  );
  const filesPreview = userFacingFiles.slice(0, 25).join(', ');
  return [
    `Write concise, user-facing release notes for Chrome extension release ${label} (${rangeLabel}).`,
    'Use ONLY the commit list and summary below; do NOT run any tools, shell commands, or file reads.',
    'Include ONLY:',
    '- Important or critical new features users will notice.',
    '- Important or critical bug fixes and visual/performance improvements.',
    '- Breaking changes (prefix with "Breaking: " if any).',
    'Strictly EXCLUDE:',
    '- CI/CD, GitHub Actions, release scripts, packaging/CWS tooling, and agent helpers.',
    '- Documentation, README, CHANGELOG, comments, linting, formatting, tests, and benchmarks.',
    '- Trivial tweaks, internal refactors, and reverted or back-and-forth experiments.',
    'Format rules:',
    '- Output ONLY 1 to 5 bullet lines, each starting with "- ".',
    '- Plain text only: no Markdown bold/backticks/links, no headings, no intro/outro, no commit hashes.',
    '- Merge related commits into single clear user-impact bullets.',
    '- If there are no notable user-facing changes, output only: - Stability and performance improvements.',
    '',
    diffStat ? `Diff stat: ${diffStat}` : '',
    filesPreview ? `User-facing changed files: ${filesPreview}` : '',
    'Commits:',
    commitLines,
  ]
    .filter((line, idx, arr) => line !== '' || (idx > 0 && arr[idx - 1] !== ''))
    .join('\n');
}

/**
 * Extracts sanitized `- ...` bullet lines from agent stdout.
 */
export function parseAgentBulletOutput(rawOutput) {
  if (typeof rawOutput !== 'string' || rawOutput.trim().length === 0) {
    return [];
  }
  const stripped = rawOutput.replace(/```[\s\S]*?```/g, (block) =>
    block.replace(/^```[^\n]*\n?/, '').replace(/\n?```$/, ''),
  );
  const candidates = [];
  for (const rawLine of stripped.replace(/\r\n/g, '\n').split('\n')) {
    const trimmed = rawLine.trim();
    if (/^[-*•]\s+/.test(trimmed)) {
      candidates.push(trimmed);
    }
  }
  if (candidates.length === 0) {
    return [];
  }
  const formatted = formatCwsPlainBullets(candidates);
  return [...new Set(formatted)].slice(0, MAX_POPUP_RELEASE_NOTES);
}

/**
 * Resolves the agent CLI invocation for `--agent [spec]`.
 * Built-in preset supports `agy` (`--agent` / `--agent agy`), and also allows
 * selecting a custom agent CLI via `--agent "<command>"` or `RELEASE_NOTES_AGENT_CMD`.
 */
export function resolveAgentInvocation(agentSpec = 'agy', existsFn = commandExists) {
  const spec = typeof agentSpec === 'string' && agentSpec.trim().length > 0 ? agentSpec.trim() : 'agy';
  const envCmd = process.env.RELEASE_NOTES_AGENT_CMD?.trim();

  if (spec === 'auto' || spec === 'agy') {
    if (spec === 'auto' && envCmd) {
      const parts = envCmd.split(/\s+/).filter(Boolean);
      return { cmd: parts[0], args: parts.slice(1) };
    }
    if (existsFn('agy')) {
      return { cmd: 'agy', args: ['--disable-slash-commands', '--output-format', 'text', '-p'] };
    }
    return null;
  }

  const parts = spec.split(/\s+/).filter(Boolean);
  if (parts.length === 0) {
    return null;
  }
  return existsFn(parts[0]) ? { cmd: parts[0], args: parts.slice(1) } : null;
}

/**
 * Invokes the resolved agent CLI with the release prompt and returns sanitized bullets.
 */
export function generateNotesWithAgent(prompt, agentSpec = 'agy', cwd = process.cwd()) {
  const invocation = resolveAgentInvocation(agentSpec);
  if (!invocation) {
    throw new Error(
      `Agent CLI "${agentSpec}" not found (built-in preset: agy). ` +
        'Install agy, pass --agent "<command>", set RELEASE_NOTES_AGENT_CMD, or use --agent-prompt.',
    );
  }
  const stdout = execFileSync(invocation.cmd, [...invocation.args, prompt], {
    cwd,
    encoding: 'utf8',
    timeout: AGENT_TIMEOUT_MS,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const bullets = parseAgentBulletOutput(stdout);
  if (bullets.length === 0) {
    const preview = stdout.trim().slice(0, 240);
    throw new Error(
      `Agent "${invocation.cmd}" returned no valid "- ..." release note bullets.` +
        (preview ? ` Output: ${preview}` : ''),
    );
  }
  return bullets;
}

/**
 * Collects up to `maxVersions` (default 5) recent version changelogs from git
 * tag history, preferring curated annotated-tag or release-commit bullets over
 * raw commit subjects for every version.
 */
export function collectRecentVersionReleases({
  targetRef = 'HEAD',
  tag = '',
  version = '',
  maxVersions = MAX_RECENT_RELEASES,
  curatedCurrentBullets = null,
  notesDir = DEFAULT_RELEASE_NOTES_DIR,
  cwd = process.cwd(),
} = {}) {
  const limit = Math.max(1, Math.min(MAX_RECENT_RELEASES, maxVersions));
  const rawTags = runGit(
    ['tag', '--merged', targetRef, '--sort=-version:refname', '--sort=-creatordate'],
    cwd,
  );
  const reachableTags = rawTags
    .split('\n')
    .map((t) => t.trim())
    .filter(Boolean);

  const currentTag = tag.trim() || (version ? `v${version}` : reachableTags[0] || 'v1.0.0');
  const currentVersion = version || currentTag.replace(/^v/i, '');
  const olderTags = reachableTags.filter((t) => t !== currentTag);

  const releases = [];
  const currentPrev = olderTags[0] ?? null;
  const currentDiff = collectTagDiff(targetRef, currentPrev, cwd);
  const currentCurated =
    Array.isArray(curatedCurrentBullets) && curatedCurrentBullets.length > 0
      ? { source: 'agent', bullets: curatedCurrentBullets }
      : readCuratedNotesFromGit({
          tag: currentTag,
          version: currentVersion,
          targetRef,
          notesDir,
          cwd,
        });
  const currentDate = runGit(['log', '-1', '--format=%cs', targetRef], cwd) || null;
  releases.push({
    version: currentVersion,
    tag: currentTag,
    date: currentDate,
    prevTag: currentPrev,
    notes: normalizeReleaseNotesList(
      currentCurated ? currentCurated.bullets : currentDiff.commits,
      MAX_POPUP_RELEASE_NOTES,
    ),
  });

  for (let i = 0; i < olderTags.length && releases.length < limit; i++) {
    const verTag = olderTags[i];
    const prevTag = olderTags[i + 1] ?? null;
    const diff = collectTagDiff(verTag, prevTag, cwd);
    const curated = readCuratedNotesFromGit({
      tag: verTag,
      version: verTag.replace(/^v/i, ''),
      targetRef: verTag,
      notesDir,
      cwd,
    });
    const date = runGit(['log', '-1', '--format=%cs', verTag], cwd) || null;
    releases.push({
      version: verTag.replace(/^v/i, ''),
      tag: verTag,
      date,
      prevTag,
      notes: normalizeReleaseNotesList(curated ? curated.bullets : diff.commits, MAX_PREV_VERSION_NOTES),
    });
  }

  return releases;
}

/**
 * Builds the compact JSON payload bundled into `dist/release-notes.json` so
 * the extension popup can display the recent 5 versions' "What's New" history.
 */
export function buildReleaseNotesPayload({ version, tag, prevTag = null, commits = [], releases = null }) {
  const normalizedVersion = String(version || '0.0.0');
  const normalizedTag = tag || `v${normalizedVersion}`;
  const currentNotes = normalizeReleaseNotesList(commits, MAX_POPUP_RELEASE_NOTES);
  const recentReleases =
    Array.isArray(releases) && releases.length > 0
      ? releases.slice(0, MAX_RECENT_RELEASES).map((rel, idx) => ({
          version: String(rel.version || rel.tag?.replace(/^v/i, '') || normalizedVersion),
          tag: String(rel.tag || `v${rel.version || normalizedVersion}`),
          date: typeof rel.date === 'string' && rel.date ? rel.date : null,
          notes: normalizeReleaseNotesList(
            Array.isArray(rel.notes) ? rel.notes : [],
            idx === 0 ? MAX_POPUP_RELEASE_NOTES : MAX_PREV_VERSION_NOTES,
          ),
        }))
      : [
          {
            version: normalizedVersion,
            tag: normalizedTag,
            date: null,
            notes: currentNotes,
          },
        ];

  return {
    version: normalizedVersion,
    tag: normalizedTag,
    prevTag: prevTag || null,
    notes: recentReleases[0].notes,
    releases: recentReleases,
  };
}

/**
 * Builds plain-text Chrome Web Store listing text (base description + recent
 * up to 5 versions' What's New) directly pasteable into Detailed Description
 * (no Markdown, <= 16,000 chars).
 */
export function buildCwsPlainTextReleaseNotes({ tag, commits = [], releases = null }) {
  const label = tag || 'Latest';
  let whatsNew;
  if (Array.isArray(releases) && releases.length > 0) {
    const sections = releases.slice(0, MAX_RECENT_RELEASES).map((rel) => {
      const header = rel.date ? `What's New in ${rel.tag} (${rel.date}):` : `What's New in ${rel.tag}:`;
      const items = formatCwsPlainBullets(rel.notes || []);
      return [header, ...items].join('\n');
    });
    whatsNew = sections.join('\n\n');
  } else {
    const bullets = formatCwsPlainBullets(commits);
    whatsNew = [`What's New in ${label}:`, ...bullets].join('\n');
  }
  const fullListing = `${CWS_BASE_DESCRIPTION}\n\n${whatsNew}`;
  if (fullListing.length <= MAX_CWS_DETAILED_DESC_CHARS) {
    return `${fullListing}\n`;
  }
  return `${fullListing.slice(0, MAX_CWS_DETAILED_DESC_CHARS - 1).trimEnd()}\n`;
}

/**
 * Builds GitHub Release notes markdown from curated bullets or a git tag diff.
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
 * Builds a ready-to-use `git commit -F` / `git tag -a -F` release message.
 */
export function buildReleaseCommitMessage({ tag, bullets = [] }) {
  const label = tag || 'v1.0.0';
  const cleanBullets = formatCwsPlainBullets(bullets);
  return `chore(release): ${label}\n\n${cleanBullets.join('\n')}\n`;
}

/**
 * Builds a concise Chrome Web Store & GitHub Actions release summary markdown
 * from curated bullets or a git version/tag diff and manifest.json.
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
  releases = null,
}) {
  const label = tag || `v${manifest?.version ?? 'unknown'}`;
  const rangeLabel = prevTag ? `\`${prevTag}..${label}\`` : `\`${label}\``;
  const bullets = commits.length > 0 ? commits : ['- Maintenance release.'];
  const cwsListingText = buildCwsPlainTextReleaseNotes({
    tag: label,
    commits,
    releases,
  }).trimEnd();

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
  const args = {
    summary: false,
    cwsText: false,
    json: false,
    agent: null,
    agentPrompt: false,
    commitMsg: false,
    writeVersionNote: false,
    requireVersionFile: false,
    notesDir: DEFAULT_RELEASE_NOTES_DIR,
  };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--summary') {
      args.summary = true;
    } else if (token === '--cws-text') {
      args.cwsText = true;
    } else if (token === '--json') {
      args.json = true;
    } else if (token === '--agent-prompt') {
      args.agentPrompt = true;
    } else if (token === '--commit-msg') {
      args.commitMsg = true;
    } else if (token === '--write-version-note') {
      args.writeVersionNote = true;
    } else if (token === '--require-version-file') {
      args.requireVersionFile = true;
    } else if (token === '--agent') {
      const next = argv[i + 1];
      if (next && !next.startsWith('-')) {
        args.agent = next;
        i++;
      } else {
        args.agent = 'auto';
      }
    } else if (token === '--notes-dir') {
      args.notesDir = argv[++i];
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
  const notesDir = args.notesDir || DEFAULT_RELEASE_NOTES_DIR;

  if (args.agentPrompt) {
    const prompt = buildAgentReleasePrompt({
      tag: tag || targetRef,
      prevTag: diff.prevTag,
      commits: diff.commits,
      diffStat: diff.diffStat,
      changedFiles: diff.changedFiles,
    });
    if (args.out) {
      fs.mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
      fs.writeFileSync(args.out, `${prompt}\n`);
    } else {
      process.stdout.write(`${prompt}\n`);
    }
    process.exit(0);
  }

  let agentBullets = null;
  if (args.agent) {
    const prompt = buildAgentReleasePrompt({
      tag: tag || targetRef,
      prevTag: diff.prevTag,
      commits: diff.commits,
      diffStat: diff.diffStat,
      changedFiles: diff.changedFiles,
    });
    agentBullets = generateNotesWithAgent(prompt, args.agent, cwd);
  }

  const gitCurated = agentBullets
    ? { source: 'agent', bullets: agentBullets }
    : readCuratedNotesFromGit({ tag, targetRef, notesDir, cwd });
  if (args.requireVersionFile && gitCurated?.source !== 'file') {
    const label = tag || targetRef;
    throw new Error(
      `Missing generated release note file for "${label}" in ${notesDir}/ ` +
        `(expected filename prefixed with "${label}" or "${label.replace(/^v/i, '')}"). ` +
        `Generate it before tagging: npm run release:notes:agent -- --tag ${label}`,
    );
  }
  const activeBullets = gitCurated ? gitCurated.bullets : diff.commits;

  let output;
  let outPath = args.out || null;
  if (args.writeVersionNote) {
    if (!tag) {
      throw new Error('Missing --tag <vX.Y.Z> for --write-version-note.');
    }
    output = buildVersionReleaseNoteMarkdown({
      tag,
      bullets: activeBullets,
    });
    if (!outPath) {
      outPath = path.join(notesDir, `${tag}.md`);
    }
  } else if (args.commitMsg) {
    output = buildReleaseCommitMessage({
      tag: tag || 'v1.0.0',
      bullets: activeBullets,
    });
  } else if (args.json) {
    const manifestPath =
      args.manifest || (fs.existsSync('dist/manifest.json') ? 'dist/manifest.json' : 'public/manifest.json');
    const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, 'utf8')) : {};
    const recentReleases = collectRecentVersionReleases({
      targetRef,
      tag: tag || `v${manifest.version || '1.0.0'}`,
      version: manifest.version || '1.0.0',
      curatedCurrentBullets: agentBullets,
      notesDir,
      cwd,
    });
    const payload = buildReleaseNotesPayload({
      version: manifest.version || '1.0.0',
      tag: tag || `v${manifest.version || '1.0.0'}`,
      prevTag: diff.prevTag,
      commits: activeBullets,
      releases: recentReleases,
    });
    output = `${JSON.stringify(payload, null, 2)}\n`;
  } else if (args.cwsText) {
    const recentReleases = collectRecentVersionReleases({
      targetRef,
      tag: tag || targetRef,
      curatedCurrentBullets: agentBullets,
      notesDir,
      cwd,
    });
    output = buildCwsPlainTextReleaseNotes({
      tag: tag || targetRef,
      commits: activeBullets,
      releases: recentReleases,
    });
  } else if (args.summary) {
    const manifestPath =
      args.manifest || (fs.existsSync('dist/manifest.json') ? 'dist/manifest.json' : 'public/manifest.json');
    const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, 'utf8')) : {};
    const recentReleases = collectRecentVersionReleases({
      targetRef,
      tag: tag || `v${manifest.version || 'next'}`,
      version: manifest.version || '',
      curatedCurrentBullets: agentBullets,
      notesDir,
      cwd,
    });
    const zipStat = args.zip && fs.existsSync(args.zip) ? fs.statSync(args.zip) : null;
    output = buildTagDiffSummaryMarkdown({
      tag: tag || `v${manifest.version || 'next'}`,
      prevTag: diff.prevTag,
      commits: activeBullets,
      diffStat: diff.diffStat,
      manifest,
      archiveName: args.zip ? path.basename(args.zip) : null,
      zipBytes: zipStat ? zipStat.size : null,
      repoSlug,
      releases: recentReleases,
    });
  } else if (gitCurated?.source === 'file') {
    // Release job uses the generated per-version file with version as prefix only.
    output = buildVersionReleaseNoteMarkdown({
      tag: tag || targetRef,
      bullets: gitCurated.bullets,
    });
  } else {
    output = buildTagDiffNotesMarkdown({
      tag: tag || targetRef,
      prevTag: diff.prevTag,
      commits: activeBullets,
      diffStat: diff.diffStat,
      repoSlug,
    });
  }

  if (outPath) {
    fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
    fs.writeFileSync(outPath, output);
    if (args.writeVersionNote) {
      console.log(`Generated version release note: ${outPath}`);
    }
  } else {
    process.stdout.write(output);
  }
}
