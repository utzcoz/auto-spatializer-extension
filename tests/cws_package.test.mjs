import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  buildAgentReleasePrompt,
  buildCwsPlainTextReleaseNotes,
  buildReleaseCommitMessage,
  buildReleaseNotesPayload,
  buildTagDiffNotesMarkdown,
  buildTagDiffSummaryMarkdown,
  buildVersionReleaseNoteMarkdown,
  collectRecentVersionReleases,
  findVersionReleaseNoteFile,
  formatCwsPlainBullets,
  parseAgentBulletOutput,
  parseCuratedBulletLines,
  readVersionReleaseNoteFile,
  resolveAgentInvocation,
} from '../scripts/generate-release-summary.mjs';
import { normalizeReleaseVersionInput, parseReleaseArgs } from '../scripts/release.mjs';
import { isValidCwsVersion, syncManifestVersionObject } from '../scripts/sync-manifest-version.mjs';
import { validateCwsZipBuffer } from '../scripts/verify-cws-zip.mjs';

const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function makeMinimalPng(width, height) {
  const ihdr = Buffer.alloc(17);
  ihdr.write('IHDR', 0, 'ascii');
  ihdr.writeUInt32BE(width, 4);
  ihdr.writeUInt32BE(height, 8);
  const len = Buffer.alloc(4);
  len.writeUInt32BE(13, 0);
  return Buffer.concat([PNG_SIG, len, ihdr, Buffer.alloc(4)]);
}

/**
 * Builds an uncompressed (Store, method 0) PKZIP buffer in memory for testing.
 */
function buildTestZip(files) {
  const localParts = [];
  const cdParts = [];
  let offset = 0;

  for (const [name, content] of Object.entries(files)) {
    const nameBuf = Buffer.from(name, 'utf8');
    const dataBuf = Buffer.isBuffer(content) ? content : Buffer.from(content, 'utf8');

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(0, 8); // Store
    local.writeUInt32LE(dataBuf.length, 18);
    local.writeUInt32LE(dataBuf.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    localParts.push(local, nameBuf, dataBuf);

    const cd = Buffer.alloc(46);
    cd.writeUInt32LE(0x02014b50, 0);
    cd.writeUInt16LE(20, 4);
    cd.writeUInt16LE(20, 6);
    cd.writeUInt16LE(0, 10);
    cd.writeUInt32LE(dataBuf.length, 20);
    cd.writeUInt32LE(dataBuf.length, 24);
    cd.writeUInt16LE(nameBuf.length, 28);
    cd.writeUInt32LE(offset, 42);
    cdParts.push(cd, nameBuf);

    offset += local.length + nameBuf.length + dataBuf.length;
  }

  const cdBuf = Buffer.concat(cdParts);
  const eocd = Buffer.alloc(22);
  const entryCount = Object.keys(files).length;
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(entryCount, 8);
  eocd.writeUInt16LE(entryCount, 10);
  eocd.writeUInt32LE(cdBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);

  return Buffer.concat([...localParts, cdBuf, eocd]);
}

function makeValidManifest(overrides = {}) {
  return {
    manifest_version: 3,
    name: 'Auto Spatializer — Local 2D to 3D WebXR',
    version: '1.0.0',
    description: 'Convert 2D web videos and images into 3D WebXR views locally.',
    icons: {
      16: 'icons/icon16.png',
      48: 'icons/icon48.png',
      128: 'icons/icon128.png',
    },
    background: { service_worker: 'background.js', type: 'module' },
    action: {
      default_popup: 'popup.html',
      default_icon: {
        16: 'icons/icon16.png',
        48: 'icons/icon48.png',
        128: 'icons/icon128.png',
      },
    },
    content_scripts: [
      {
        matches: ['http://*/*', 'https://*/*', 'file:///*'],
        js: ['content.js'],
      },
    ],
    web_accessible_resources: [
      {
        resources: ['assets/venice_sunrise_ibl.jpg'],
        matches: ['http://*/*', 'https://*/*'],
      },
    ],
    content_security_policy: {
      extension_pages: "script-src 'self' 'wasm-unsafe-eval'; object-src 'self'",
    },
    ...overrides,
  };
}

function makeValidZipFiles(manifestOverrides = {}, extraFiles = {}) {
  return {
    'manifest.json': JSON.stringify(makeValidManifest(manifestOverrides), null, 2),
    'background.js': 'console.log("ok");\n',
    'content.js': 'console.log("ok");\n',
    'popup.html': '<!doctype html><html></html>',
    'assets/venice_sunrise_ibl.jpg': Buffer.from([0xff, 0xd8, 0xff, 0xd9]),
    'icons/icon16.png': makeMinimalPng(16, 16),
    'icons/icon48.png': makeMinimalPng(48, 48),
    'icons/icon128.png': makeMinimalPng(128, 128),
    ...extraFiles,
  };
}

describe('Chrome Web Store version syncing', () => {
  it('accepts valid CWS version strings and rejects leading zeros or all-zeros', () => {
    expect(isValidCwsVersion('1.0.0')).toBe(true);
    expect(isValidCwsVersion('0.0.1')).toBe(true);
    expect(isValidCwsVersion('1.2.3.65535')).toBe(true);
    expect(isValidCwsVersion('0.0.0')).toBe(false);
    expect(isValidCwsVersion('01.0.0')).toBe(false);
    expect(isValidCwsVersion('1.0.65536')).toBe(false);
    expect(isValidCwsVersion('1.2.3.4.5')).toBe(false);
  });

  it('syncs clean semver tags without redundant version_name and preserves prerelease suffix', () => {
    const clean = syncManifestVersionObject({ version: '1.0.0', version_name: 'old' }, 'v0.0.3');
    expect(clean.version).toBe('0.0.3');
    expect(clean.version_name).toBeUndefined();

    const beta = syncManifestVersionObject({ version: '1.0.0' }, 'v1.2.0-beta.1');
    expect(beta.version).toBe('1.2.0');
    expect(beta.version_name).toBe('v1.2.0-beta.1');

    const normalized = syncManifestVersionObject({ version: '1.0.0' }, 'v01.02.03');
    expect(normalized.version).toBe('1.2.3');
  });

  it('rejects all-zero or out-of-range release tags', () => {
    expect(() => syncManifestVersionObject({ version: '1.0.0' }, 'v0.0.0')).toThrow(/all-zero/i);
    expect(() => syncManifestVersionObject({ version: '1.0.0' }, 'v1.70000.0')).toThrow(/outside 0..65535/);
  });
});

describe('Chrome Web Store ZIP validator', () => {
  it('passes a clean MV3 extension ZIP', () => {
    const zip = buildTestZip(makeValidZipFiles());
    const result = validateCwsZipBuffer(zip);
    expect(result.ok).toBe(true);
    expect(result.errors).toEqual([]);
  });

  it('rejects descriptions longer than 132 characters', () => {
    const zip = buildTestZip(makeValidZipFiles({ description: 'A'.repeat(133) }));
    const result = validateCwsZipBuffer(zip);
    expect(result.ok).toBe(false);
    expect(result.errors.some((e) => e.includes('132-char'))).toBe(true);
  });

  it('rejects invalid file://*/* match patterns in content_scripts and web_accessible_resources', () => {
    const zip = buildTestZip(
      makeValidZipFiles({
        content_scripts: [{ matches: ['http://*/*', 'file://*/*'], js: ['content.js'] }],
        web_accessible_resources: [{ resources: ['assets/venice_sunrise_ibl.jpg'], matches: ['file://*/*'] }],
      }),
    );
    const result = validateCwsZipBuffer(zip);
    expect(result.ok).toBe(false);
    expect(result.errors.some((e) => e.includes('content_scripts[0]'))).toBe(true);
    expect(result.errors.some((e) => e.includes('web_accessible_resources[0]'))).toBe(true);
  });

  it('rejects nested manifest.json, source maps, dangling sourceMappingURL, and key/update_url', () => {
    const nestedZip = buildTestZip({ 'dist/manifest.json': JSON.stringify(makeValidManifest()) });
    expect(validateCwsZipBuffer(nestedZip).ok).toBe(false);

    const mapZip = buildTestZip(
      makeValidZipFiles(
        { key: 'MIIBIjAN...', update_url: 'https://example.com/updates.xml' },
        {
          'content.js': 'console.log(1);\n//# sourceMappingURL=content.js.map\n',
          'content.js.map': '{}',
        },
      ),
    );
    const result = validateCwsZipBuffer(mapZip);
    expect(result.ok).toBe(false);
    expect(result.errors.some((e) => e.includes('source map'))).toBe(true);
    expect(result.errors.some((e) => e.includes('sourceMappingURL'))).toBe(true);
    expect(result.errors.some((e) => e.includes('manifest.key'))).toBe(true);
    expect(result.errors.some((e) => e.includes('manifest.update_url'))).toBe(true);
  });

  it('rejects wrong icon dimensions and external CDN references', () => {
    const zip = buildTestZip(
      makeValidZipFiles(
        {},
        {
          'icons/icon128.png': makeMinimalPng(64, 64),
          'background.js': 'const url = "https://cdn.jsdelivr.net/npm/foo";\n',
        },
      ),
    );
    const result = validateCwsZipBuffer(zip);
    expect(result.ok).toBe(false);
    expect(result.errors.some((e) => e.includes('64x64, expected 128x128'))).toBe(true);
    expect(result.errors.some((e) => e.includes('remote CDN'))).toBe(true);
  });

  it('validates bundled release-notes.json version match and notes array', () => {
    const goodPayload = buildReleaseNotesPayload({
      version: '1.0.0',
      tag: 'v1.0.0',
      prevTag: 'v0.0.3',
      commits: ['- chore(release): v1.0.0 (1111111)', '- Add Material 3 What’s New card (2222222)'],
    });
    expect(goodPayload.notes).toEqual(['Add Material 3 What’s New card']);

    const validZip = buildTestZip(
      makeValidZipFiles({}, { 'release-notes.json': JSON.stringify(goodPayload) }),
    );
    expect(validateCwsZipBuffer(validZip).ok).toBe(true);

    const mismatchZip = buildTestZip(
      makeValidZipFiles(
        { version: '1.0.1' },
        { 'release-notes.json': JSON.stringify({ version: '1.0.0', notes: ['Old'] }) },
      ),
    );
    const mismatchResult = validateCwsZipBuffer(mismatchZip);
    expect(mismatchResult.ok).toBe(false);
    expect(mismatchResult.errors.some((e) => e.includes('does not match manifest.version'))).toBe(true);
  });
});

describe('Tag-diff release notes & CWS summary generation', () => {
  const sampleCommits = [
    '- Apply Material 3 Expressive UI across all extension surfaces (459fa12)',
    '- Boost WebXR GPU/CPU performance and silhouette/ghost eval quality (2866d84)',
  ];

  it('builds GitHub Release notes with compare link and diff stat', () => {
    const notes = buildTagDiffNotesMarkdown({
      tag: 'v0.0.4',
      prevTag: 'v0.0.3',
      commits: sampleCommits,
      diffStat: '12 files changed, 420 insertions(+), 85 deletions(-)',
      repoSlug: 'utzcoz/auto-spatializer-extension',
    });
    expect(notes).toContain("## What's Changed");
    expect(notes).toContain('Material 3 Expressive UI');
    expect(notes).toContain('12 files changed');
    expect(notes).toContain('https://github.com/utzcoz/auto-spatializer-extension/compare/v0.0.3...v0.0.4');
  });

  it('builds a formatted tag-diff & Chrome Web Store release summary', () => {
    const md = buildTagDiffSummaryMarkdown({
      tag: 'v0.0.4',
      prevTag: 'v0.0.3',
      commits: sampleCommits,
      diffStat: '12 files changed, 420 insertions(+), 85 deletions(-)',
      manifest: makeValidManifest({ version: '0.0.4' }),
      archiveName: 'auto-spatializer-extension-v0.0.4.zip',
      zipBytes: 8_980_000,
      repoSlug: 'utzcoz/auto-spatializer-extension',
    });
    expect(md).toContain('## Release Summary (v0.0.4)');
    expect(md).toContain('`v0.0.3..v0.0.4`');
    expect(md).toContain('auto-spatializer-extension-v0.0.4.zip');
    expect(md).toContain('`0.0.4`');
    expect(md).toContain('Remote Code');
    expect(md).toContain('- Apply Material 3 Expressive UI across all extension surfaces\n');
  });

  it('falls back cleanly when no commits exist in range', () => {
    const notes = buildTagDiffNotesMarkdown({ tag: 'v0.0.4', commits: [] });
    expect(notes).toContain('Maintenance release.');
  });

  it('produces plain-text CWS store listing + What’s New with zero Markdown or CI/chore noise', () => {
    const bullets = formatCwsPlainBullets([
      '- chore(release): v0.0.4 (1234567)',
      '- ci: update workflow cache (2345678)',
      '- docs: polish readme (3456789)',
      '- Improve `WebXR` **performance** and [docs](https://example.com) (abcdef0)',
    ]);
    expect(bullets).toEqual(['- Improve WebXR performance and docs']);

    const cwsText = buildCwsPlainTextReleaseNotes({
      tag: 'v0.0.4',
      commits: ['- chore(release): v0.0.4 (1234567)', ...sampleCommits],
    });
    expect(cwsText).toContain("What's New in v0.0.4:");
    expect(cwsText).toContain('- Apply Material 3 Expressive UI across all extension surfaces');
    expect(cwsText).not.toContain('chore(release)');
    expect(cwsText).not.toContain('459fa12');
    expect(cwsText.length).toBeLessThanOrEqual(16000);
  });

  it('caps bundled popup release notes to 5 recent versions and 8 items for latest', () => {
    const commits = Array.from({ length: 12 }, (_, i) => `- Feature ${i} (abcdef${i % 10})`);
    const sixReleases = Array.from({ length: 6 }, (_, i) => ({
      version: `0.0.${6 - i}`,
      tag: `v0.0.${6 - i}`,
      date: `2026-12-0${6 - i}`,
      notes: i === 0 ? [commits[0], ...commits] : [`Update for v0.0.${6 - i}`],
    }));
    const payload = buildReleaseNotesPayload({
      version: '0.0.6',
      tag: 'v0.0.6',
      commits,
      releases: sixReleases,
    });
    expect(payload.version).toBe('0.0.6');
    expect(payload.tag).toBe('v0.0.6');
    expect(payload.notes.length).toBe(8);
    expect(payload.notes[0]).toBe('Feature 0');
    expect(payload.releases.length).toBe(5);
    expect(payload.releases.map((r) => r.tag)).toEqual(['v0.0.6', 'v0.0.5', 'v0.0.4', 'v0.0.3', 'v0.0.2']);

    const cwsText = buildCwsPlainTextReleaseNotes({
      tag: 'v0.0.6',
      releases: payload.releases,
    });
    expect(cwsText).toContain("What's New in v0.0.6 (2026-12-06):");
    expect(cwsText).toContain("What's New in v0.0.2 (2026-12-02):");
    expect(cwsText).not.toContain('v0.0.1');
  });

  it('parses curated bullets while ignoring PGP signatures and git trailers', () => {
    const raw = [
      'chore(release): v0.0.4',
      '',
      '- Material 3 Expressive UI across all surfaces',
      '* Faster 90Hz WebXR rendering',
      'Signed-off-by: Dev <dev@example.com>',
      '-----BEGIN PGP SIGNATURE-----',
      '- Not a bullet inside signature',
      '-----END PGP SIGNATURE-----',
    ].join('\n');
    expect(parseCuratedBulletLines(raw)).toEqual([
      '- Material 3 Expressive UI across all surfaces',
      '- Faster 90Hz WebXR rendering',
    ]);
  });

  it('parses agent output cleanly and resolves agent CLI presets', () => {
    const prompt = buildAgentReleasePrompt({
      tag: 'v0.0.4',
      prevTag: 'v0.0.3',
      commits: sampleCommits,
      diffStat: '4 files changed',
      changedFiles: ['.github/workflows/ci.yml', 'README.md', 'src/popup/popup.ts'],
    });
    expect(prompt).toContain('v0.0.3..v0.0.4');
    expect(prompt).toContain('src/popup/popup.ts');
    expect(prompt).not.toContain('.github/workflows/ci.yml');
    expect(prompt).not.toContain('README.md');
    expect(prompt).toContain('Breaking changes');
    expect(prompt).toContain('Strictly EXCLUDE');

    const parsed = parseAgentBulletOutput(
      'Here are the notes:\n```text\n- **Material 3** UI polish\n- Faster `WebXR` rendering\n```\n',
    );
    expect(parsed).toEqual(['- Material 3 UI polish', '- Faster WebXR rendering']);

    expect(resolveAgentInvocation('auto', (c) => c === 'agy')).toEqual({
      cmd: 'agy',
      args: ['-p', '--disable-slash-commands', '--output-format', 'text'],
    });
    expect(resolveAgentInvocation('agy', (c) => c === 'agy')).toEqual({
      cmd: 'agy',
      args: ['-p', '--disable-slash-commands', '--output-format', 'text'],
    });
    expect(resolveAgentInvocation('auto', () => false)).toBeNull();
    expect(resolveAgentInvocation('my-agent --fast', (c) => c === 'my-agent')).toEqual({
      cmd: 'my-agent',
      args: ['--fast'],
    });
    expect(resolveAgentInvocation('missing-agent', () => false)).toBeNull();
    expect(buildReleaseCommitMessage({ tag: 'v0.0.4', bullets: parsed })).toBe(
      'chore(release): v0.0.4\n\n- Material 3 UI polish\n- Faster WebXR rendering\n',
    );
  });

  it('prefers annotated tag notes over release commit body over raw git commits', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-release-git-'));
    const git = (args) =>
      execFileSync('git', args, {
        cwd: dir,
        stdio: 'ignore',
        env: {
          ...process.env,
          GIT_AUTHOR_NAME: 'Test',
          GIT_AUTHOR_EMAIL: 'test@example.com',
          GIT_COMMITTER_NAME: 'Test',
          GIT_COMMITTER_EMAIL: 'test@example.com',
        },
      });
    try {
      git(['init']);
      fs.writeFileSync(path.join(dir, 'a.txt'), 'v1\n');
      git(['add', 'a.txt']);
      git(['commit', '-m', 'Initial raw commit']);
      git(['tag', 'v0.0.1']);

      fs.writeFileSync(path.join(dir, 'a.txt'), 'v2\n');
      git(['add', 'a.txt']);
      git(['commit', '-m', 'chore(release): v0.0.2\n\n- Curated commit body highlight']);
      git(['tag', 'v0.0.2']);

      fs.writeFileSync(path.join(dir, 'a.txt'), 'v3\n');
      git(['add', 'a.txt']);
      git(['commit', '-m', 'chore(release): v0.0.3\n\n- Commit body overridden by tag']);
      git(['tag', '-a', 'v0.0.3', '-m', 'Release v0.0.3\n\n- Annotated tag curated note']);

      const releases = collectRecentVersionReleases({
        targetRef: 'v0.0.3',
        tag: 'v0.0.3',
        version: '0.0.3',
        cwd: dir,
      });
      expect(releases.map((r) => r.tag)).toEqual(['v0.0.3', 'v0.0.2', 'v0.0.1']);
      expect(releases[0].notes).toEqual(['Annotated tag curated note']);
      expect(releases[1].notes).toEqual(['Curated commit body highlight']);
      expect(releases[2].notes).toEqual(['Initial raw commit']);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('matches per-version release-notes/<version>*.md by version prefix without false matches', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-release-files-'));
    try {
      const notesDir = path.join(dir, 'release-notes');
      fs.mkdirSync(notesDir, { recursive: true });
      fs.writeFileSync(path.join(notesDir, 'v0.0.40.md'), '## v0.0.40\n\n- Wrong version\n');
      expect(findVersionReleaseNoteFile({ tag: 'v0.0.4', cwd: dir })).toBeNull();

      const prefixedPath = path.join(notesDir, '0.0.4-highlights.md');
      fs.writeFileSync(prefixedPath, '## v0.0.4\n\n- Prefixed file note\n');
      expect(findVersionReleaseNoteFile({ tag: 'v0.0.4', cwd: dir })).toBe(prefixedPath);

      const exactPath = path.join(notesDir, 'v0.0.4.md');
      fs.writeFileSync(
        exactPath,
        buildVersionReleaseNoteMarkdown({
          tag: 'v0.0.4',
          bullets: ['- Exact version file highlight'],
        }),
      );
      expect(findVersionReleaseNoteFile({ tag: 'v0.0.4', cwd: dir })).toBe(exactPath);
      const read = readVersionReleaseNoteFile({ tag: 'v0.0.4', cwd: dir });
      expect(read?.bullets).toEqual(['- Exact version file highlight']);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('prefers per-version release-notes file over annotated tag and raw commits', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'as-release-priority-'));
    const git = (args) =>
      execFileSync('git', args, {
        cwd: dir,
        stdio: 'ignore',
        env: {
          ...process.env,
          GIT_AUTHOR_NAME: 'Test',
          GIT_AUTHOR_EMAIL: 'test@example.com',
          GIT_COMMITTER_NAME: 'Test',
          GIT_COMMITTER_EMAIL: 'test@example.com',
        },
      });
    try {
      git(['init']);
      fs.mkdirSync(path.join(dir, 'release-notes'), { recursive: true });
      fs.writeFileSync(
        path.join(dir, 'release-notes', 'v0.0.4.md'),
        '## v0.0.4\n\n- File-curated highlight\n',
      );
      git(['add', 'release-notes/v0.0.4.md']);
      git(['commit', '-m', 'chore(release): v0.0.4\n\n- Commit body fallback']);
      git(['tag', '-a', 'v0.0.4', '-m', 'Release v0.0.4\n\n- Tag fallback']);

      const releases = collectRecentVersionReleases({
        targetRef: 'v0.0.4',
        tag: 'v0.0.4',
        version: '0.0.4',
        cwd: dir,
      });
      expect(releases[0].notes).toEqual(['File-curated highlight']);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('normalizes version-only release CLI input and rejects invalid versions', () => {
    expect(normalizeReleaseVersionInput('0.0.4')).toEqual({ version: '0.0.4', tag: 'v0.0.4' });
    expect(normalizeReleaseVersionInput('v1.2.3')).toEqual({ version: '1.2.3', tag: 'v1.2.3' });
    expect(() => normalizeReleaseVersionInput('')).toThrow(/Usage:/);
    expect(() => normalizeReleaseVersionInput('0.0.0')).toThrow(/Invalid Chrome Web Store version/);
    expect(() => normalizeReleaseVersionInput('01.2.3')).toThrow(/Invalid Chrome Web Store version/);
  });

  it('parses release script flags cleanly with agy & push defaults', () => {
    expect(parseReleaseArgs(['0.0.4'])).toEqual({
      versionInput: '0.0.4',
      push: true,
      useAgent: true,
      agentSpec: 'agy',
      dryRun: false,
    });
    expect(parseReleaseArgs(['v0.0.5', '--no-push', '--no-agent', '--dry-run'])).toEqual({
      versionInput: 'v0.0.5',
      push: false,
      useAgent: false,
      agentSpec: 'agy',
      dryRun: true,
    });
  });
});
