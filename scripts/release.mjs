#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { isValidCwsVersion } from './sync-manifest-version.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

/**
 * Normalizes and validates a release version input (e.g. `0.0.4` or `v0.0.4`)
 * into `{ version: "0.0.4", tag: "v0.0.4" }` compliant with Chrome Web Store rules.
 */
export function normalizeReleaseVersionInput(rawInput) {
  if (typeof rawInput !== 'string' || rawInput.trim().length === 0) {
    throw new Error('Usage: npm run release -- <version> [--no-push] [--no-agent] [--agent <cmd>]');
  }
  const trimmed = rawInput.trim();
  const bare = trimmed.replace(/^v/i, '');
  if (!isValidCwsVersion(bare)) {
    throw new Error(
      `Invalid Chrome Web Store version "${rawInput}". ` +
        'Expected 1-4 dot-separated integers in 0..65535 (no leading zeros, non-zero), e.g. 0.0.4.',
    );
  }
  return {
    version: bare,
    tag: `v${bare}`,
  };
}

export function parseReleaseArgs(argv) {
  const out = {
    versionInput: '',
    push: true,
    useAgent: true,
    agentSpec: 'agy',
    dryRun: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--no-push') {
      out.push = false;
    } else if (token === '--push') {
      out.push = true;
    } else if (token === '--no-agent') {
      out.useAgent = false;
    } else if (token === '--dry-run') {
      out.dryRun = true;
    } else if (token === '--agent') {
      const next = argv[i + 1];
      if (next && !next.startsWith('-')) {
        out.agentSpec = next;
        i++;
      }
      out.useAgent = true;
    } else if (!token.startsWith('-') && !out.versionInput) {
      out.versionInput = token;
    }
  }
  return out;
}

function run(cmd, args, cwd = ROOT) {
  execFileSync(cmd, args, { cwd, stdio: 'inherit' });
}

function runCapture(cmd, args, cwd = ROOT) {
  return execFileSync(cmd, args, {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
  }).trim();
}

function hasGitRef(ref, cwd = ROOT) {
  try {
    execFileSync('git', ['rev-parse', '-q', '--verify', ref], { cwd, stdio: 'ignore' });
    return true;
  } catch {
    return false;
  }
}

function main() {
  const opts = parseReleaseArgs(process.argv.slice(2));
  const { version, tag } = normalizeReleaseVersionInput(opts.versionInput);
  const noteRelPath = path.join('release-notes', `${tag}.md`);

  const dirty = runCapture('git', ['status', '--porcelain']);
  if (dirty.length > 0) {
    throw new Error('Working tree is not clean. Commit or stash pending changes before running release.');
  }
  if (hasGitRef(`refs/tags/${tag}`)) {
    throw new Error(`Git tag "${tag}" already exists.`);
  }

  if (opts.dryRun) {
    console.log(`[dry-run] Would release version=${version}, tag=${tag}, note=${noteRelPath}`);
    console.log(
      `[dry-run] agent=${opts.useAgent ? opts.agentSpec : 'disabled'}, push=${opts.push ? 'yes' : 'no'}`,
    );
    return;
  }

  // 1. Generate per-version release notes before creating the tag
  const noteArgs = ['scripts/generate-release-summary.mjs', '--write-version-note', '--tag', tag];
  if (opts.useAgent) {
    noteArgs.push('--agent', opts.agentSpec);
  }
  run('node', noteArgs);

  // 2. Bump package.json, package-lock.json, and public/manifest.json versions
  run('npm', ['version', version, '--no-git-tag-version', '--allow-same-version']);
  const manifestPath = path.join(ROOT, 'public/manifest.json');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  manifest.version = version;
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
  run('npx', ['--no-install', 'biome', 'format', '--write', 'package.json', 'public/manifest.json']);

  // 3. Run full local verification & Chrome Web Store ZIP validation
  run('npm', ['run', 'lint']);
  run('npm', ['run', 'typecheck']);
  run('npm', ['test']);
  run('npm', ['run', 'build:release']);
  run('node', [
    'scripts/generate-release-summary.mjs',
    '--json',
    '--require-version-file',
    '--manifest',
    'dist/manifest.json',
    '--tag',
    tag,
    '--out',
    'dist/release-notes.json',
  ]);

  const tmpZip = path.join(os.tmpdir(), `auto-spatializer-extension-${tag}-${Date.now()}.zip`);
  try {
    run(
      'zip',
      ['-r', '-9', tmpZip, '.', '-x', '*.map', '*.DS_Store', '__MACOSX/*', 'Thumbs.db'],
      path.join(ROOT, 'dist'),
    );
    run('node', ['scripts/verify-cws-zip.mjs', tmpZip]);
  } finally {
    fs.rmSync(tmpZip, { force: true });
  }

  // 4. Create the single release commit + matching tag
  const filesToStage = ['package.json', 'public/manifest.json', noteRelPath];
  if (fs.existsSync(path.join(ROOT, 'package-lock.json'))) {
    filesToStage.push('package-lock.json');
  }
  run('git', ['add', ...filesToStage]);
  run('git', ['commit', '-m', `chore(release): ${tag}`]);
  run('git', ['tag', tag]);

  console.log(`\nRelease ${tag} prepared with ${noteRelPath}:`);
  console.log(fs.readFileSync(path.join(ROOT, noteRelPath), 'utf8'));

  if (opts.push) {
    run('git', ['push', 'origin', 'HEAD', tag]);
    console.log(`Pushed release commit and tag ${tag} to origin.`);
  } else {
    console.log(`Skipped push (--no-push). Push when ready: git push origin HEAD ${tag}`);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
