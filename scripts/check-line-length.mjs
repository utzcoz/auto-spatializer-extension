#!/usr/bin/env node
/**
 * Enforces a hard maximum line length (110 chars) across all TypeScript and
 * JavaScript sources (`src/`, `tests/`, `scripts/`), complementing Biome's
 * AST formatter which cannot wrap comments or raw string/template literals.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const MAX_LINE_LENGTH = 110;
const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TARGET_DIRS = ['src', 'tests', 'scripts'];

function collectSourceFiles(dir) {
  const results = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectSourceFiles(full));
    } else if (/\.(ts|mjs)$/.test(entry.name)) {
      results.push(full);
    }
  }
  return results;
}

const violations = [];
for (const relDir of TARGET_DIRS) {
  for (const file of collectSourceFiles(path.join(ROOT_DIR, relDir))) {
    const relPath = path.relative(ROOT_DIR, file);
    const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      if (lines[i].length > MAX_LINE_LENGTH) {
        violations.push({ file: relPath, line: i + 1, length: lines[i].length, text: lines[i] });
      }
    }
  }
}

if (violations.length > 0) {
  console.error(
    `Line length check failed: ${violations.length} line(s) exceed ${MAX_LINE_LENGTH} characters:`,
  );
  for (const v of violations) {
    console.error(`  ${v.file}:${v.line} (${v.length} > ${MAX_LINE_LENGTH})`);
  }
  process.exit(1);
}

console.log(`Checked line lengths across ${TARGET_DIRS.join(', ')}: all lines <= ${MAX_LINE_LENGTH} chars.`);
