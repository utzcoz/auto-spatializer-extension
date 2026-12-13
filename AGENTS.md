# Repository Guidelines for Agents

## Mandatory Asset License Sidecars

- Every newly added, generated, or imported non-code asset committed to this repository (including `.jpg`, `.png`, `.webp`, `.mp4`, `.webm`, `.wav`, `.mp3`, `.ttf`, `.otf`, `.onnx`, or 3D/environment files) **MUST** have a co-located `<filename>.license` file in the same directory.
- For assets created or composited specifically for Auto Spatializer (such as E2E fixture images and generated test videos):
  - `Asset: <repo-relative path>`
  - `Origin: <short description of synthetic/composited origin>`
  - `License: Dual-licensed under GNU AGPL-3.0-or-later OR Commercial (same as repository root LICENSE and LICENSE-COMMERCIAL.md).`
  - `Copyright (c) 2026 Auto Spatializer Contributors`
- For third-party permissive assets (such as CC0 environment maps): record the exact upstream title/author, source URL, and SPDX/full permissive license text (`CC0-1.0`, `MIT`, `Apache-2.0`, etc.).
- Any script that generates or exports committed media assets (such as `scripts/generate-video-fixtures.mjs`) **must** emit or refresh the accompanying `<filename>.license` sidecar automatically.

## Test Fixture Organization

- Place all video test fixtures, their ground-truth metadata `.json` files, and their `.mp4.license` sidecars directly in `tests/e2e/fixtures/videos/`.
- Place source sprites and backgrounds used to composite video fixtures (together with their `.jpg.license` sidecars) in `tests/e2e/fixtures/sources/`.
- Do not commit ad-hoc screenshots or temporary captures from `scratch/` into the repository.

## Code Quality & Verification

- Keep lines in `src/`, `tests/`, and `scripts/` at most 110 characters (`npm run lint` runs `biome check .` and `scripts/check-line-length.mjs`).
- Preserve existing comments and docstrings unrelated to your edits.
- Before finishing any code or fixture change, verify locally:
  - `npm run lint`
  - `npm run typecheck`
  - `npm test` (and `taskset -c 0-3 npm test` for low-core timing checks)
  - `npm run build`
  - Relevant live Chrome suites (`npm run test:eval`, `npm run test:eval:videos`, `npm run test:e2e`)
- Never push git commits or tags unless explicitly asked, and never add `Co-Authored-By` trailers to commit messages.
- Keep every line of every git commit message (subject and body) at most 110 characters.
