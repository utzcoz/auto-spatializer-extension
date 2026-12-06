#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$ROOT_DIR/.npm-env"

mkdir -p "$VENV_DIR/cache" "$VENV_DIR/prefix"

export NPM_CONFIG_CACHE="$VENV_DIR/cache"
export NPM_CONFIG_PREFIX="$VENV_DIR/prefix"
export NPM_CONFIG_USERCONFIG="$ROOT_DIR/.npmrc"
export PATH="$ROOT_DIR/node_modules/.bin:$VENV_DIR/prefix/bin:$PATH"

cd "$ROOT_DIR"
npm ci
npm run lint
npm run typecheck
npm run build
npm test
