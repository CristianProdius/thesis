#!/usr/bin/env bash
# cleanup.sh — Remove build artifacts, caches, and clutter from the workspace.
# Run from the project root:  bash scripts/cleanup.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "Cleaning workspace: $ROOT"

# ── LaTeX build artifacts ────────────────────────────────────────────
echo "Removing LaTeX build artifacts..."
find "$ROOT/paper" "$ROOT/thesis" \
  \( -name "*.aux" -o -name "*.log" -o -name "*.out" \
     -o -name "*.bbl" -o -name "*.blg" -o -name "*.lof" \
     -o -name "*.lot" -o -name "*.toc" -o -name "*.fls" \
     -o -name "*.fdb_latexmk" -o -name "*.synctex.gz" \
     -o -name "missfont.log" -o -name "texput.log" \) \
  -delete 2>/dev/null || true

# ── Python caches ────────────────────────────────────────────────────
echo "Removing __pycache__ directories (outside .venv)..."
find "$ROOT" -type d -name "__pycache__" -not -path "*/.venv/*" -exec rm -rf {} + 2>/dev/null || true
find "$ROOT" -name "*.pyc" -not -path "*/.venv/*" -delete 2>/dev/null || true

# ── pytest cache ─────────────────────────────────────────────────────
echo "Removing .pytest_cache..."
find "$ROOT" -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true

# ── macOS clutter ────────────────────────────────────────────────────
echo "Removing .DS_Store files..."
find "$ROOT" -name ".DS_Store" -delete 2>/dev/null || true

# ── Stray node_modules ──────────────────────────────────────────────
if [ -d "$ROOT/thesis/diagrams/node_modules" ]; then
  echo "Removing thesis/diagrams/node_modules (285MB)..."
  rm -rf "$ROOT/thesis/diagrams/node_modules"
fi

# ── Empty directories ────────────────────────────────────────────────
echo "Removing empty directories..."
find "$ROOT/fold-agent/external" -type d -empty -delete 2>/dev/null || true
find "$ROOT/fold-agent/verl" -type d -empty -delete 2>/dev/null || true

echo "Done. Cleaned workspace."
