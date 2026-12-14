#!/usr/bin/env bash
# Builds round2/l3smoke/checkout/ (the clean checkout modal_l3_smoke.py ships to /checkout) from a committed revision, default HEAD.
# git archive exports tracked files only: no .git, no untracked or ignored files, no local edits.
#   bash round2/l3smoke/make_checkout.sh [REV]
set -euo pipefail
rev="${1:-HEAD}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
dst="$here/checkout"
if [ -e "$dst" ]; then
  echo "make_checkout.sh: $dst exists; remove it first" >&2
  exit 1
fi
mkdir "$dst"
git -C "$repo" archive --format=tar "$rev" | tar -x -C "$dst"
git -C "$repo" rev-parse "$rev" > "$dst/.l3smoke_rev"
echo "checkout of $(cat "$dst/.l3smoke_rev") at $dst"
