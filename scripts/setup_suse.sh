#!/usr/bin/env bash
# Fetch the SuSe baseline (authors' code and datasets), apply our two patches, and build it.
#
#   scripts/setup_suse.sh            clone + patch + build   (needs git, CMake >= 3.16, a C++20 compiler, Boost headers)
#   scripts/setup_suse.sh --fetch    clone + patch only      (enough for scripts/prepare_data.py)
#
# Result: third_party/SuSe (sources and data, not tracked by git) and baselines/suse/build/summary_selector{,_wide,_unbounded}.
set -euo pipefail

SUSE_URL=https://github.com/spurtzel/SuSe.git
SUSE_COMMIT=9b57e5981c150cae9b0936a39dbf9bc9e11595f0   # the version used in the paper (2025-08-27)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/SuSe"

if [ ! -d "$DEST/.git" ]; then
  mkdir -p "$ROOT/third_party"
  git clone "$SUSE_URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin "$SUSE_COMMIT" 2>/dev/null || true
if [ "$(git -C "$DEST" rev-parse HEAD)" != "$SUSE_COMMIT" ]; then
  git -C "$DEST" checkout --quiet "$SUSE_COMMIT"
fi

# apply the patches once (idempotent)
for p in "$ROOT"/baselines/suse/patches/*.patch; do
  if git -C "$DEST" apply --reverse --check "$p" 2>/dev/null; then
    echo "already applied: $(basename "$p")"
  else
    git -C "$DEST" apply "$p"
    echo "applied: $(basename "$p")"
  fi
done

[ "${1:-}" = "--fetch" ] && exit 0

# Boost: on macOS prefer Homebrew's copy (an Anaconda installation on the include path ships Boost headers that pull
# in an incompatible fmt).
CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release)
if command -v brew >/dev/null 2>&1 && brew --prefix boost >/dev/null 2>&1; then
  BREW="$(brew --prefix)"
  BOOST_DIR="$(ls -d "$BREW"/lib/cmake/Boost-* 2>/dev/null | sort -V | tail -1 || true)"
  CMAKE_ARGS+=(-DCMAKE_PREFIX_PATH="$BREW")
  [ -n "$BOOST_DIR" ] && CMAKE_ARGS+=(-DBoost_DIR="$BOOST_DIR")
fi

cmake -S "$ROOT/baselines/suse" -B "$ROOT/baselines/suse/build" "${CMAKE_ARGS[@]}"
cmake --build "$ROOT/baselines/suse/build" -j
"$ROOT/baselines/suse/build/suse_tests" --minimal
echo "SuSe baseline ready in baselines/suse/build/"
