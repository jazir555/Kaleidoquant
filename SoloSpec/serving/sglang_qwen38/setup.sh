#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Apply the selected model's patches to pinned SGLang and FlashInfer 0.6.15.
# Usage: bash setup.sh [--diffusiongemma|--qwen-onepass] [DEST]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROFILE=Qwen3.8-27B
DEFAULT_DEST="$HERE/runtime"
EXTRA_PATCHES=("$HERE/patches/sglang-litetree.patch" "$HERE/../diffusiongemma/sglang-block-stop.patch")
case ${1:-} in
  --qwen-onepass)
    PROFILE=Qwen3.8-27B-one-pass
    DEFAULT_DEST="$HERE/../sglang_qwen38_onepass/runtime"
    EXTRA_PATCHES+=("$HERE/../sglang_qwen38_onepass/onepass.patch")
    shift ;;
  --litetree)
    # Retain the original invocation and its default destination for existing installs.
    DEFAULT_DEST=solospec_sglang
    shift ;;
  --diffusiongemma)
    PROFILE=DiffusionGemma
    DEFAULT_DEST=solospec_sglang
    EXTRA_PATCHES=(
      "$HERE/../diffusiongemma/sglang-block-stop.patch"
      "$HERE/../diffusiongemma/sglang-gemma-window.patch"
      "$HERE/../diffusiongemma/sglang-tree-sampling.patch"
    )
    shift ;;
esac
if [[ $PROFILE != DiffusionGemma ]]; then
  EXTRA_PATCHES+=("$HERE/patches/sglang-qwen-request-seed.patch" "$HERE/patches/sglang-request-seed-dispatch.patch")
  if [[ $PROFILE == Qwen3.8-27B-one-pass ]]; then
    EXTRA_PATCHES+=("$HERE/../sglang_qwen38_onepass/sampling.patch")
  fi
fi
EXTRA_PATCHES+=("$HERE/patches/sglang-request-controls.patch")
if [[ $PROFILE == Qwen3.8-27B ]]; then
  EXTRA_PATCHES+=(
    "$HERE/patches/sglang-qwen-twopass-controls.patch"
    "$HERE/patches/sglang-qwen-twopass-seed-kernel.patch"
  )
fi
case "$PROFILE" in
  DiffusionGemma)
    EXTRA_PATCHES+=("$HERE/../diffusiongemma/sglang-verify-capacity.patch" "$HERE/patches/sglang-request-seed-dispatch.patch") ;;
  Qwen3.8-27B)
    EXTRA_PATCHES+=("$HERE/patches/sglang-qwen-twopass-capacity.patch") ;;
  Qwen3.8-27B-one-pass)
    EXTRA_PATCHES+=("$HERE/patches/sglang-qwen-ignore-eos.patch") ;;
esac
EXTRA_PATCHES+=("$HERE/patches/sglang-parallel-seed.patch" "$HERE/patches/sglang-sampling-seed-range.patch")
if [[ $PROFILE == DiffusionGemma ]]; then
  EXTRA_PATCHES+=("$HERE/../diffusiongemma/sglang-ar-request-seeds.patch")
elif [[ $PROFILE == Qwen3.8-27B ]]; then
  EXTRA_PATCHES+=("$HERE/patches/sglang-qwen-shared-seed-check.patch")
fi
if [[ $# -gt 1 || ${1:-} == -* ]]; then
  echo "Usage: bash setup.sh [--diffusiongemma|--qwen-onepass] [DEST]" >&2
  exit 2
fi
DEST=$(mkdir -p "${1:-$DEFAULT_DEST}" && cd "${1:-$DEFAULT_DEST}" && pwd)
BASE=fec613184480bd6fc5bfc9967bfb24a6125f684c
PYTHON=${PYTHON:-python3}
SGLANG_SRC="$DEST/sglang"
BASE_PATCH="$HERE/patches/sglang-solospec.patch"

# Serialize setup against other installers using this destination. The shell holds the descriptor.
exec 9>>"$DEST/.solospec-setup.lock"
"$PYTHON" -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'

checkout_sglang() {
  git -C "$1" fetch -q --depth 1 https://github.com/sgl-project/sglang.git "$BASE"
  git -C "$1" checkout -q --detach FETCH_HEAD
  git -C "$1" apply --whitespace=nowarn "$BASE_PATCH"
}

if [[ ! -e "$SGLANG_SRC" && ! -L "$SGLANG_SRC" ]] ||
   [[ -d "$SGLANG_SRC" && ! -L "$SGLANG_SRC" && -z $(ls -A "$SGLANG_SRC") ]]; then
  (
    stage=$(mktemp -d "$DEST/.sglang.XXXXXX")
    trap 'rm -rf "$stage"' EXIT
    git init -q "$stage/checkout"
    checkout_sglang "$stage/checkout"
    git -C "$stage/checkout" apply --whitespace=nowarn "${EXTRA_PATCHES[@]}"
    "$PYTHON" -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$stage/checkout" "$SGLANG_SRC"
  )
  echo "Prepared SGLang $BASE -> $SGLANG_SRC"
elif [[ ! -e "$SGLANG_SRC/.git" ||
        $(git -C "$SGLANG_SRC" rev-parse --show-toplevel 2>/dev/null) != "$(cd "$SGLANG_SRC" && pwd -P)" ]]; then
  echo "SGLang destination contains existing files. Use a fresh destination." >&2
  exit 1
elif ! git -C "$SGLANG_SRC" rev-parse --verify --quiet HEAD >/dev/null; then
  # Earlier installers created .git before their fetch. Resume an empty checkout only.
  if [[ ! -d "$SGLANG_SRC/.git" || -n $(git -C "$SGLANG_SRC" for-each-ref) ||
        -n $(git -C "$SGLANG_SRC" status --porcelain --untracked-files=all --ignored) ]]; then
    echo "SGLang destination contains existing files or Git refs. Use a fresh destination." >&2
    exit 1
  fi
  checkout_sglang "$SGLANG_SRC"
fi

if [[ $(git -C "$SGLANG_SRC" rev-parse HEAD) != "$BASE" ]]; then
  echo "$PROFILE requires SGLang at $BASE. Use a fresh destination." >&2
  exit 1
fi
# Upgrade only a recognized start tree. Leave existing edits and the user's index intact.
(
  CHECK_DIR=$(mktemp -d "$DEST/.check-sglang.XXXXXX")
  trap 'rm -rf "$CHECK_DIR"' EXIT
  export GIT_INDEX_FILE="$CHECK_DIR/index"
  cd "$SGLANG_SRC"
  matches_index() {
    git update-index --refresh >/dev/null && git diff-files --quiet
  }
  git read-tree "$BASE"
  start=
  for patch in "$BASE_PATCH" "${EXTRA_PATCHES[@]}"; do
    if matches_index; then start=$(git write-tree); fi
    git apply --cached --whitespace=nowarn "$patch"
    # The two-pass tree is also a prefix of one-pass. A reused one-pass
    # destination must match at or after its own first patch.
    if [[ $patch == */onepass.patch && -d "$DEST/flashinfer_0615" ]]; then start=; fi
  done
  if ! matches_index; then
    # One-pass uses its own directory. Recognized historical runtimes are also
    # valid two-pass or Gemma installs, even when their patched trees differ.
    if [[ $PROFILE == Qwen3.8-27B-one-pass && -d "$DEST/flashinfer_0615" && -z $start ]]; then
      echo "This directory already contains a SoloSpec runtime. Choose a separate one-pass destination." >&2
      exit 1
    fi
    if [[ -z $start ]]; then
      # A previously installed patch can differ only in its source comments.
      # Identify the complete installed tree before updating any working file.
      expected=$(git write-tree)
      git add -u -- .
      start=$(git write-tree)
      git read-tree "$expected"
      case "$PROFILE:$start" in
        *:a58d0b417dcd80b811c025be59c094e8a9f7997d | \
        Qwen3.8-27B:ada5115bb5ef69d65a3cddff4426c2798b04863b | \
        Qwen3.8-27B:5e280c04bff8da3bceb806fd2b3c634e9f82161f | \
        Qwen3.8-27B:2bcadd889decc148c4fd660bc38f3fa4eeb3f14b | \
        Qwen3.8-27B:277baf9b3bd41b0887c8c4112ccfe73b4d86462b | \
        Qwen3.8-27B:b6d31b50c08a30b9d2d40af56a4bd1acfb717a9e | \
        DiffusionGemma:32bad6da22c3d50ae00a3cdf3b77f2485446f290 | \
        DiffusionGemma:c5db3c5563074f2de8e54169d818e73f341d2d4f | \
        DiffusionGemma:a0b4f413d1b8594ebcb07549b4d782946cd857ff) ;;
        *) echo "SGLang contains local changes. Use a fresh destination." >&2; exit 1 ;;
      esac
    fi
    git diff --cached --binary "$start" > "$CHECK_DIR/combined.patch"
    git apply --whitespace=nowarn "$CHECK_DIR/combined.patch"
  fi
  if ! matches_index; then
    echo "SGLang differs from the documented $PROFILE build. Use a fresh destination." >&2
    exit 1
  fi
  echo "Verified SoloSpec $PROFILE SGLang tree $(git write-tree)"
)

FLASHINFER="$DEST/flashinfer_0615"
FLASH_PATCH="$HERE/patches/flashinfer-0.6.15-solospec.patch"
if [[ ! -d "$FLASHINFER" ]]; then
  (
    work=$(mktemp -d "$DEST/.flashinfer.XXXXXX")
    trap 'rm -rf "$work"' EXIT
    "$PYTHON" -m pip download -q --only-binary=:all: --no-deps flashinfer_python==0.6.15 -d "$work"
    "$PYTHON" -m zipfile -e "$work"/flashinfer_python-0.6.15-*.whl "$work/package"
    patch -s -d "$work/package" -p1 < "$FLASH_PATCH"
    # Publish the directory only after extraction and patching both complete.
    "$PYTHON" - "$work/package" "$FLASHINFER" <<'PYTHON'
import errno
import os
import sys

try:
    os.rename(sys.argv[1], sys.argv[2])
except OSError as error:
    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
        raise
PYTHON
  )
fi
if ! patch --dry-run -s -f -R -d "$FLASHINFER" -p1 < "$FLASH_PATCH" > /dev/null 2>&1; then
  echo "FlashInfer differs from the documented build. Use a fresh destination." >&2
  exit 1
fi
echo "Verified FlashInfer 0.6.15 + SoloSpec patch -> $FLASHINFER"
echo "$PROFILE runtime ready at $DEST"
