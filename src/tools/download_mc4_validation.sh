#!/usr/bin/env bash
# Download mC4 validation shards (what vocabtrimmer/mc4_validation's loading script fetches)
# from allenai/c4 multilingual/ at a pinned revision. License: ODC-BY.
# Usage: download_mc4_validation.sh OUT_DIR [LANG:N_SHARDS ...]   (default: en:128 zh:2)
# Idempotent: complete files are skipped, partial ones resumed. JOBS=4 parallel downloads.
set -euo pipefail
OUT="$1"; shift
SPECS=("${@:-}")
[[ -z "${SPECS[0]}" ]] && SPECS=(en:128 zh:2)
BASE="https://huggingface.co/datasets/allenai/c4/resolve/1ddc917116b730e1859edef32896ec5c16be51d0/multilingual"

files=()
for spec in "${SPECS[@]}"; do
  lang="${spec%%:*}" n="${spec##*:}"
  mkdir -p "$OUT/$lang"
  for ((i = 0; i < n; i++)); do
    files+=("$lang/$(printf 'c4-%s-validation.tfrecord-%05d-of-%05d.json.gz' "$lang" "$i" "$n")")
  done
done

printf '%s\n' "${files[@]}" | xargs -P "${JOBS:-4}" -I{} sh -c '
  dst="$1/{}"
  gzip -t "$dst" 2>/dev/null && exit 0
  curl -sSL --retry 5 -C - -o "$dst.part" "$2/$(basename {})" && mv "$dst.part" "$dst" && echo "ok {}"
' _ "$OUT" "$BASE"

for f in "${files[@]}"; do gzip -t "$OUT/$f"; done
echo "all ${#files[@]} files verified"
