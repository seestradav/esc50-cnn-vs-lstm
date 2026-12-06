#!/usr/bin/env bash
# Descarga ESC-50 (https://github.com/karolpiczak/ESC-50) en data/raw/ESC-50-master
# No requiere cuenta ni API key. Uso: bash scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/raw
URL=https://github.com/karolpiczak/ESC-50/archive/master.zip
mkdir -p "$DEST"
if [ ! -d "$DEST/ESC-50-master" ]; then
  curl -sS -L --fail -o "$DEST/ESC-50-master.zip" "$URL"
  unzip -q -n "$DEST/ESC-50-master.zip" -d "$DEST"
fi
echo "Clips: $(ls "$DEST/ESC-50-master/audio" | wc -l)  (esperado: 2000)"
