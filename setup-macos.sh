#!/usr/bin/env bash
# TÜBİTAK Türkçe ses sahteciliği projesi - macOS tek giriş betiği.
#
# Etkileşimli menü (varsayılan, TTY açıksa):
#   bash setup-macos.sh
#
# Parametreli kullanım (soru sormadan çalışır):
#   bash setup-macos.sh --mode Setup
#   bash setup-macos.sh --mode All --mlaad-limit 20
#   bash setup-macos.sh --mode Datasets --cv28-archive /path/to/cv28_tr
#   TUBITAK_ROOT=/path/to/Tubitak bash setup-macos.sh --mode Setup
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
INSTALLER="$SCRIPT_DIR/scripts/install-macos.sh"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "HATA: Bu betik yalnızca macOS üzerinde çalışır." >&2
  exit 1
fi

if [[ ! -f "$INSTALLER" ]]; then
  echo "HATA: Kurulum betiği bulunamadı: $INSTALLER" >&2
  exit 1
fi

export TUBITAK_ROOT="${TUBITAK_ROOT:-$SCRIPT_DIR}"
printf 'TÜBİTAK kurulumu başlatılıyor: %s\n' "$TUBITAK_ROOT"
exec bash "$INSTALLER" "$@"
