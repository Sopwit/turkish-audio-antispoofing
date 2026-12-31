#!/usr/bin/env bash
# TÜBİTAK 2209-A | Linux kurulum ve veri seti betiği
#
# Etkileşimli menü (varsayılan, TTY açıksa):
#   bash setup-linux.sh
#
# Parametreli kullanım (soru sormadan çalışır):
#   bash setup-linux.sh --mode Setup
#   bash setup-linux.sh --mode Setup --cpu-only
#   bash setup-linux.sh --mode All --mlaad-limit 20
#   bash setup-linux.sh --mode Datasets --cv28-archive /path/to/cv28_tr
#   bash setup-linux.sh --mode Check
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="${TUBITAK_ROOT:-$SCRIPT_DIR}"
SOURCE_DIR="$ROOT/aasist-source"
AASIST_COMMIT="a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
AASIST_SHA256="51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0"
AASIST_L_SHA256="814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a"

MODE=""
CV28_ARCHIVE=""
MLAAD_LIMIT=20
MLAAD_FULL=0
CPU_ONLY=0
INTERACTIVE=0
NON_INTERACTIVE=0
SKIP_COMMONVOICE17=0
SKIP_FLEURS=0
SKIP_GIRENIT=0
SKIP_ANILOSAN=0
SKIP_TURNTURK=0
SKIP_MLAAD=0

usage() {
  cat <<'EOF'
Kullanım: bash setup-linux.sh [seçenekler]

Modlar:
  --mode Setup|Datasets|MLAAD|All|Check   Çalıştırılacak adım (etkileşimli olmayan varsayılan: Setup)
  --interactive                           Seçim menüsünü zorla aç
  --non-interactive                       Hiç soru sormadan çalıştır

Kurulum ve veri seçenekleri:
  --cpu-only                NVIDIA GPU olsa bile CPU PyTorch kur
  --cv28-archive <klasör>   Resmî Common Voice 28.0 TR arşiv klasörünü (clips/, train.tsv, dev.tsv, test.tsv)
                            commonvoice_28_tr_full olarak dışa aktarır (QUOTE_NONE + speaker_id doğrulamalı)
  --mlaad-limit <N>         MLAAD her Türkçe TTS klasöründen en fazla N dosya (varsayılan: 20)
  --mlaad-full              Tüm Türkçe MLAAD dosyalarını indir (büyük/yavaş)
  --skip-commonvoice        Eski HF commonvoice_17_tr_fixed indirmesini atla
  --skip-fleurs             FLEURS_TR indirmesini atla
  --skip-girenit            girenit-tts-tr-synthetic indirmesini atla
  --skip-anilosan           Synthetic_Turkish_TTS_Data indirmesini atla
  --skip-turnturk           Real-TurnTurk (Apache-2.0) indirmesini atla
  --skip-mlaad              MLAAD indirmesini atla
  -h, --help                Bu yardımı göster
EOF
}

HAS_EXPLICIT_FLAGS=0
HAS_DATASET_FLAGS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { echo "HATA: --mode bir değer bekliyor." >&2; exit 2; }
      MODE="$2"; HAS_EXPLICIT_FLAGS=1; shift 2 ;;
    --cv28-archive)
      [[ $# -ge 2 ]] || { echo "HATA: --cv28-archive bir klasör yolu bekliyor." >&2; exit 2; }
      CV28_ARCHIVE="$2"; HAS_EXPLICIT_FLAGS=1; HAS_DATASET_FLAGS=1; shift 2 ;;
    --mlaad-limit)
      [[ $# -ge 2 ]] || { echo "HATA: --mlaad-limit bir sayı bekliyor." >&2; exit 2; }
      MLAAD_LIMIT="$2"; HAS_EXPLICIT_FLAGS=1; HAS_DATASET_FLAGS=1; shift 2 ;;
    --mlaad-full) MLAAD_FULL=1; HAS_EXPLICIT_FLAGS=1; HAS_DATASET_FLAGS=1; shift ;;
    --skip-commonvoice) SKIP_COMMONVOICE17=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-fleurs) SKIP_FLEURS=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-girenit) SKIP_GIRENIT=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-anilosan) SKIP_ANILOSAN=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-turnturk) SKIP_TURNTURK=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-mlaad) SKIP_MLAAD=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --cpu-only) CPU_ONLY=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --interactive) INTERACTIVE=1; shift ;;
    --non-interactive) NON_INTERACTIVE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "HATA: Bilinmeyen seçenek: $1" >&2; usage >&2; exit 2 ;;
  esac
done

normalize_path_input() {
  local val="$1"
  val="${val#"${val%%[![:space:]]*}"}"
  val="${val%"${val##*[![:space:]]}"}"
  if [[ ${#val} -ge 2 ]]; then
    if [[ ( "$val" == \"*\" ) || ( "$val" == \'*\' ) ]]; then
      val="${val:1:${#val}-2}"
      val="${val#"${val%%[![:space:]]*}"}"
      val="${val%"${val##*[![:space:]]}"}"
    fi
  fi
  # shellcheck disable=SC2088
  if [[ "$val" == "~" ]]; then
    val="$HOME"
  elif [[ "$val" == "~/"* ]]; then
    val="$HOME/${val#\~/}"
  fi
  printf '%s' "$val"
}

prompt_yes_no() {
  local prompt="$1" default="${2:-n}" reply
  read -r -p "$prompt " reply || reply=""
  reply="$(printf '%s' "$reply" | tr '[:upper:]' '[:lower:]')"
  if [[ -z "$reply" ]]; then
    [[ "$default" == "y" ]]
    return
  fi
  [[ "$reply" == "e" || "$reply" == "evet" || "$reply" == "y" || "$reply" == "yes" ]]
}

if [[ "$NON_INTERACTIVE" -eq 0 && ( "$INTERACTIVE" -eq 1 || ( "$HAS_EXPLICIT_FLAGS" -eq 0 && -t 0 ) ) ]]; then
  printf '\n============================================\n'
  printf ' TÜBİTAK 2209-A | LINUX KURULUM SEÇİMİ\n'
  printf '============================================\n'
  printf '  1) Yalnızca ortam ve model kurulumu (Setup) [varsayılan]\n'
  printf '  2) Kurulum + veri setleri (All, MLAAD model başına 20 dosya)\n'
  printf '  3) Yalnızca veri setleri (Datasets)\n'
  printf '  4) Yalnızca MLAAD TR (MLAAD)\n'
  printf '  5) Kontrol / doğrulama (Check)\n'
  read -r -p 'Seçiminiz [1-5, varsayılan 1]: ' choice || choice=""
  case "${choice:-1}" in
    1) MODE="Setup" ;;
    2) MODE="All" ;;
    3) MODE="Datasets" ;;
    4) MODE="MLAAD" ;;
    5) MODE="Check" ;;
    *) echo "HATA: Geçersiz seçim: $choice" >&2; exit 2 ;;
  esac
  if [[ "$MODE" == "All" || "$MODE" == "Datasets" ]]; then
    printf '\nCommon Voice 28.0 TR notu: resmî arşiv Mozilla Data Collective üzerinden elle indirilir.\n'
    read -r -p 'İndirilmiş CV28 arşiv klasör yolu (atlamak için boş bırakın): ' cv28_input || cv28_input=""
    cv28_input="$(normalize_path_input "$cv28_input")"
    if [[ -n "$cv28_input" ]]; then
      CV28_ARCHIVE="$cv28_input"
    fi
    if prompt_yes_no 'Eski HF commonvoice_17_tr_fixed (tarihsel) indirilsin mi? [e/H]' 'n'; then SKIP_COMMONVOICE17=0; else SKIP_COMMONVOICE17=1; fi
    if prompt_yes_no 'FLEURS_TR indirilsin mi? [E/h]' 'y'; then SKIP_FLEURS=0; else SKIP_FLEURS=1; fi
    if prompt_yes_no 'girenit-tts-tr-synthetic indirilsin mi? [E/h]' 'y'; then SKIP_GIRENIT=0; else SKIP_GIRENIT=1; fi
    if prompt_yes_no 'Synthetic_Turkish_TTS_Data indirilsin mi? [E/h]' 'y'; then SKIP_ANILOSAN=0; else SKIP_ANILOSAN=1; fi
    if prompt_yes_no 'Real-TurnTurk (Apache-2.0, harici test) indirilsin mi? [E/h]' 'y'; then SKIP_TURNTURK=0; else SKIP_TURNTURK=1; fi
    if prompt_yes_no 'MLAAD TR indirilsin mi? [E/h]' 'y'; then SKIP_MLAAD=0; else SKIP_MLAAD=1; fi
    if [[ "$SKIP_MLAAD" -eq 0 ]]; then
      if prompt_yes_no 'MLAAD TR tüm dosyalar indirilsin mi? (büyük/yavaş) [e/H]' 'n'; then
        MLAAD_FULL=1
      else
        MLAAD_FULL=0
      fi
    fi
  elif [[ "$MODE" == "MLAAD" ]]; then
    SKIP_MLAAD=0
    if prompt_yes_no 'MLAAD TR tüm dosyalar indirilsin mi? (büyük/yavaş) [e/H]' 'n'; then
      MLAAD_FULL=1
    else
      MLAAD_FULL=0
    fi
  fi
fi

if [[ -z "$MODE" ]]; then
  if [[ "$HAS_DATASET_FLAGS" -eq 1 ]]; then
    MODE="Datasets"
    echo "BİLGİ: Veri seti seçeneği verildi ancak --mode belirtilmedi; varsayılan olarak --mode Datasets kullanılıyor."
  else
    MODE="Setup"
  fi
fi

case "$MODE" in
  Setup|Datasets|MLAAD|All|Check) ;;
  *) echo "HATA: Geçersiz --mode değeri: $MODE (Setup|Datasets|MLAAD|All|Check)" >&2; exit 2 ;;
esac
if ! [[ "$MLAAD_LIMIT" =~ ^[0-9]+$ ]] || [[ "$MLAAD_LIMIT" -lt 1 ]]; then
  echo "HATA: --mlaad-limit pozitif bir tam sayı olmalı: $MLAAD_LIMIT" >&2
  exit 2
fi

STAGE_SOURCE_DIR=""
STAGE_WEIGHTS_DIR=""
cleanup_staging() {
  if [[ -n "$STAGE_SOURCE_DIR" && -e "$STAGE_SOURCE_DIR" ]]; then
    rm -rf -- "$STAGE_SOURCE_DIR"
  fi
  if [[ -n "$STAGE_WEIGHTS_DIR" && -e "$STAGE_WEIGHTS_DIR" ]]; then
    rm -rf -- "$STAGE_WEIGHTS_DIR"
  fi
}
trap cleanup_staging EXIT

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "HATA: Bu betik yalnızca Linux üzerinde çalışır (algılanan: $(uname -s))." >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "HATA: python3 bulunamadı. Python 3.11 veya üstünü kurun (ör. sudo apt install python3 python3-venv)." >&2
  exit 1
fi
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "HATA: Python 3.11 veya üstü gerekiyor; bulunan: $(python3 --version 2>&1)" >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "HATA: ffmpeg bulunamadı. Kurun (ör. sudo apt install ffmpeg veya sudo dnf install ffmpeg)." >&2
  exit 1
fi

printf '\n==> Mod: %s | Konum: %s\n' "$MODE" "$ROOT"
python3 --version
ffmpeg -version | sed -n '1p'

RUNTIME_DIR="$ROOT"
DATA_DIR="$ROOT/dataset"
RAW_DIR="$DATA_DIR"
MANIFEST_DIR="$DATA_DIR"
MODEL_DIR="$SOURCE_DIR/models/weights"
RUN_DIR="$ROOT/experiments/turkish"
if [[ -f "$ROOT/project-layout.json" && -f "$ROOT/scripts/project_paths.py" ]]; then
  RUNTIME_DIR="$(python3 "$ROOT/scripts/project_paths.py" runtime)"
  DATA_DIR="$(python3 "$ROOT/scripts/project_paths.py" data)"
  RAW_DIR="$(python3 "$ROOT/scripts/project_paths.py" raw)"
  MANIFEST_DIR="$(python3 "$ROOT/scripts/project_paths.py" manifests)"
  MODEL_DIR="$(python3 "$ROOT/scripts/project_paths.py" weights)"
  RUN_DIR="$(python3 "$ROOT/scripts/project_paths.py" runs)"
fi
ENV_DIR="$RUNTIME_DIR/.venv"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$RUNTIME_DIR/.cache/pip}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$RUNTIME_DIR/_hf_cache/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$RUNTIME_DIR/_hf_cache/xet}"
export HF_ASSETS_CACHE="${HF_ASSETS_CACHE:-$RUNTIME_DIR/_hf_cache/assets}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$RUNTIME_DIR/_hf_cache/datasets}"
mkdir -p "$ROOT" "$RUNTIME_DIR" "$DATA_DIR" "$RAW_DIR" "$MANIFEST_DIR" "$RUN_DIR"

verify_sha256() {
  local file="$1" expected="$2" actual
  if [[ ! -f "$file" ]]; then
    echo "HATA: Doğrulanacak dosya bulunamadı: $file" >&2
    return 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    actual="$(python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$file")"
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "HATA: SHA-256 doğrulaması başarısız: $file" >&2
    echo "Beklenen: $expected" >&2
    echo "Bulunan : $actual" >&2
    return 1
  fi
  echo "SHA-256 OK: $(basename "$file")"
}

ensure_venv() {
  if [[ ! -e "$ENV_DIR/pyvenv.cfg" ]]; then
    if [[ "$MODE" != "All" && "$MODE" != "Setup" ]]; then
      echo "HATA: Sanal ortam bulunamadı: $ENV_DIR. Önce 'bash setup-linux.sh --mode Setup' çalıştırın." >&2
      exit 1
    fi
    if [[ -e "$ENV_DIR" ]]; then
      echo "HATA: $ENV_DIR klasörü var fakat sanal ortam değil; otomatik silinmeyecek." >&2
      exit 1
    fi
    printf '\n==> Yeni Python sanal ortamı oluşturuluyor: %s\n' "$ENV_DIR"
    if ! python3 -m venv "$ENV_DIR"; then
      echo "HATA: venv oluşturulamadı. Debian/Ubuntu sistemlerde 'sudo apt install python3-venv' gerekebilir." >&2
      exit 1
    fi
  else
    printf '\n==> Mevcut sanal ortam kullanılacak: %s\n' "$ENV_DIR"
  fi
  if [[ ! -x "$ENV_DIR/bin/python" || ! -f "$ENV_DIR/bin/activate" ]]; then
    echo "HATA: Sanal ortam eksik veya bozuk: $ENV_DIR (python veya activate eksik). Otomatik silinmedi." >&2
    exit 1
  fi
  if ! "$ENV_DIR/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "HATA: Sanal ortam Python 3.11 veya üstü değil: $ENV_DIR. Otomatik silinmedi." >&2
    exit 1
  fi
  ENV_DIR="$(cd -- "$ENV_DIR" && pwd -P)"
  # shellcheck disable=SC1091
  source "$ENV_DIR/bin/activate"
  ACTIVE_ENV_DIR="${VIRTUAL_ENV:-}"
  if [[ -d "$ACTIVE_ENV_DIR" ]]; then
    ACTIVE_ENV_DIR="$(cd -- "$ACTIVE_ENV_DIR" && pwd -P)"
  fi
  if [[ "$ACTIVE_ENV_DIR" != "$ENV_DIR" ]]; then
    echo "HATA: Sanal ortam aktivasyonu beklenen konumu göstermiyor: ${VIRTUAL_ENV:-tanımsız}" >&2
    echo "Ortam silinmedi. Taşınmış veya bozulmuş olabilir; yeniden adlandırıp kurulumu tekrar çalıştırın." >&2
    exit 1
  fi
  python - <<'PY'
import sys
if sys.version_info < (3, 11):
    raise SystemExit(f"Sanal ortam Python 3.11+ değil: {sys.version}")
print('Etkin Python:', sys.version.split()[0])
PY
  if ! python -m pip --version >/dev/null 2>&1; then
    echo "HATA: Sanal ortamda pip çalışmıyor (eksik/yarım .venv veya python3-venv eksik olabilir): $ENV_DIR. Otomatik silinmedi." >&2
    exit 1
  fi
  HF="$ENV_DIR/bin/hf"
}

has_nvidia_gpu() {
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1
}

ensure_venv

if [[ "$MODE" == "All" || "$MODE" == "Setup" ]]; then
  if ! command -v git >/dev/null 2>&1; then
    echo "HATA: git bulunamadı. Kurun (ör. sudo apt install git)." >&2
    exit 1
  fi
  if ! command -v curl >/dev/null 2>&1; then
    echo "HATA: curl bulunamadı. Kurun (ör. sudo apt install curl)." >&2
    exit 1
  fi

  python -m pip install --upgrade pip setuptools wheel

  if [[ "$CPU_ONLY" -eq 0 ]] && has_nvidia_gpu; then
    printf '\n==> NVIDIA GPU algılandı: varsayılan PyTorch (CUDA destekli) kuruluyor\n'
    python -m pip install --upgrade torch torchaudio
  else
    if [[ "$CPU_ONLY" -eq 1 ]]; then
      printf '\n==> --cpu-only seçildi: CPU PyTorch kuruluyor\n'
    else
      printf '\n==> NVIDIA GPU algılanmadı: CPU PyTorch kuruluyor\n'
    fi
    python -m pip install --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  fi

  REQ_FILE=""
  if [[ -f "$ROOT/requirements.txt" ]]; then
    REQ_FILE="$ROOT/requirements.txt"
  elif [[ -f "$SCRIPT_DIR/requirements.txt" ]]; then
    REQ_FILE="$SCRIPT_DIR/requirements.txt"
  else
    echo "HATA: requirements.txt bulunamadı: $ROOT/requirements.txt veya $SCRIPT_DIR/requirements.txt" >&2
    exit 1
  fi
  printf '\n==> requirements.txt paketleri kuruluyor (%s)\n' "$REQ_FILE"
  python -m pip install -r "$REQ_FILE"

  printf '\n==> AASIST resmî kaynak kodu (commit=%s)\n' "$AASIST_COMMIT"
  if [[ -f "$SOURCE_DIR/main.py" ]]; then
    echo "Mevcut AASIST kaynak kodu korunuyor: $SOURCE_DIR"
  elif [[ -d "$SOURCE_DIR/.git" ]]; then
    echo "HATA: $SOURCE_DIR içinde .git var ancak main.py eksik; otomatik silinmedi." >&2
    exit 1
  elif [[ -e "$SOURCE_DIR" ]]; then
    echo "HATA: $SOURCE_DIR mevcut ancak Git deposu değil; otomatik silinmedi." >&2
    exit 1
  else
    STAGE_SOURCE_DIR="$(mktemp -d "$(dirname -- "$SOURCE_DIR")/.aasist-source.tmp.XXXXXX")"
    git init "$STAGE_SOURCE_DIR"
    git -C "$STAGE_SOURCE_DIR" remote add origin https://github.com/clovaai/aasist.git
    git -C "$STAGE_SOURCE_DIR" fetch --depth 1 origin "$AASIST_COMMIT"
    git -C "$STAGE_SOURCE_DIR" checkout --detach FETCH_HEAD
    if [[ ! -f "$STAGE_SOURCE_DIR/main.py" ]]; then
      echo "HATA: İndirilen AASIST kaynak kodunda main.py bulunamadı." >&2
      exit 1
    fi
    mv "$STAGE_SOURCE_DIR" "$SOURCE_DIR"
    STAGE_SOURCE_DIR=""
  fi

  mkdir -p "$MODEL_DIR"
  printf '\n==> Önceden eğitilmiş AASIST model ağırlıkları kontrol ediliyor / indiriliyor\n'
  if [[ ! -s "$MODEL_DIR/AASIST.pth" ]]; then
    if [[ ! -x "$HF" ]]; then
      echo "HATA: Hugging Face CLI (hf) yürütücüsü bulunamadı: $HF" >&2
      exit 1
    fi
    STAGE_WEIGHTS_DIR="$(mktemp -d "$MODEL_DIR/.weights.tmp.XXXXXX")"
    "$HF" download SpeechAntiSpoofingBenchmarks/AASIST AASIST.pth --local-dir "$STAGE_WEIGHTS_DIR"
    verify_sha256 "$STAGE_WEIGHTS_DIR/AASIST.pth" "$AASIST_SHA256"
    mv "$STAGE_WEIGHTS_DIR/AASIST.pth" "$MODEL_DIR/AASIST.pth"
    rm -rf -- "$STAGE_WEIGHTS_DIR"
    STAGE_WEIGHTS_DIR=""
  else
    verify_sha256 "$MODEL_DIR/AASIST.pth" "$AASIST_SHA256"
  fi

  if [[ ! -s "$MODEL_DIR/AASIST-L.pth" ]]; then
    STAGE_WEIGHTS_DIR="$(mktemp -d "$MODEL_DIR/.weights.tmp.XXXXXX")"
    curl -fL --retry 3 \
      -o "$STAGE_WEIGHTS_DIR/AASIST-L.pth" \
      "https://raw.githubusercontent.com/clovaai/aasist/$AASIST_COMMIT/models/weights/AASIST-L.pth"
    verify_sha256 "$STAGE_WEIGHTS_DIR/AASIST-L.pth" "$AASIST_L_SHA256"
    mv "$STAGE_WEIGHTS_DIR/AASIST-L.pth" "$MODEL_DIR/AASIST-L.pth"
    rm -rf -- "$STAGE_WEIGHTS_DIR"
    STAGE_WEIGHTS_DIR=""
  else
    verify_sha256 "$MODEL_DIR/AASIST-L.pth" "$AASIST_L_SHA256"
  fi
fi

resolve_helper_script() {
  local name="$1"
  if [[ -f "$ROOT/scripts/$name" ]]; then
    printf '%s\n' "$ROOT/scripts/$name"
  elif [[ -f "$SCRIPT_DIR/scripts/$name" ]]; then
    printf '%s\n' "$SCRIPT_DIR/scripts/$name"
  else
    echo "HATA: Yardımcı betik bulunamadı: $name" >&2
    return 1
  fi
}

export_cv28_archive() {
  local src="$1"
  local out_dir="$DATA_DIR/commonvoice_28_tr_full"
  local manifest="$MANIFEST_DIR/protokol-v5/commonvoice_28_full_manifest.jsonl"
  local provenance="$MANIFEST_DIR/protokol-v5/commonvoice_28_full_provenance.jsonl"
  if [[ ! -d "$src" ]]; then
    echo "HATA: CV28 arşiv klasörü bulunamadı: $src" >&2
    return 1
  fi
  for req in train.tsv dev.tsv test.tsv clips; do
    if [[ ! -e "$src/$req" ]]; then
      echo "HATA: CV28 arşiv klasöründe eksik öğe: $src/$req" >&2
      return 1
    fi
  done
  if [[ -e "$manifest" || -e "$provenance" ]]; then
    echo "BİLGİ: CV28 tam manifesti zaten mevcut; üzerine yazılmadı: $manifest"
    return 0
  fi
  local cv_script
  cv_script="$(resolve_helper_script "download_commonvoice_tr.py")" || return 1
  mkdir -p "$out_dir" "$(dirname -- "$manifest")"
  printf '\n==> Common Voice 28.0 TR tam export çalıştırılıyor (QUOTE_NONE + speaker_id)\n'
  python "$cv_script" \
    --source-dir "$src" \
    --output "$out_dir" \
    --manifest "$manifest" \
    --provenance "$provenance" \
    --all --require-speaker-id
}

DATASET_ERRORS=0
download_hf_dataset() {
  local repo="$1" target="$2" include="${3:-}"
  mkdir -p "$target"
  printf '\n==> Veri seti indiriliyor: %s -> %s\n' "$repo" "$target"
  local args=(download "$repo" --repo-type dataset --local-dir "$target" --max-workers 3)
  if [[ -n "$include" ]]; then
    args+=(--include "$include")
  fi
  if ! "$HF" "${args[@]}"; then
    echo "UYARI: Veri seti indirilemedi: $repo" >&2
    DATASET_ERRORS=$((DATASET_ERRORS + 1))
  fi
}

if [[ "$MODE" == "All" || "$MODE" == "Datasets" || "$MODE" == "MLAAD" ]]; then
  if [[ ! -x "$HF" ]]; then
    echo "HATA: Hugging Face CLI bulunamadı: $HF. Önce 'bash setup-linux.sh --mode Setup' çalıştırın." >&2
    exit 1
  fi
  if ! "$HF" auth whoami >/dev/null 2>&1; then
    echo "UYARI: Hugging Face oturumu yok; public veri setleri anonim deneniyor." >&2
  fi
  if [[ "$MODE" != "MLAAD" ]]; then
    if [[ -n "$CV28_ARCHIVE" ]]; then
      if ! export_cv28_archive "$CV28_ARCHIVE"; then
        DATASET_ERRORS=$((DATASET_ERRORS + 1))
      fi
    fi
    if [[ "$SKIP_COMMONVOICE17" -eq 0 ]]; then
      download_hf_dataset 'ysdede/commonvoice_17_tr_fixed' "$DATA_DIR/commonvoice_17_tr_fixed"
    fi
    if [[ "$SKIP_FLEURS" -eq 0 ]]; then
      download_hf_dataset 'google/fleurs' "$DATA_DIR/FLEURS_TR" 'data/tr_tr/**'
    fi
    if [[ "$SKIP_GIRENIT" -eq 0 ]]; then
      download_hf_dataset 'girenit/girenit-tts-tr-synthetic' "$DATA_DIR/girenit-tts-tr-synthetic"
    fi
    if [[ "$SKIP_ANILOSAN" -eq 0 ]]; then
      download_hf_dataset 'Anilosan15/Synthetic_Turkish_TTS_Data' "$RAW_DIR/Synthetic_Turkish_TTS_Data"
    fi
    if [[ "$SKIP_TURNTURK" -eq 0 ]]; then
      download_hf_dataset 'tugrulbayrak/Real-TurnTurk' "$RAW_DIR/Real-TurnTurk"
    fi
  fi
  if [[ "$SKIP_MLAAD" -eq 0 ]]; then
    mlaad_args=(--dest "$DATA_DIR/MLAAD" --limit "$MLAAD_LIMIT")
    if [[ "$MLAAD_FULL" -eq 1 ]]; then
      mlaad_args+=(--full)
    fi
    mkdir -p "$DATA_DIR/MLAAD"
    printf '\n==> MLAAD TR indiriliyor\n'
    if mlaad_script="$(resolve_helper_script "download_mlaad_tr.py")"; then
      if ! python "$mlaad_script" "${mlaad_args[@]}"; then
        echo "UYARI: MLAAD indirmesi tamamlanamadı." >&2
        DATASET_ERRORS=$((DATASET_ERRORS + 1))
      fi
    else
      DATASET_ERRORS=$((DATASET_ERRORS + 1))
    fi
  fi
fi

if [[ "$MODE" == "All" || "$MODE" == "Setup" || "$MODE" == "Check" ]]; then
  printf '\n==> Model mimarileri ve ağırlıklar doğrulanıyor (CPU)\n'
  verify_sha256 "$MODEL_DIR/AASIST.pth" "$AASIST_SHA256"
  verify_sha256 "$MODEL_DIR/AASIST-L.pth" "$AASIST_L_SHA256"
  verify_script="$(resolve_helper_script "verify_models.py")"
  python "$verify_script" --model all --device cpu
fi

if [[ "$DATASET_ERRORS" -gt 0 ]]; then
  echo "UYARI: $DATASET_ERRORS veri seti adımında hata oluştu; aynı komutla yeniden deneyebilirsiniz." >&2
  exit 1
fi

printf '\nİşlem tamamlandı (Mod: %s).\n' "$MODE"
printf 'Sanal ortamı etkinleştir: source "%s/bin/activate"\n' "$ENV_DIR"
printf 'AASIST kaynak kodu: %s\n' "$SOURCE_DIR"
printf 'Model ağırlıkları: %s/AASIST.pth ve %s/AASIST-L.pth\n' "$MODEL_DIR" "$MODEL_DIR"
