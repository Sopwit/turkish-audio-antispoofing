#!/usr/bin/env bash
# TÜBİTAK 2209-A / macOS Apple Silicon / Python 3.14
# Depo kökünden çalıştır: bash setup-macos.sh
# Tek dosya kullanımı: TUBITAK_ROOT=/path/to/Tubitak bash /path/to/installer.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DEFAULT_ROOT="$(dirname -- "$SCRIPT_DIR")"
if [[ -f "$DEFAULT_ROOT/setup-macos.sh" ]]; then
  ROOT="${TUBITAK_ROOT:-$DEFAULT_ROOT}"
else
  ROOT="${TUBITAK_ROOT:?Bağımsız kurulum için TUBITAK_ROOT proje klasörünü belirtmeli}"
fi
SOURCE_DIR="$ROOT/aasist-source"
AASIST_COMMIT="a04c9863f63d44471dde8a6abcb3b082b07cd1d1"

MODE=""
MLAAD_LIMIT=20
MLAAD_FULL=0
INCLUDE_ASR=0
SKIP_COMMONVOICE17=0
SKIP_FLEURS=0
SKIP_GIRENIT=0
SKIP_ANILOSAN=0
SKIP_TURNTURK=0
SKIP_MLAAD=0
CV28_ARCHIVE=""
INTERACTIVE=""
NON_INTERACTIVE=0

usage() {
  cat <<'EOF'
Kullanım: bash setup-macos.sh [seçenekler]

Modlar:
  --mode Setup|Datasets|MLAAD|All|Check   Çalıştırılacak adım (etkileşimli olmayan varsayılan: Setup)
  --interactive                           Seçim menüsünü zorla aç
  --non-interactive                       Hiç soru sormadan çalıştır

Veri seçenekleri:
  --cv28-archive <klasör>   Resmî Common Voice 28.0 TR arşiv klasörünü (clips/, train.tsv, dev.tsv, test.tsv)
                            commonvoice_28_tr_full olarak dışa aktarır (QUOTE_NONE + speaker_id doğrulamalı)
  --mlaad-limit <N>         MLAAD her Türkçe TTS klasöründen en fazla N dosya (varsayılan: 20)
  --mlaad-full              Tüm Türkçe MLAAD dosyalarını indir (büyük/yavaş)
  --include-asr             Opsiyonel TurkicASR arşivini indir (Google Drive, SHA-256 sabit değil)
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
    --include-asr) INCLUDE_ASR=1; HAS_EXPLICIT_FLAGS=1; HAS_DATASET_FLAGS=1; shift ;;
    --skip-commonvoice) SKIP_COMMONVOICE17=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-fleurs) SKIP_FLEURS=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-girenit) SKIP_GIRENIT=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-anilosan) SKIP_ANILOSAN=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-turnturk) SKIP_TURNTURK=1; HAS_EXPLICIT_FLAGS=1; shift ;;
    --skip-mlaad) SKIP_MLAAD=1; HAS_EXPLICIT_FLAGS=1; shift ;;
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

if [[ "$NON_INTERACTIVE" -eq 0 && ( "$INTERACTIVE" == "1" || ( "$HAS_EXPLICIT_FLAGS" -eq 0 && -t 0 ) ) ]]; then
  printf '\n============================================\n'
  printf ' TÜBİTAK 2209-A | macOS KURULUM SEÇİMİ\n'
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
    if prompt_yes_no 'Opsiyonel TurkicASR (Google Drive, SHA-256 sabit değil) indirilsin mi? [e/H]' 'n'; then
      INCLUDE_ASR=1
    else
      INCLUDE_ASR=0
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

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo 'HATA: Bu betik yalnızca macOS için hazırlanmıştır.' >&2
  exit 1
fi
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "HATA: Bu kurulum betiği Apple Silicon (arm64) Mac içindir; algılanan mimari: $ARCH." >&2
  echo "Intel Mac'ler desteklenmemektedir (/opt/homebrew ve PyTorch Apple Silicon/MPS gerektirir)." >&2
  exit 1
fi
if ! command -v brew >/dev/null 2>&1; then
  if [[ -x "/opt/homebrew/bin/brew" ]]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
  fi
fi
if ! command -v brew >/dev/null 2>&1; then
  echo 'HATA: Homebrew bulunamadı (https://brew.sh). Kurduktan sonra /opt/homebrew/bin PATH içinde olmalıdır.' >&2
  exit 1
fi

printf '\n==> Mod: %s | Konum: %s\n' "$MODE" "$ROOT"

PY314=""
if [[ -x "$(brew --prefix python@3.14 2>/dev/null || true)/bin/python3.14" ]]; then
  PY314="$(brew --prefix python@3.14)/bin/python3.14"
fi

if [[ "$MODE" == "All" || "$MODE" == "Setup" ]]; then
  printf '\n==> Python 3.14, FFmpeg, libsndfile ve Git kuruluyor/kontrol ediliyor\n'
  brew install python@3.14 ffmpeg libsndfile git
  PY314="$(brew --prefix python@3.14)/bin/python3.14"
  if [[ ! -x "$PY314" ]]; then
    echo "HATA: Python 3.14 yürütücüsü bulunamadı: $PY314" >&2
    exit 1
  fi
  "$PY314" --version
elif [[ -z "$PY314" ]]; then
  echo "HATA: Python 3.14 bulunamadı. Önce 'bash setup-macos.sh --mode Setup' çalıştırın." >&2
  exit 1
fi

RUNTIME_DIR="$ROOT"
DATA_DIR="$ROOT/dataset"
RAW_DIR="$DATA_DIR"
MANIFEST_DIR="$DATA_DIR"
MODEL_DIR="$SOURCE_DIR/models/weights"
RUN_DIR="$ROOT/experiments/turkish"
if [[ -f "$ROOT/project-layout.json" && -f "$ROOT/scripts/project_paths.py" ]]; then
  RUNTIME_DIR="$("$PY314" "$ROOT/scripts/project_paths.py" runtime)"
  DATA_DIR="$("$PY314" "$ROOT/scripts/project_paths.py" data)"
  RAW_DIR="$("$PY314" "$ROOT/scripts/project_paths.py" raw)"
  MANIFEST_DIR="$("$PY314" "$ROOT/scripts/project_paths.py" manifests)"
  MODEL_DIR="$("$PY314" "$ROOT/scripts/project_paths.py" weights)"
  RUN_DIR="$("$PY314" "$ROOT/scripts/project_paths.py" runs)"
fi
ENV_DIR="$RUNTIME_DIR/.venv-aasist-py314"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$RUNTIME_DIR/.cache/pip}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$RUNTIME_DIR/_hf_cache/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$RUNTIME_DIR/_hf_cache/xet}"
export HF_ASSETS_CACHE="${HF_ASSETS_CACHE:-$RUNTIME_DIR/_hf_cache/assets}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$RUNTIME_DIR/_hf_cache/datasets}"
mkdir -p "$ROOT" "$RUNTIME_DIR" "$DATA_DIR" "$RAW_DIR" "$MANIFEST_DIR" "$RUN_DIR"

ensure_venv() {
  if [[ ! -e "$ENV_DIR/pyvenv.cfg" ]]; then
    if [[ "$MODE" != "All" && "$MODE" != "Setup" ]]; then
      echo "HATA: Sanal ortam bulunamadı: $ENV_DIR. Önce 'bash setup-macos.sh --mode Setup' çalıştırın." >&2
      exit 1
    fi
    if [[ -e "$ENV_DIR" ]]; then
      echo "HATA: $ENV_DIR klasörü var fakat sanal ortam değil; otomatik silinmeyecek." >&2
      exit 1
    fi
    printf '\n==> Yeni Python 3.14 sanal ortamı oluşturuluyor\n'
    "$PY314" -m venv "$ENV_DIR"
  else
    if [[ ! -x "$ENV_DIR/bin/python" ]]; then
      echo "HATA: Var olan sanal ortamın Python yürütücüsü çalışmıyor: $ENV_DIR/bin/python" >&2
      echo "Ortam silinmedi. Taşınmış veya bozulmuş olabilir; yeniden adlandırıp kurulumu tekrar çalıştırın." >&2
      exit 1
    fi
    if ! "$ENV_DIR/bin/python" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 14))'; then
      echo "HATA: Var olan sanal ortam Python 3.14 ile çalışmıyor: $ENV_DIR" >&2
      echo "Ortam silinmedi. Yeniden adlandırıp kurulumu tekrar çalıştırın." >&2
      exit 1
    fi
    printf '\n==> Var olan Python 3.14 sanal ortamı kullanılacak\n'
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
if sys.version_info[:2] != (3, 14):
    raise SystemExit(f"Sanal ortam Python 3.14 değil: {sys.version}")
print('Etkin Python:', sys.version.split()[0])
PY
  HF="$ENV_DIR/bin/hf"
}

verify_sha256() {
  local file="$1" expected="$2" actual
  if [[ ! -f "$file" ]]; then
    echo "HATA: Doğrulanacak dosya bulunamadı: $file" >&2
    return 1
  fi
  actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    echo "HATA: SHA-256 doğrulaması başarısız: $file" >&2
    echo "Beklenen: $expected" >&2
    echo "Bulunan : $actual" >&2
    return 1
  fi
  echo "SHA-256 OK: $(basename "$file")"
}

ensure_venv

if [[ "$MODE" == "All" || "$MODE" == "Setup" ]]; then
  python -m pip install --upgrade pip setuptools wheel

  printf '\n==> PyTorch ve TorchAudio yükleniyor (Python 3.14 destekli sürümler)\n'
  python -m pip install 'torch>=2.11' 'torchaudio>=2.11'

  printf '\n==> Ses işleme, veri analizi ve araştırma kütüphaneleri yükleniyor\n'
  python -m pip install \
    numpy scipy soundfile librosa soxr \
    scikit-learn pandas pyarrow datasets 'huggingface_hub>=0.34' \
    matplotlib tqdm pyyaml tensorboard \
    transformers accelerate evaluate gdown

  # Resmî AASIST eğitim kodu SWA için bu eski paketi kullanır.
  # Python 3.14'te desteği garanti olmadığından isteğe bağlıdır;
  # başarısız olsa bile modelin çıkarım/test kurulumu tamamlanır.
  printf '\n==> İsteğe bağlı AASIST eğitim yardımcısı: torchcontrib\n'
  if ! python -m pip install torchcontrib; then
    echo 'UYARI: torchcontrib kurulamadı; Mac üzerinde model testi yapılabilir, eğitim için ortam uyarlaması gerekecek.' >&2
  fi

  printf '\n==> AASIST resmî kaynak kodu\n'
  if [[ -f "$SOURCE_DIR/main.py" ]]; then
    echo "Mevcut AASIST kaynak kodu korunuyor: $SOURCE_DIR"
  elif [[ -d "$SOURCE_DIR/.git" ]]; then
    echo "HATA: $SOURCE_DIR içinde .git klasörü var ancak main.py bulunamadı (yarım kalmış veya bozuk kurulum olabilir)." >&2
    echo "Klasör otomatik silinmedi. $SOURCE_DIR klasörünü inceleyip yeniden adlandırın veya kaldırın, ardından kurulumu tekrar çalıştırın." >&2
    exit 1
  elif [[ -e "$SOURCE_DIR" ]]; then
    echo "HATA: $SOURCE_DIR mevcut ancak Git deposu değil. Klasörü silmeden kontrol edin." >&2
    exit 1
  else
    STAGE_SOURCE_DIR="$(mktemp -d "$(dirname -- "$SOURCE_DIR")/.aasist-source.tmp.XXXXXX")"
    git init "$STAGE_SOURCE_DIR"
    git -C "$STAGE_SOURCE_DIR" remote add origin https://github.com/clovaai/aasist.git
    git -C "$STAGE_SOURCE_DIR" fetch --depth 1 origin "$AASIST_COMMIT"
    git -C "$STAGE_SOURCE_DIR" checkout --detach FETCH_HEAD
    if [[ ! -f "$STAGE_SOURCE_DIR/main.py" ]]; then
      echo "HATA: İndirilen AASIST kaynak kodunda main.py bulunamadı: $STAGE_SOURCE_DIR" >&2
      exit 1
    fi
    mv "$STAGE_SOURCE_DIR" "$SOURCE_DIR"
    STAGE_SOURCE_DIR=""
  fi

  mkdir -p "$MODEL_DIR"
  printf '\n==> Önceden eğitilmiş AASIST model ağırlığı indiriliyor\n'
  AASIST_SHA256="51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0"
  AASIST_L_SHA256="814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a"
  if [[ ! -s "$MODEL_DIR/AASIST.pth" ]]; then
    if [[ ! -x "$HF" ]]; then
      echo "HATA: Hugging Face CLI (hf) yürütücüsü bulunamadı: $HF" >&2
      exit 1
    fi
    STAGE_WEIGHTS_DIR="$(mktemp -d "$MODEL_DIR/.weights.tmp.XXXXXX")"
    "$HF" download SpeechAntiSpoofingBenchmarks/AASIST AASIST.pth --local-dir "$STAGE_WEIGHTS_DIR"
    if ! verify_sha256 "$STAGE_WEIGHTS_DIR/AASIST.pth" "$AASIST_SHA256"; then
      rm -rf -- "$STAGE_WEIGHTS_DIR"
      STAGE_WEIGHTS_DIR=""
      exit 1
    fi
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
    if ! verify_sha256 "$STAGE_WEIGHTS_DIR/AASIST-L.pth" "$AASIST_L_SHA256"; then
      rm -rf -- "$STAGE_WEIGHTS_DIR"
      STAGE_WEIGHTS_DIR=""
      exit 1
    fi
    mv "$STAGE_WEIGHTS_DIR/AASIST-L.pth" "$MODEL_DIR/AASIST-L.pth"
    rm -rf -- "$STAGE_WEIGHTS_DIR"
    STAGE_WEIGHTS_DIR=""
  else
    verify_sha256 "$MODEL_DIR/AASIST-L.pth" "$AASIST_L_SHA256"
  fi
fi

resolve_helper_script() {
  local name="$1"
  if [[ -f "$SCRIPT_DIR/$name" ]]; then
    printf '%s\n' "$SCRIPT_DIR/$name"
  elif [[ -f "$ROOT/scripts/$name" ]]; then
    printf '%s\n' "$ROOT/scripts/$name"
  else
    echo "HATA: Yardımcı betik bulunamadı: $name ($SCRIPT_DIR veya $ROOT/scripts)" >&2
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
    echo "HATA: Hugging Face CLI bulunamadı: $HF. Önce 'bash setup-macos.sh --mode Setup' çalıştırın." >&2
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
    if [[ "$INCLUDE_ASR" -eq 1 ]]; then
      ASR_DIR="$RAW_DIR/turkic_languages_model"
      mkdir -p "$ASR_DIR"
      ASR_ZIP="$ASR_DIR/turkic_languages_model.zip"
      if [[ ! -s "$ASR_ZIP" ]]; then
        echo "UYARI: TurkicASR Google Drive arşivinin sabit SHA-256 değeri tanımlı değil; ZIP bütünlüğü kontrol edilir." >&2
        if python -m gdown '1GtK-OrH3ZRYz2Zc8vf-xndp7R9dic4rV' --continue --output "$ASR_ZIP"; then
          python -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); bad = z.testzip(); z.close(); sys.exit(0 if bad is None else f"Bozuk ZIP: {bad}")' "$ASR_ZIP" || echo "UYARI: TurkicASR ZIP bütünlük kontrolü başarısız." >&2
        else
          echo "UYARI: TurkicASR indirmesi başarısız; devam ediliyor." >&2
        fi
      fi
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
  printf '\n==> Kütüphaneler, checkpoint ve CPU çıkarım testi\n'
  AASIST_ROOT="$ROOT" AASIST_WEIGHTS="$MODEL_DIR" python - <<'PY'
import importlib, json, os, sys
from pathlib import Path
root = Path(os.environ['AASIST_ROOT'])
for name in ('torch', 'torchaudio', 'numpy', 'scipy', 'soundfile', 'librosa',
             'sklearn', 'pandas', 'pyarrow', 'datasets', 'huggingface_hub',
             'matplotlib', 'transformers', 'accelerate', 'tensorboard'):
    importlib.import_module(name)
import torch
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__)
print('TorchAudio:', importlib.import_module('torchaudio').__version__)
print('MPS algılandı:', torch.backends.mps.is_available())
sys.path.insert(0, str(root / 'aasist-source'))
from models.AASIST import Model
for model_name in ('AASIST', 'AASIST-L'):
    model_config = json.loads(
        (root / 'aasist-source' / 'config' / f'{model_name}.conf').read_text(encoding='utf-8')
    )
    model = Model(model_config['model_config'])
    weights = Path(os.environ['AASIST_WEIGHTS']) / f'{model_name}.pth'
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.inference_mode():
        _, logits = model(torch.zeros(1, 64600, dtype=torch.float32))
    if tuple(logits.shape) != (1, 2):
        raise SystemExit(f'{model_name}: beklenmeyen boyut {tuple(logits.shape)}')
    print(f'{model_name} modeli ve ağırlığı: OK; çıktı boyutu: {tuple(logits.shape)}')
print('BAŞARILI: AASIST çıkarım testi tamamlandı (CPU).')
PY

  printf '\n==> FFmpeg sürümü\n'
  ffmpeg -version | sed -n '1p'
fi

if [[ "$DATASET_ERRORS" -gt 0 ]]; then
  echo "UYARI: $DATASET_ERRORS veri seti adımında hata oluştu; aynı komutla yeniden deneyebilirsiniz." >&2
  exit 1
fi

printf '\nİşlem tamamlandı (Mod: %s).\n' "$MODE"
printf 'Sanal ortamı etkinleştir: source "%s/bin/activate"\n' "$ENV_DIR"
printf 'AASIST kaynak kodu: %s\n' "$SOURCE_DIR"
printf 'Model ağırlıkları: %s/AASIST.pth ve %s/AASIST-L.pth\n' "$MODEL_DIR" "$MODEL_DIR"
printf 'NOT: Bu doğrulama CPU içindir; Türkçe eğitimde --device auto|cpu|mps|cuda kullanabilirsiniz.\n'
