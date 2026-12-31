# Türkçe Ses Sahteciliği Tespiti

> 🌐 **Dil / Language:** **Türkçe** | [English](README.en.md)

[![CI](https://github.com/Sopwit/turkish-audio-antispoofing/actions/workflows/python.yml/badge.svg)](https://github.com/Sopwit/turkish-audio-antispoofing/actions/workflows/python.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Status: TÜBİTAK 2209-A Research](https://img.shields.io/badge/Status-T%C3%9CB%C4%B0TAK%202209--A%20Research-blue)

Türkçe konuşmalarda gerçek insan sesini (`label=1`) yapay/sentetik sesten (`label=0`) ayırmak için AASIST, AASIST-L, RawNet2, RawGAT-ST ve XLS-R tabanlı deneyler içeren TÜBİTAK 2209-A araştırma deposudur.

> **English TL;DR:** Open research codebase for Turkish audio anti-spoofing and speech deepfake detection across clean speech and telephony/VoIP codecs (G.711 μ-law, Opus) using AASIST/AASIST-L, RawNet2, RawGAT-ST, and XLS-R. It provides reproducible protocol builders, metadata shortcut audits, and frozen-dev-threshold channel evaluation without redistributing raw audio or weights. This is an active research repository — read the scientific limitation notice below before interpreting any metrics.

> [!WARNING]
> **KISAYOL UYARISI (`SCI-01` Bilimsel Kısıtı):** Proje araştırma ve geliştirme aşamasındadır; sonuçlar üretim veya çağrı merkezi kullanımı için doğrulanmamıştır. Güncel **Protokol v5** içinde gerçek ve sentetik sınıflar farklı veri kaynaklarından geldiği için kaynak tabanlı kısayol skoru **`source_only = 1.0000`** değerindedir (`format_only = 0.5000`, `duration_only ≈ 0.50`). Aynı kaynak/oturum/cümle havuzundan eşlenik (paired) veya kaynak-dengeli izinli veri eklenip `SCI-01` kapanmadan hiçbir sonuç **genel ses sahteciliği tespiti başarımı** olarak sunulamaz. Ayrıntılı denetim tablosu ve kapanış ölçütleri için [`docs/ROADMAP.md`](docs/ROADMAP.md) dosyasına bakın.

## Deney Hattı (Pipeline)

```mermaid
flowchart LR
    A["Ham Kaynaklar (CV28, Real-TurnTurk, MLAAD, TTS)"] --> B["Protokol v5 (16 kHz RMS, Süre-Dengeli)"]
    B --> C["Metadata Kısayol Denetimi"]
    C --> D["Kanal Varyantları (Clean, G.711, Opus)"]
    D --> E["Modeller (AASIST, RawNet2, RawGAT-ST, XLS-R)"]
    E --> F["Dondurulmuş Dev Eşiği Değerlendirmesi"]
```

## Veri Kaynakları ve Lisans Özeti

| Kaynak | Sınıf | Sağlayıcı | Lisans / Koşul | Edinme |
|---|---|---|---|---|
| `commonvoice_28_tr_full` | Gerçek (`label=1`) | Mozilla Data Collective (Common Voice 28.0 TR) | CC0-1.0 (konuşmacı klonlama ve yeniden dağıtım kısıtları) | Elle indirme → `--cv28-archive` / `-Cv28Archive` |
| `Real-TurnTurk` | Gerçek (`label=1`) | Doğrulanmış 6 konuşmacılı Türkçe konuşma (`p01`–`p06`) | Sağlayıcı lisans ve kullanım koşulları | Elle yerleştirme (Protokol v5 ve kontrol) |
| `FLEURS_TR` | Gerçek (`label=1`, harici) | `google/fleurs` (`tr_tr`, Hugging Face) | CC BY 4.0 | Otomatik (kurulum betikleri; v5 dışı harici kontrol) |
| `MLAAD` | Sentetik (`label=0`) | `mueller91/MLAAD` (`fake/tr`, Hugging Face) | Sağlayıcı / akademik araştırma koşulları | Otomatik (`download_mlaad_tr.py --limit` / `--full`) |
| `girenit-tts-tr-synthetic` | Sentetik (`label=0`) | `girenit/girenit-tts-tr-synthetic` (Hugging Face) | Sağlayıcı lisans koşulları (HF veri kartı) | Otomatik (kurulum betikleri) |
| `Synthetic_Turkish_TTS_Data` | Sentetik (`label=0`) | `Anilosan15/Synthetic_Turkish_TTS_Data` (Hugging Face) | Sağlayıcı lisans koşulları (HF veri kartı) | Otomatik (kurulum betikleri; gelecek protokoller için) |

Ayrıntılı klasör düzeni, tarihsel sürümler (`commonvoice_17_tr_fixed`, `commonvoice_27_tr_fixed`) ve manifest üretimi için [`dataset/README.md`](dataset/README.md) dosyasına bakın.

## Hızlı Başlangıç

Depoyu klonlayıp tüm komutları depo kökünden çalıştırın:

```bash
git clone https://github.com/Sopwit/turkish-audio-antispoofing.git
cd turkish-audio-antispoofing
```

### Veri indirmeden temel kontroller

Python 3.11+ ile temiz klonun yapısını ve bağımlılıksız birim testlerini doğrulayın:

```bash
python3 scripts/check_repository.py
python3 -m unittest discover -s tests
```

FFmpeg veya model bağımlılıkları kurulu değilse ilgili testler atlanır; GitHub Actions ayrıca FFmpeg ve CPU model ortamıyla uçtan uca smoke test çalıştırır.

### 1. Deney ortamını kurun

Yerel veri, manifest, ağırlık ve deney yollarını [`project-layout.json`](project-layout.json) çözümler; tek başına klonlanan depoda veriler `dataset/`, deney çıktıları `experiments/turkish/` altında tutulur. Kurulum betikleri mevcut dosyaları veya veri setlerini silmez.

**macOS Apple Silicon** (Python 3.14 — `setup-macos.sh`, etkileşimli menü veya bayraklarla):

```bash
bash setup-macos.sh
# veya soru sormadan bayraklarla:
bash setup-macos.sh --mode Setup
bash setup-macos.sh --mode All --mlaad-limit 20
bash setup-macos.sh --mode Datasets --cv28-archive /path/to/commonvoice_28_tr_archive
source "$(python3 scripts/project_paths.py runtime)/.venv-aasist-py314/bin/activate"
```

**Windows 10/11 x64** (Python 3.14 — `setup-windows.ps1`, etkileşimli menü veya bayraklarla):

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup-windows.ps1
# veya soru sormadan bayraklarla:
.\setup-windows.ps1 -Mode Setup
.\setup-windows.ps1 -Mode All -MlaadLimit 20
.\setup-windows.ps1 -Mode Datasets -Cv28Archive C:\path\to\commonvoice_28_tr_archive
.\.venv-aasist-win-py314\Scripts\Activate.ps1
```

**Linux x86_64/arm64** (Python 3.11–3.14, CPU/CUDA — `setup-linux.sh`, etkileşimli menü veya bayraklarla):

```bash
bash setup-linux.sh
# veya soru sormadan bayraklarla (CUDA algılanır; zorunlu CPU için --cpu-only):
bash setup-linux.sh --mode Setup
bash setup-linux.sh --mode All --mlaad-limit 20
bash setup-linux.sh --mode Datasets --cv28-archive /path/to/commonvoice_28_tr_archive
# Kurulum sonunda gösterilen sanal ortamı etkinleştirin (örn. source .venv/bin/activate)
```

> **Common Voice 28.0 TR notu:** Resmî arşiv Mozilla Data Collective üzerinden elle indirilir. Üç platform betiğinde de `--cv28-archive` / `-Cv28Archive` verildiğinde `download_commonvoice_tr.py --all --require-speaker-id` komutuyla `commonvoice_28_tr_full` klasörüne dışa aktarılır.

### 2. Veri setlerini hazırlayın ve manifest üretin

Veri sağlayıcılarının lisans koşullarına uyarak dosyaları `python scripts/project_paths.py data` ile gösterilen dizine indirdikten veya yerleştirdikten sonra manifest üretin:

```bash
python scripts/create_turkish_manifest.py --extract-archives
```

Güncel 16 kHz RMS-normalize ve süre-dengeli protokol için `scripts/prepare_turkish_protocol_v5.py` kullanılır. Gerçek kayıtlar `label=1`, sentetik kayıtlar `label=0` olarak işaretlenir.

### 3. Modelleri doğrulayın

Sanal ortamı etkinleştirdikten sonra yerel model mimarilerinin (AASIST, AASIST-L, RawNet2, RawGAT-ST) ileri geçişini veri indirmeden doğrulayın:

```bash
python scripts/verify_models.py --device cpu
```

Apple Silicon için `--device mps`, NVIDIA GPU için `--device cuda` kullanılabilir.

### 4. Türkçe eğitim pipeline’ını çalıştırın

Manifest hazırlama, model doğrulama ve eğitimi tek akışta çalıştırmak için:

```bash
python scripts/run_turkish_pipeline.py \
  --models AASIST \
  --epochs 1 \
  --batch-size 4
```

`--models all` ile `AASIST`, `AASIST-L`, `RawNet2`, `RawGAT-ST` ve `XLSR` kollarını seçebilirsiniz. Sadece manifest ve hazırlık için `--prepare-only`, model kontrolünü atlamak için `--skip-verify` eklenebilir.

```text
--device auto|cpu|cuda|mps
--phone-channel
--holdout-generator OmniVoice
--prepare-only
--skip-verify
--run-dir <yeni-cikti-dizini>
```

## Veri ve Deney Akışları

Protokol v5 ayrıntıları, metadata kısayol tabloları ve açık bilimsel işler [`docs/ROADMAP.md`](docs/ROADMAP.md) dosyasındadır. Tüm komut seçenekleri için [`scripts/README.md`](scripts/README.md) dosyasına bakın.

```bash
# Telefon kanalı simülasyonu ve gerçek codec varyantı (FFmpeg gerekir)
python scripts/create_phone_channel_manifest.py
python scripts/create_real_codec_manifest.py \
  --input-manifest "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --output-manifest "$(python scripts/project_paths.py manifests)/turkish_opus_manifest.jsonl" \
  --output-dir "$(python scripts/project_paths.py channels)/real_codec_opus" \
  --codec opus

# MLAAD Türkçe örneklemi (--limit ile kısmi, --full ile tam)
python scripts/download_mlaad_tr.py --list
python scripts/download_mlaad_tr.py --model bark --limit 20
python scripts/download_mlaad_tr.py --full

# XLS-R ince ayarı
python scripts/train_xlsr_turkish.py \
  --manifest "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --epochs 3
```

## Dizin Yapısı

```text
.
├── aasist-source/       # Temel model mimarileri ve yapılandırma dosyaları
├── dataset/             # Tek başına klonlama için varsayılan veri yolu ve rehber
├── docs/                # Bilimsel yol haritası (ROADMAP.md)
├── experiments/         # Deney çıktıları rehberi ve varsayılan koşu yolu
├── scripts/             # Veri, protokol, eğitim, denetim ve doğrulama betikleri
├── setup-linux.sh       # Linux x86_64/arm64 kurulum giriş betiği
├── setup-macos.sh       # macOS Apple Silicon kurulum giriş betiği
├── setup-windows.ps1    # Windows 10/11 x64 kurulum giriş betiği
├── CITATION.cff         # Makine tarafından okunabilir atıf kaydı
└── Makefile             # Repo kalite kontrol komutları
```

## Etik ve Veri Kullanım İlkeleri

- **Yalnızca savunma amaçlı araştırma:** Bu depo ses sahteciliği ve sentetik konuşma tespitini araştırmak amacıyla geliştirilmiştir; izinsiz ses taklidi veya yanıltıcı içerik üretimi için tasarlanmamıştır.
- **Konuşmacı hakları ve Common Voice uyumu:** Common Voice kullanım koşulları ve araştırma etiği gereği konuşmacı sesleri izinsiz klonlanmaz, taklit edilmez veya kimlik tespiti amacıyla kullanılmaz.
- **Ham veri ve ağırlık dağıtımı yapılmaz:** Ses kayıtları, manifestler, model ağırlıkları, checkpoint dosyaları ve kişisel/başvuru belgeleri Git deposunda saklanmaz ve yeniden dağıtılmaz; kullanıcılar her kaynağı kendi sağlayıcı lisans koşulları altında edinir.

## Lisans ve Sınırlar

Kök [`LICENSE`](LICENSE) dosyası MIT lisansını taşır; üçüncü taraf bileşenlerin telif ve lisans bildirimleri [`NOTICE`](NOTICE) ve [`aasist-source/NOTICE`](aasist-source/NOTICE) dosyalarında korunur (eski ASVspoof akışındaki t-DCF uygulamasının lisansı CC BY-NC-SA 4.0'dır).

- Bu proje ASVspoof veri setlerini kullanmaz; `aasist-source/main.py` yerine `scripts/train_turkish.py` veya `scripts/run_turkish_pipeline.py` kullanılmalıdır.
- RawNet2 ve RawGAT-ST için Türkçe hazır ağırlık yoktur; Türkçe manifest ile yeniden eğitim gerekir.
- `AASIST.pth` ve `AASIST-L.pth` kurulum betikleriyle indirilen başlangıç ağırlıklarıdır ve Türkçe performans garantisi vermez.

## Repo Kontrolleri

```bash
make check
make compile
make test
```

## Atıf (Citation)

Bu depoyu araştırmanızda kullanırsanız [`CITATION.cff`](CITATION.cff) kaydına ek olarak aşağıdaki temel model makalelerine atıf yapın:

```bibtex
@software{turkish_audio_antispoofing,
  title  = {Türkçe Konuşmalarda Yapay Olarak Üretilmiş Seslerin Derin Öğrenme ile Tespiti},
  author = {Sopwit and {Turkish Audio Anti-Spoofing Contributors}},
  year   = {2026},
  url    = {https://github.com/Sopwit/turkish-audio-antispoofing},
  note   = {TÜBİTAK 2209-A araştırma deposu; bkz. CITATION.cff}
}

@inproceedings{jung2022aasist,
  title     = {AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks},
  author    = {Jung, Jee-weon and Heo, Hee-Soo and Tak, Hemlata and Shim, Hye-jin and Chung, Joon Son and Lee, Bong-Jin and Yu, Ha-Jin and Evans, Nicholas},
  booktitle = {Proc. ICASSP},
  year      = {2022}
}

@inproceedings{tak2021rawnet2,
  title     = {End-to-End anti-spoofing with RawNet2},
  author    = {Tak, Hemlata and Patino, Jose and Todisco, Massimiliano and Nautsch, Andreas and Evans, Nicholas and Larcher, Anthony},
  booktitle = {Proc. ICASSP},
  pages     = {6369--6373},
  year      = {2021}
}

@inproceedings{tak2021rawgatst,
  title     = {End-to-end spectro-temporal graph attention networks for speaker verification anti-spoofing and speech deepfake detection},
  author    = {Tak, Hemlata and Jung, Jee-weon and Patino, Jose and Kamble, Madhu and Todisco, Massimiliano and Evans, Nicholas},
  booktitle = {Proc. ASVspoof Challenge},
  pages     = {1--8},
  year      = {2021}
}
```

## Belgeler

- [Bilimsel Yol Haritası (`SCI-01`–`SCI-04`)](docs/ROADMAP.md)
- [Script Kataloğu](scripts/README.md)
- [Veri Setleri ve Lisanslar](dataset/README.md)
- [Deney Çıktıları](experiments/README.md)
- [Katkı Rehberi](CONTRIBUTING.md)
- [Güvenlik Politikası](SECURITY.md)
