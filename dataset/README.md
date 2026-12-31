# Veri setleri

> 🌐 **Dil / Language:** **Türkçe** | [English](README.en.md)

Tek başına klonlanan depoda veri ve manifestler `dataset/` altındadır.
Veriyi ve manifestleri kullanacak betikleri çalıştırmadan önce etkin yolları
`python scripts/project_paths.py data` ve
`python scripts/project_paths.py manifests` ile kontrol edin. Yerel ses
dosyaları ve manifestler Git üzerinden dağıtılmaz.

## Veri kaynakları

| Klasör | Tür | Kullanım | Lisans / Erişim |
|---|---|---|---|
| `commonvoice_28_tr_full/` | Gerçek | Tam Common Voice 28.0 TR dışa aktarımı (**65.270** WAV, 1.704 konuşmacı); **Protokol v5** insan konuşması kaynağı | CC0-1.0 (Mozilla Data Collective; elle indirme, konuşmacı klonlama yasak) |
| `Real-TurnTurk/` *(ham)* | Gerçek | Doğrulanmış 6 konuşmacılı (`p01`–`p06`) doğal Türkçe konuşma; **Protokol v5** ve harici kontrol kaynağı | Sağlayıcı lisans/kullanım koşulları (elle yerleştirme) |
| `commonvoice_27_tr_fixed/` | Gerçek | Tarihsel konuşmacı ayrımlı deneyin insan konuşması kaynağı (64.808 WAV; Protokol v5'te kullanılmaz) | CC0-1.0 (tarihsel Mozilla Common Voice arşivi; elle indirme) |
| `commonvoice_17_tr_fixed/` | Gerçek | Eski akışın insan konuşması kaynağı (`client_id` yok) | CC0-1.0 / Hugging Face (`ysdede/commonvoice_17_tr_fixed`; otomatik, tarihsel) |
| `FLEURS_TR/` | Gerçek | İnsan konuşması ve harici değerlendirme (Protokol v5 eğitim/dev/test dışında) | CC BY 4.0 (`google/fleurs` `tr_tr`; otomatik) |
| `MLAAD/` | Sentetik | TTS üreticileri arası çeşitlilik | Sağlayıcı / araştırma koşulları (`mueller91/MLAAD` `fake/tr`; otomatik, `--limit`/`--full`) |
| `girenit-tts-tr-synthetic/` | Sentetik | Türkçe TTS örnekleri | Sağlayıcı koşulları (`girenit/girenit-tts-tr-synthetic`; otomatik) |
| `Synthetic_Turkish_TTS_Data/` | Sentetik | Parquet tabanlı TTS verisi | Sağlayıcı koşulları (`Anilosan15/Synthetic_Turkish_TTS_Data`; otomatik) |
| `turkic_languages_model/` | Yardımcı ASR | İsteğe bağlı, sahtecilik sınıfı değildir | Sağlayıcı koşulları (opsiyonel Google Drive arşivi) |

Otomatik indirme akışı üç platformda da desteklenir:

```bash
# macOS Apple Silicon
bash setup-macos.sh --mode All --mlaad-limit 20

# Linux x86_64/arm64
bash setup-linux.sh --mode All --mlaad-limit 20
```

```powershell
# Windows 10/11 x64
.\setup-windows.ps1 -Mode All -MlaadLimit 20
```

Manuel kurulumda veri sağlayıcılarından dosyaları ilgili klasörlere
yerleştirin. Lisans, atıf, erişim ve yeniden dağıtım koşullarını ayrıca
inceleyin.

Speaker-disjoint deney için resmi Common Voice arşivini `clips/` ve TSV
metadata dosyalarıyla dışa aktarın:

```bash
python scripts/download_commonvoice_tr.py \
  --source-dir /path/to/cv-corpus-tr \
  --output "$(python scripts/project_paths.py data)/commonvoice_28_tr_full" \
  --all \
  --require-speaker-id
```

### Güncel Protokol v5 ve Common Voice 28.0 TR Tam Export

Protokol v5 (`scripts/prepare_turkish_protocol_v5.py`), tam Common Voice 28.0 TR dışa aktarımı (`commonvoice_28_tr_full`, **65.270** WAV, 1.704 benzersiz konuşmacı, 0 split çakışması) ile `Real-TurnTurk` ve sentetik kaynaklardan (`MLAAD`, `girenit-tts-tr-synthetic`) **4.132 klip** (`train` 2.200, `dev` 626, `test` 1.306) üretir. Tüm kayıtlar 16 kHz mono `PCM_16` RMS-normalize edilir, 2,5–8,0 sn kutularda dengelenir ve `FLEURS_TR` hariç tutulur.

```bash
python scripts/download_commonvoice_tr.py \
  --source-dir "$(python scripts/project_paths.py raw)/commonvoice_28_tr_archive" \
  --output "$(python scripts/project_paths.py data)/commonvoice_28_tr_full" \
  --all \
  --require-speaker-id \
  --provenance "$(python scripts/project_paths.py manifests)/protokol-v5/commonvoice_28_full_provenance.jsonl"
```

### Tarihsel Common Voice 27.0 Türkçe akışı

Common Voice 27.0 çıktıları (`commonvoice_27_tr_fixed`, 64.808 WAV) tarihsel olarak korunur ve CV28/Protokol v5 dosyalarıyla karıştırılmaz. Aşağıdaki komutlar, Common Voice 27 ham arşivi etkin ham veri kökündeki
`commonvoice_27_tr_source/` altına alındığında tarihsel yerel manifesti üretir.

```bash
python scripts/download_commonvoice_tr.py \
  --source-dir "$(python scripts/project_paths.py raw)/commonvoice_27_tr_source" \
  --output "$(python scripts/project_paths.py data)/commonvoice_27_tr_fixed" \
  --all \
  --require-speaker-id

python scripts/create_turkish_manifest.py \
  --root "$(python scripts/project_paths.py data)" \
  --exclude-source commonvoice_17_tr_fixed \
  --group-disjoint \
  --output "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest_commonvoice27.jsonl"

python scripts/validate_manifest.py \
  "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest_commonvoice27.jsonl" \
  --require-speaker-id \
  --group-disjoint
```

Bu arşivden 64.808 kayıt WAV olarak dışa aktarılmıştır. Eski
`commonvoice_17_tr_fixed` kopyası `client_id` içermediği için tarihsel grup ayrımlı
manifestten çıkarılmıştır. Final manifest 76.707 kayıt içerir
ve splitler arasında tanımlı grup kimliği kesişimi yoktur. FLEURS için
gruplama ses örneği kimliğine dayanır. FLEURS dahil tüm kaynaklarda bağımsız
konuşmacı testi yapıldığı iddiası bu manifestle doğrulanamaz.

## Manifest üretimi

```bash
python scripts/create_turkish_manifest.py \
  --root "$(python scripts/project_paths.py data)" \
  --output "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --extract-archives
```

Manifest alanları veri kaynağına göre `path`, `label`, `split` ve varsa
`generator`/metadata alanlarını içerir. Bu projede:

- `label=1`: gerçek insan sesi
- `label=0`: sentetik/yapay ses

Eğitimden önce manifestte `train`, `dev` ve `test` split’lerinin ve iki sınıfın
da bulunduğunu kontrol edin. Görülmemiş üretici deneyi için:

```bash
python scripts/create_turkish_manifest.py \
  --holdout-generator OmniVoice
```

## Kanal ve codec varyantları

Telefon kanalı simülasyonu:

```bash
python scripts/create_phone_channel_manifest.py
```

Gerçek codec varyantları için FFmpeg gerekir:

```bash
python scripts/create_real_codec_manifest.py \
  --input-manifest "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --output-manifest "$(python scripts/project_paths.py manifests)/turkish_opus_manifest.jsonl" \
  --output-dir "$(python scripts/project_paths.py channels)/real_codec_opus" \
  --codec opus
```

Codec scripti encoder bulunamadığında sessizce başka codec’e dönmez; hatayı
gösterir.
