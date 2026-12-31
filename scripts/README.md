# Script kataloğu

> 🌐 **Dil / Language:** **Türkçe** | [English](README.en.md)

Tüm komutlar depo kökünden çalıştırılır. Python scriptleri için kurulumdan
sonra sanal ortamı etkinleştirin. Scriptler veri setlerini, model ağırlıklarını
ve deney çıktısını Git’e eklemez.

## Kurulum

| Script | Platform | Görev |
|---|---|---|
| [`../setup-macos.sh`](../setup-macos.sh) | macOS Apple Silicon | Etkileşimli menü veya bayraklarla macOS ortam ve veri kurulumu (Python 3.14) |
| [`../setup-windows.ps1`](../setup-windows.ps1) | Windows 10/11 x64 | Etkileşimli menü veya bayraklarla Windows ortam ve veri kurulumu (Python 3.14) |
| [`../setup-linux.sh`](../setup-linux.sh) | Linux x86_64/arm64 | Etkileşimli menü veya bayraklarla doğrudan Linux ortam, CPU/CUDA PyTorch ve veri kurulumu (Python 3.11–3.14) |
| [`install-macos.sh`](install-macos.sh) | macOS | Ayrıntılı Python, bağımlılık ve ağırlık kurulumu |
| [`install-windows.ps1`](install-windows.ps1) | Windows | Ayrıntılı kurulum ve veri seçenekleri |
| [`check_repository.py`](check_repository.py) | Tüm platformlar | Repo ve manifest kalite kontrolü |
| [`validate_manifest.py`](validate_manifest.py) | Tüm platformlar | Split, speaker leakage ve sınıf dengesi kontrolü |
| [`project_paths.py`](project_paths.py) | Tüm platformlar | Ayrık çalışma alanı ve tek başına klon için veri, manifest, ağırlık ve koşu yollarını çözümler |

```bash
python3 scripts/check_repository.py
```

## Veri hazırlama

| Script | Görev |
|---|---|
| [`create_turkish_manifest.py`](create_turkish_manifest.py) | Veri klasörlerinden Türkçe JSONL manifest üretir |
| [`download_commonvoice_tr.py`](download_commonvoice_tr.py) | Common Voice TR kayıtlarını WAV olarak dışa aktarır |
| [`download_mlaad_tr.py`](download_mlaad_tr.py) | MLAAD Türkçe klasörlerini sınırlı veya tam indirir |
| [`create_phone_channel_manifest.py`](create_phone_channel_manifest.py) | 8 kHz/G.711 telefon kanalı simülasyonu üretir |
| [`create_real_codec_manifest.py`](create_real_codec_manifest.py) | FFmpeg ile GSM/AMR-NB/Opus varyantı üretir |
| [`prepare_real_turnturk.py`](prepare_real_turnturk.py) | Real-TurnTurk kayıtlarından yalnızca gerçek konuşma içeren harici değerlendirme manifesti üretir |
| [`prepare_turkish_benchmark.py`](prepare_turkish_benchmark.py) | Dengeli ve süre-eşleştirilmiş Türkçe telefon kanalı benchmark v1 manifestini üretir (tarihsel) |
| [`prepare_turkish_protocol_v2.py`](prepare_turkish_protocol_v2.py) | Doğrulanmış konuşmacı metadata'lı sürüm 2 envanter ve geliştirme manifestlerini üretir (tarihsel) |
| [`audit_metadata_shortcut.py`](audit_metadata_shortcut.py) | Manifestlerde `source`, süre ve dosya formatı metadata kısayollarını denetler (P0 bilimsel kontrol) |
| [`audit_protocol_metadata.py`](audit_protocol_metadata.py) | Tek manifestli protokollerde (v2/v3/v4/v5) `train->dev`/`train->test` metadata kısayollarını tekrarlanabilir biçimde raporlar |
| [`prepare_turkish_protocol_v3.py`](prepare_turkish_protocol_v3.py) | CV27 + Real-TurnTurk + sentetik kaynaklardan 16 kHz RMS-normalize, süre-dengeli protokol v3 manifesti üretir |
| [`prepare_turkish_protocol_v4.py`](prepare_turkish_protocol_v4.py) | CV28 + Real-TurnTurk + sentetik kaynaklardan 16 kHz RMS-normalize, süre-dengeli protokol v4 manifesti üretir (tarihsel; 64.555 CV28 export'u) |
| [`prepare_turkish_protocol_v5.py`](prepare_turkish_protocol_v5.py) | Tam CV28 export'u (`commonvoice_28_tr_full`, 65.270) + Real-TurnTurk + sentetik kaynaklardan 16 kHz RMS-normalize, süre-dengeli protokol v5 manifesti üretir |
| [`protocol_core.py`](protocol_core.py) | Protokol v6 için sinyal işleme (VAD, konfor gürültüsü, 7,2 kHz LPF, RMS), konuşmacı yeniden bölütleme, tabakalı örnekleme ve denetim yardımcıları |
| [`prepare_turkish_protocol_v6.py`](prepare_turkish_protocol_v6.py) | `scripts/config/protocol-v6.json` ile kısayola dayanıklı, konuşmacı çeşitlendirilmiş Protokol v6 manifestlerini üretir (CV28 yeniden bölütleme + `Synthetic_Turkish_TTS_Data`, harici `Real-TurnTurk`/`FLEURS_TR`) |

Önerilen sıra:

```bash
python scripts/create_turkish_manifest.py --root "$(python scripts/project_paths.py data)" --extract-archives
python scripts/validate_manifest.py "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl"
python scripts/create_phone_channel_manifest.py
```

`create_turkish_manifest.py` seçenekleri:

```text
--root PATH
--output PATH
--extract-archives
--holdout-generator NAME
--group-disjoint
--exclude-source SOURCE
```

Tarihsel grup ayrımı için kaynak metadata ile manifest üretin. Kişi düzeyi doğrulama için yeni şemanın `speaker_roles` alanı gerekir.

```bash
python scripts/create_turkish_manifest.py \
  --group-disjoint \
  --output "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl"
python scripts/validate_manifest.py \
  "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl" \
  --require-speaker-id \
  --group-disjoint
```

Eski Common Voice 17 kopyası `client_id` içermediğinden bu grup ayrımından çıkarılabilir.

```bash
python scripts/create_turkish_manifest.py \
  --group-disjoint \
  --exclude-source commonvoice_17_tr_fixed \
  --output "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl"
```

Tam veri için Common Voice’in `client_id` içeren kaynağını Mozilla Data
Collective’den indirip metadata ile yeniden dışa aktarın. `client_id` yoksa
dosya adına veya akustik benzerliğe dayalı sahte speaker ID üretmeyin.
Mevcut metadata’lı alt kümenin doğrulama sonucu yaklaşık 11.899 kayıt ve
split’ler arası sıfır speaker overlap’tir.

Common Voice ve MLAAD örnekleri:

```bash
python scripts/download_commonvoice_tr.py --limit 1000
python scripts/download_commonvoice_tr.py --all
python scripts/download_mlaad_tr.py --list
python scripts/download_mlaad_tr.py --model bark --limit 20
python scripts/download_mlaad_tr.py --limit 20
python scripts/download_mlaad_tr.py --full
```

`download_mlaad_tr.py` içinde `--limit N` (varsayılan `20`) her Türkçe TTS
klasöründen indirilecek en fazla dosya sayısını belirler; `--full` (ve geriye
dönük uyumlu `--all`) seçilen veya tüm Türkçe klasörlerdeki bütün dosyaları
indirir.

Speaker-disjoint Common Voice için Mozilla Data Collective’den indirilen resmi
arşivi kullanın. Arşivde `clips/`, `train.tsv`, `dev.tsv` ve `test.tsv`
bulunmalıdır:

```bash
python scripts/download_commonvoice_tr.py \
  --source-dir /path/to/cv-corpus-tr \
  --output "$(python scripts/project_paths.py data)/commonvoice_28_tr_full" \
  --all \
  --require-speaker-id
python scripts/create_turkish_manifest.py \
  --group-disjoint \
  --output "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl"
python scripts/validate_manifest.py \
  "$(python scripts/project_paths.py manifests)/turkish_speaker_disjoint_manifest.jsonl" \
  --require-speaker-id \
  --group-disjoint
```

Resmi arşiv `client_id` bilgisini korur ve exporter bunu `speaker_id` olarak
manifest’e taşır. Mevcut `ysdede/commonvoice_17_tr_fixed` HF kopyası bu
alanı içermediği için `--require-speaker-id` ile bilinçli olarak reddedilir.

Tam MLAAD indirmesi büyük olabilir. Hugging Face kimlik doğrulaması
gerekiyorsa token’ı script içine yazmadan `hf auth login` kullanın.
`gdown`, yalnızca `-IncludeASR` ile istenen opsiyonel TurkicASR arşivi için
kurulur; ana Türkçe sahtecilik akışı için gerekli değildir.

## Eğitim ve doğrulama

| Script | Görev |
|---|---|
| [`run_turkish_pipeline.py`](run_turkish_pipeline.py) | Manifest, doğrulama ve eğitim akışını birleştirir |
| [`train_turkish.py`](train_turkish.py) | Tek bir Türkçe modelini eğitir |
| [`aasist_protocol.py`](aasist_protocol.py) | Sürümlü AASIST-L deney ayarlarını, başlangıç ağırlığı SHA-256 doğrulamasını ve eşlenik kanal eğitim görünümlerini yönetir |
| [`evaluate_turkish_channels.py`](evaluate_turkish_channels.py) | Sabit checkpoint'i dev üzerinde eşik kilitleyerek (`--freeze`) temiz, G.711 ve Opus test kanallarında (`--lock`) değerlendirir |
| [`metrics.py`](metrics.py) | EER, ROC-AUC, F1 ve sınıflandırma metriklerini hesaplar |
| [`reproducibility.py`](reproducibility.py) | Göreli yol, `run_summary.json` ve deterministik gzip (`mtime=0`) yardımcıları |
| [`aggregate_multiseed.py`](aggregate_multiseed.py) | Çoklu tohumlu değerlendirme JSON'larından `mean`, `std` ve %95 güven aralığı üretir |
| [`rawboost.py`](rawboost.py) | Saf NumPy/SciPy RawBoost (algoritma 1–5) ve telefon kanalı dalga formu artırımları (G.711 μ-law/A-law, bant geçiren, paket kaybı) |
| [`stats_eval.py`](stats_eval.py) | Kesin McNemar anlamlılık testi ve tabakalı küme bootstrap istatistiksel değerlendirme yardımcıları |
| [`compare_runs.py`](compare_runs.py) | Değerlendirme koşuları arasında senkronize Markdown, CSV ve JSON karşılaştırma karneleri üretir |
| [`predict.py`](predict.py) | Tekil ses dosyası için kayan pencereli Türkçe sahtecilik tespiti ve HTML/JSON rapor üreten çıkarım CLI'ı (TÜBİTAK 2209-A jüri demosu) |
| [`train_xlsr_turkish.py`](train_xlsr_turkish.py) | XLS-R ince ayarı yapar |
| [`verify_models.py`](verify_models.py) | Yerel model ileri geçişini doğrular |
| [`streaming_audio.py`](streaming_audio.py) | Tek kanallı 16 kHz PCM akış pencereleme ve PyTorch puanlama modülü; `predict.py` tekil dosya çıkarımı ve birim testlerinde kullanılır (eğitim akışına bağlı değildir) |

Pipeline:

```bash
python scripts/run_turkish_pipeline.py \
  --models AASIST \
  --extract-archives \
  --epochs 1 \
  --batch-size 4 \
  --device auto
```

Pipeline modelleri: `AASIST`, `AASIST-L`, `RawNet2`, `RawGAT-ST`, `XLSR`
ve `all`. Yararlı seçenekler:

```text
--manifest PATH
--phone-channel
--holdout-generator NAME
--prepare-only
--skip-verify
--device auto|cpu|cuda|mps
--epochs N
--batch-size N
```

Tek model:

```bash
python scripts/train_turkish.py \
  --manifest "$(python scripts/project_paths.py manifests)/turkish_manifest.jsonl" \
  --config aasist-source/config/Turkish_RawNet2.conf \
  --device auto
```

`--weights` başlangıç ağırlığı, `--output` deney klasörü, `--seed` deney
tekrarlanabilirliği için kullanılır. `train_turkish.py` yalnız train/dev
splitlerini kullanır; test splitine eğitim sırasında bakılmaz. `metrics.json`
eğitim ve dev kayıp/doğruluk geçmişini, seçilen checkpoint adımlarını ve
manifest/checkpoint özetlerini kaydeder. Test sonuçlarını checkpoint seçimi
tamamlandıktan sonra ayrı değerlendirme akışında hesaplayın. AASIST-L kanal
protokolünde eşik kilitleme ve bağımsız test değerlendirmesi için aşağıdaki
`evaluate_turkish_channels.py --freeze` ve `--lock` adımlarını kullanın.
Varsayılan çıktılar `python scripts/project_paths.py runs` ile gösterilen
dizindedir.

Model doğrulama:

```bash
python scripts/verify_models.py --model all --device cpu
python scripts/verify_models.py --model AASIST --device mps
```

## Platform notları

- macOS Apple Silicon: `auto` MPS’yi seçebilir; sorun olursa `cpu` kullanın.
- Windows NVIDIA: uyumlu NVIDIA sürücüsü ve CUDA uyumlu PyTorch kurulumu
  gerekir.
- Windows CPU: çalışır ancak eğitim yavaştır.
- Linux x86_64/arm64: `bash setup-linux.sh` ile etkileşimli menüden veya bayraklarla (`--mode Setup|All|Datasets|MLAAD|Check`, `--cv28-archive`, `--cpu-only`) Python 3.11–3.14 ortamı kurulabilir; CUDA algılanır veya `--cpu-only` ile CPU PyTorch seçilebilir.

Türkçe deneylerde eski ASVspoof akışı olan `aasist-source/main.py` yerine
`run_turkish_pipeline.py` veya `train_turkish.py` kullanın.

## AASIST-L telefon kanalı protokolü

> **Tarihsel v2 notu:** Aşağıdaki `prepare_turkish_protocol_v2.py` örneği
> **tarihsel Protokol v2** akışını belgeler. Güncel protokol oluşturma adımı
> için [`prepare_turkish_protocol_v5.py`](prepare_turkish_protocol_v5.py)
> (tam Common Voice 28.0 TR + Real-TurnTurk + sentetik kaynaklar, 16 kHz
> RMS-normalize ve süre-dengeli) veya kısayola dayanıklı yeni sürüm için
> [`prepare_turkish_protocol_v6.py`](prepare_turkish_protocol_v6.py) kullanın.
> Aşağıdaki `train_turkish.py --arm` (sabit 1.000 adımlı checkpoint kaydı) ve
> `evaluate_turkish_channels.py --freeze` / `--lock` değerlendirme akışı güncel
> protokol sürümlerinde de aynı şekilde geçerlidir.

`prepare_turkish_protocol_v2.py` (tarihsel) kaynak manifestlerden bir envanter ve yalnız
train/dev içeren bir geliştirme manifesti yazar. Yeni dizin seçin. FLEURS,
geliştirme dışında tutulur. Geçmiş sonuç `P0`, orijinal AASIST-L ağırlığıyla
yapılan eğitim içermeyen değerlendirme `M0` olarak adlandırılır.

```bash
manifests="$(python scripts/project_paths.py manifests)"
weights="$(python scripts/project_paths.py weights)/AASIST-L.pth"
config=aasist-source/config/AASIST-L.conf

python scripts/prepare_turkish_protocol_v2.py \
  --inventory "$manifests/turkish_speaker_disjoint_manifest_commonvoice27.jsonl" \
  --development "$manifests/turkish_channel_benchmark_v1.jsonl" \
  --common-voice "$manifests/commonvoice_tr_manifest.jsonl" \
  --external "$manifests/fleurs_tr_harici_test_v1.jsonl" \
  --output-dir "$manifests/protokol-v2"
dev="$manifests/protokol-v2/turkish_channel_development_v2.jsonl"
python scripts/validate_manifest.py "$dev" --splits train dev --exclude-source FLEURS_TR
```

M1 ve M2 aynı geliştirme manifesti, tohum ve başlangıç ağırlıklarını kullanır.
M2 için `create_real_codec_manifest.py --split train` ile yeni hedeflerde
G.711 μ-law ve Opus eğitim görünümleri oluşturulur. Her koşu yeni çıktı dizini alır.

```bash
python scripts/train_turkish.py --manifest "$dev" --config "$config" \
  --weights "$weights" --output "$m1_run" --arm M1 --seed 2209 --device cuda
python scripts/train_turkish.py --manifest "$dev" --config "$config" \
  --weights "$weights" --output "$m2_run" --arm M2 --seed 2209 --device cuda \
  --channel-train "$g711_train" --channel-train "$opus_train"
```

Model seçimi sonrasında iki çağrıyı ayrı çalıştırın. `$heldout` yalnız bağımsız
protokolü onaylanan test kayıtlarını, `$g711_test` ve `$opus_test` aynı
test kimliklerinin yeni kodek kopyalarını gösterir. `$lock` ve `$result`
yeni çıktı dosyaları olmalıdır. M0 için model orijinal ağırlık dosyasıdır.

```bash
python scripts/evaluate_turkish_channels.py --freeze --arm M1 --manifest "$dev" \
  --config "$config" --weights "$m1_run/best.pth" --output "$lock"
python scripts/evaluate_turkish_channels.py --lock "$lock" --arm M1 --manifest "$heldout" \
  --config "$config" --weights "$m1_run/best.pth" \
  --g711 "$g711_test" --opus "$opus_test" --output "$result"
```

`validate_manifest.py --speaker-disjoint` her gereken rol için doğrulanmış
kişi kimliği arar. Mevcut V2 sentetik TTS adaylarının kişi düzeyi kökeni
eksik olduğundan tam konuşmacı bağımsızlığı onaylanmaz.

Common Voice 28.0 ham arşivini dışa aktarırken mevcut tarihsel veriden
(`commonvoice_27_tr_fixed`, `commonvoice_28_tr_fixed`) ayrı bir hedef seçin
(ör. `commonvoice_28_tr_full`). `download_commonvoice_tr.py --source-dir ...
--all --require-speaker-id --provenance ...` komutu `csv.QUOTE_NONE` ile
tüm 65.270 TSV kaydını korur ve kaynak MP3 ile cümle kimliklerinin WAV
yollarıyla eşlemesini ayrı bir JSONL dosyasına yazar. TSV başına yazdırılan
adetleri sağlayıcı kartıyla karşılaştırın.
