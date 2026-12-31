# Türkçe Ses Sahteciliği Tespiti — Yol Haritası

> 🌐 **Dil / Language:** **Türkçe** | [English](ROADMAP.en.md)

**Son güncelleme:** 31 Aralık 2026  
**Kapsam:** Projenin güncel durumu, açık bilimsel maddeleri, veri/izin kararları ve mühendislik birikimi tek bu belgede izlenir. Eski plan, günlük, referans ve rapor belgeleri bu yol haritasında birleştirilerek kaldırılmıştır.

> **Durum:** Araştırma ve geliştirme aşamasındadır. Sonuçlar üretim veya çağrı merkezi kullanımı için doğrulanmamıştır.
>
> **KISAYOL UYARISI:** Açık `SCI-01` maddesi kapanmadan hiçbir sonuç “genel sahtecilik tespiti başarımı” olarak sunulmaz. Mevcut protokol v5’te gerçek ve sentetik sınıflar farklı kaynaklardan geldiği için `source_only = 1.0000` değerindedir. Bu nedenle her deney raporunda metadata kısayol tablosu ve bu uyarı zorunludur.

| v5 koşulu | `source_only` | `format_only` | `duration_only` | `acoustic_metadata` |
| --- | ---: | ---: | ---: | ---: |
| `dev_clean` | 1.0000 | 0.5000 | 0.5064 | 0.5064 |
| `test_clean` | 1.0000 | 0.5000 | 0.5015 | 0.5015 |
| `test_g711` | 1.0000 | 0.5000 | 0.5015 | 0.5015 |
| `test_opus` | 1.0000 | 0.5000 | 0.5015 | 0.5015 |

## 1. Değişmeyen kurallar

- **Etiket kuralı:** `label=1` gerçek (bona fide), `label=0` sentetik (spoof).
- **Kaynak ayrımı:** `source` ve `generator` alanları birbirine karıştırılmaz; metadata kısayol denetimleri her protokol sürümünde ayrıca çalıştırılır.
- **Veri ve izin:** Yeni bir veri kaynağı, lisans/izin kaydı yapılmadan indirilmez veya eğitim/test akışına eklenmez. Common Voice şartları gereği konuşmacı sesleri klonlanmaz veya taklit edilmez.
- **Public depo hijyeni:** Veri, ses, manifest, checkpoint, model ağırlığı, deney çıktısı, kişisel/başvuru belgesi, token/API anahtarı ve makineye özgü mutlak yol depoya eklenmez.
- **Yeniden üretilebilirlik:** Her yeni deney yeni bir klasör, her yeni rapor yeni bir dosya kullanır; eski manifestler ve sonuçlar ezilmez. Koşularda kod commit’i, manifest SHA-256’sı, tohum, cihaz ve eşik kaydedilir.
- **Değerlendirme:** Test sonuçları dev üzerinde dondurulmuş eşikle alınır; sınıf-yönlü metrikler (`real_false_alarm_rate`, `spoof_miss_rate`, `spoof_recall`, `EER`, `ROC-AUC`, `balanced_accuracy`) ayrı raporlanır.
- **Kapanış:** Bir madde ancak kabul kriterleri kanıtıyla tamamlanınca kapatılır; veri veya izin yoksa madde açık kalır.
- **Sürüm ve depo disiplini:** Ana dal (`main`) üzerinde geçmişi yeniden yazan işlemler (`--force`, `--mirror`) kullanılmaz; her kod veya doküman güncellemesi repo kontrollerinden geçirilerek temiz biçimde commit edilir.

## 2. Güncel başlangıç durumu

| Alan | Durum |
| --- | --- |
| Kod ve testler | 32/32 birim testi geçiyor; `scripts/check_repository.py` başarılı |
| Python ortamı | Yerel referans ortam anlık görüntüsü: Python 3.14.11, torch 2.16.0, transformers 5.27.1, MPS etkin (102 paketlik yerel freeze; taşınabilir bağımlılıklar `requirements.txt` içinde) |
| Model doğrulama | AASIST, AASIST-L, RawNet2 ve RawGAT-ST ağırlıkları CPU’da yüklendi |
| Common Voice 28 TR | Tam export: 65.270 WAV (`train` 41.559, `validation` 11.833, `test` 11.878), 1.704 konuşmacı, 0 split çakışması |
| Protokol v3/v4 | Tarihsel; v4 eski 64.555 kayıtlık CV28 export’una dayanır |
| Protokol v5 (nihai aday) | 4.132 klip (`train` 2.200, `dev` 626, `test` 1.306), dengeli sınıflar, 16 kHz mono PCM_16 RMS normalize, süre kutuları birebir dengeli, FLEURS hariç. *Not:* `protokol-v5` içinde `Synthetic_Turkish_TTS_Data` satırı `0`'dır (`prepare_turkish_protocol_v3.py` içindeki özyinelemesiz Parquet glob'u nedeniyle; kod gelecek protokol sürümleri için düzeltildi, mevcut v5 değiştirilmedi). |
| Kanal manifestleri | v5 G.711 μ-law ve Opus `train`/`test` görünümleri hazır |
| Metadata denetimi | `format_only=0.5000`, `duration_only=0.5015` (test) / `0.5064` (dev), ancak `source_only=1.0000`; `SCI-01` açık |
| Pilot koşu | M1, seed 2209, 1.000 optimizer adımı tamamlandı; `git dirty` olduğu için `SCI-03` sayılmaz |
| Açık maddeler | `SCI-01`, `SCI-02`, `SCI-03`, `SCI-04` (`DATA-01` 31 Aralık 2026'da kapatıldı) |

## 3. Sıra ve açık maddeler

| Sıra | Madde | Durum | Önkoşul / engel |
| ---: | --- | --- | --- |
| 1 | `SCI-01` — kaynak/etiket karışmasını kapatma | Açık (P0) | Aynı kaynak/oturum/cümle havuzundan paired veya kaynak-dengeli iki sınıflı izinli veri yok |
| 2 | `SCI-04` — bağımsız iki sınıflı telefon/çağrı merkezi testi | Açık (P1) | İzinli, iki sınıflı gerçek telefon/çağrı merkezi test seti yok |
| 3 | `DATA-01` — CV27/CV28 kapsam kararı | Kapatıldı (P1) | 31 Aralık 2026: CV27 farkı tarihsel bırakıldı; CV28 tam export (`65.270`) ve v5 ile devam kararı alındı |
| 4 | `SCI-03` — nihai çoklu tohumlu koşular | Sona bırakıldı (P1) | `SCI-01` yönü ve temiz çalışma ağacı |
| 5 | `SCI-02` — nihai değerlendirme | En son (P1) | `SCI-01`, `SCI-03` ve `SCI-04` sonuçları |
| 6 | Araştırma ve mühendislik birikimi | Açık (P2) | `SCI-01`–`SCI-04` sonrası önceliklendirilir |
| 7 | Ürünleştirme seçenekleri | Koşullu (P2) | Ürünleştirme kararı verilirse |

## 4. Aşamalar

### Aşama A — `SCI-01`: paired veri ve kısayol kapatma (P0)

**Amaç:** Gerçek ve sentetik sınıfın kaynakla birebir örtüşmesini kaldırmak; `source_only <= 0.65` sağlayan, aynı kaynak/oturum/cümle havuzundan paired bona fide/spoof veya aynı `source` altında iki sınıflı izinli veriyle yeni protokol sürümü kurmak.

31 Aralık 2026 dış veri araştırmasında doğrudan kullanılabilecek açık lisanslı hazır bir Türkçe paired set bulunamadı. Adaylar:

- **Ulutas vd. 2026 Türkçe çağrı merkezi veri seti:** Makale CC-BY 4.0; 2.758 WAV (2.008 bona fide / 87 konuşmacı + 750 spoof) tanımlanıyor. Veri erişimi, lisansı, kayıtların gerçek telefon hattından gelip gelmediği ve paired olup olmadığı doğrulanmadı. Yazarlardan yazılı bilgi alınmalı.
- **TR-Spoof:** CV19 tabanlı, metin-paralel ve konuşmacı-ayrık kurgu; ancak lisans yok, ses dağıtılmıyor, yeniden üretim için CV19 ve çok sayıda TTS ortamı gerekiyor. Yöntem referansı olarak değerli; kullanım için yazarından yazılı izin ve etik/CV şartları değerlendirmesi gerekir.
- **ThinkVoice-Santral:** CC-BY 4.0; 10 konuşmacı, 104 telefon hattı rol yapma çağrısı, yalnızca gerçek sınıf. Paired türetme için katılımcı seslerinin klonlanmasına açık izin gerekir; bu doğrulanmadı.
- **Kendi kontrollü paired setimiz:** Gönüllü konuşmacılardan açık rıza/etik onayıyla gerçek kayıtlar ve aynı konuşmacı/cümle için izinli açık TTS üreticileriyle paired spoof üretimi. Bilimsel olarak en temiz yol; kayıt, onay ve maliyet gerektirir.
- **Common Voice 28:** Mevcut v5 kaynağı; şartları konuşmacı klonlamayı ve yeniden dağıtımı yasakladığı için CV28’den klonlama yoluyla paired spoof üretilmez.

Açık işler:

- [ ] Dış veri yolunu seç: Ulutas yazarlarıyla iletişim, TR-Spoof lisans/izin görüşmesi, kendi paired veri üretimi veya koşullu ThinkVoice yolu.
- [ ] Seçilen kaynak için lisans/izin kaydını yaz; onay olmadan indirme veya üretim başlatma.
- [ ] Yeni paired/kaynak-dengeli veriyle yeni protokol sürümü (öneri: v6) ve yeni kanal manifestleri üret; v5 dosyalarını ezme.
- [ ] Manifest doğrulaması ve metadata kısayol denetimini clean + G.711 + Opus koşullarında çalıştır.
- [ ] Kabul kriterlerini sağla: `source_only <= 0.65`, `format_only <= 0.60`, `duration_only ≈ 0.50`; `shortcut_warning` kalkmalı. Aksi halde raporlarda KISAYOL UYARISI zorunlu ve madde açık kalır.
- [ ] Sonuç raporunu metadata kısayol tablosuyla yaz ve maddeyi ancak kanıtla kapat.

### Aşama B — `SCI-04`: bağımsız iki sınıflı telefon/çağrı merkezi testi (P1)

**Amaç:** Eğitim/dev ve mevcut harici testlerden bağımsız, daha önce görülmemiş konuşmacıları içeren, lisans/izin belgeli, hem gerçek hem sentetik sınıfı olan gerçek telefon/VoIP/çağrı merkezi test seti edinmek.

Adaylar:

- **Ulutas vd. 2026:** Öncelikli aday; gerçek çağrı merkezi/telefon kaydı, iki sınıf, izin ve bağımsızlık doğrulanırsa değerlendirilir.
- **ThinkVoice-Santral:** Yalnızca gerçek sınıf içerir; iki sınıflı `SCI-04` kapanışı için tek başına yeterli değildir. Gerçek telefon hattı yanlış alarm ölçümü için yardımcı dış kontrol olabilir.
- **Kurumsal/üniversite çağrı merkezi işbirliği:** İzinli gerçek kayıtlar + aynı konuşmacılardan izinli sentetik eşler; etik kurul ve KVKK/izin süreci gerekir.

Açık işler:

- [ ] Aday kaynaklardan yazılı erişim/lisans bilgisi al ve gerçek telefon/çağrı merkezi kanalı ile iki sınıfı doğrula.
- [ ] İzinli iki sınıflı test setini edin (öneri: sınıf başına en az 100 kayıt, dengeli süre).
- [ ] Lisans/izin kaydını yaz.
- [ ] Manifesti `schema_version`, `split: test`, `label`, `source`, `channel`, doğrulanmış `speaker_roles`, `groups`, `clip_id`, `duration_s` alanlarıyla üret.
- [ ] `validate_manifest.py` ve `speaker_audit` ile doğrula.
- [ ] v5 dev üzerinde dondurulmuş eşikle değerlendir; gerekirse `evaluate_turkish_channels.py` iki sınıflı test için genişletilir ve test eklenir.
- [ ] Sonuç raporunu yaz; veri/izin yoksa maddeyi kapatma.

### Aşama C — `DATA-01`: CV27/CV28 kapsam kararı (P1)

CV27 resmî arşivi erişilemez durumdadır; 395 kayıt farkı doğrudan doğrulanamadı. CV28 tam export’u (`65.270`) ve protokol v5 nihai adaydır; CV27 ve eski `commonvoice_28_tr_fixed` (64.555) tarihsel olarak korunur.

- [x] Kapsam kararı alındı (31 Aralık 2026): CV27’deki 395 kayıt farkı doğrulanmış sayılmaz ve tarihsel bırakılır; CV28 tam export (`65.270`) ve protokol v5 nihai aday olarak sabitlenir.
- [x] Karar tarih ve gerekçeyle kaydedildi; CV27 ve CV28 aynı sürüm gibi karıştırılmaz; eski dosyaların üzerine yazılmaz.

### Aşama D — `SCI-03`: nihai çoklu tohumlu koşular (sona bırakıldı)

**Önkoşul:** `SCI-01` yönü netleşmiş veya nihai protokol (v5 ya da yerine geçen sürüm) kabul edilmiş olmalı; mevcut pilot koşu `SCI-03` sayılmaz.

**Denetim notu (`--arm` checkpoint kaydı):** `train_turkish.py --arm` modu best-EER seçimi yerine sabit adımlı kayıt (`checkpoint_optimizer_steps == 1000`) kullanır.

- [ ] M1 (`clean`) ve M2 (`clean`, `real_g711_mulaw`, `real_opus`) için `2209`, `2210`, `2211` tohumlarıyla toplam 6 eğitim koşusunu yeni klasörlerde çalıştır (batch 8, 1.000 optimizer adımı, `--arm` sabit adımlı kayıt).
- [ ] Her koşuda temiz çalışma ağacı, aynı ortam, kod commit’i ve manifest hash’lerini kaydet.
- [ ] Her koşu için dev üzerinde eşik dondur ve kilitli eşikle test/kanal/harici gerçek değerlendirmelerini çalıştır.
- [ ] M1 ve M2 için `aggregate_multiseed.py` ile `mean ± std` ve %95 güven aralığı özetleri üret.
- [ ] Raporu yaz: manifest hash’leri, commit, tohumlar, cihaz, metadata kısayol tablosu ve `SCI-01` açıksa KISAYOL UYARISI zorunlu.
- [ ] Tüm 6 koşu + özet + rapor tamamlanınca maddeyi kapat.

### Aşama E — `SCI-02`: nihai değerlendirme (en son)

**Önkoşul:** `SCI-01`, `SCI-03` ve `SCI-04` tamamlanmış olmalı.

**Denetim notu (harici test örtüşmesi):** `real_turnturk_harici_test_v1.jsonl` (120 klip), `protokol-v5` konuşmacılarıyla örtüşür (40/120 klip `v5 train` konuşmacıları `p01`/`p06` kaynaklıdır). Bu nedenle `protokol-v5` için gerçekten harici olan mevcut gerçek-ses kontrolü yalnızca `fleurs_tr_harici_test_v1.jsonl` dosyasıdır.

- [ ] Yeni protokol + 3 tohumlu M1/M2 + kanal koşulları + bağımsız iki sınıflı telefon testi üzerinde nihai değerlendirmeyi çalıştır.
- [ ] Sınıf yönü açık metrikleri raporla: `real_false_alarm_rate`, `spoof_miss_rate`, `spoof_recall`, `speaker_macro_false_alarm` (varsa), `EER`, `ROC-AUC`, `balanced_accuracy`, `external_real` FLEURS ve Real-TurnTurk yanlış alarm oranları.
- [ ] Eski yüksek yanlış alarm oranlarını (temiz %36,62; G.711 %92,25; Opus %95,12; FLEURS %72,54; Real-TurnTurk %82,50) yeni sonuçlarla karşılaştır.
- [ ] Üretim/çağrı merkezi iddiasını ancak yeni sonuçlar kabul edilebilir düzeydeyse ve hedef eşikler onaylanırsa yap.
- [ ] Nihai raporu yaz ve maddeyi kapat.

## 5. Araştırma ve mühendislik birikimi (P2)

Bu maddeler doğrulanmış kod hatası değildir; `SCI-01`–`SCI-04` çözüldükten sonra önceliklendirilir.

### Veri ve kanal koşulları

- [ ] Tüm TTS üreticileri için holdout eğitimlerini çalıştır.
- [ ] Synthetic Turkish TTS Parquet verisini WAV’a dönüştür veya doğrudan okuyucuyla manifest akışına ekle.
- [ ] A-law, farklı Opus bitrate/paket kaybı, GSM-FR ve AMR-NB koşullarını encoder bulunan ortamda doğrula.
- [ ] Gerçek telefon/VoIP dış testini ekle (iki sınıflı kapsam için bkz. `SCI-04`).

### Model karşılaştırması ve değerlendirme

- [ ] AASIST ile temiz kanal ve telefon kanalı baseline eğitimlerini tamamla.
- [ ] AASIST-L, RawNet2 ve RawGAT-ST modellerini aynı split ve protokolle çalıştırıp karşılaştır.
- [ ] XLS-R için smoke test ve tam eğitimi tamamla; başlangıç ağırlıklı ve sıfırdan eğitim sonuçlarını ayır.
- [ ] Model, üretici ve codec bazlı sonuç tabloları ile özet CSV/JSON dosyalarını üret.
- [ ] Her koşuda kod commit hash’ini ve veri manifest hash’ini sakla.

### Ürünleştirme (yalnızca karar verilirse)

- [ ] `predict.py` ile tek ses dosyası inference CLI’si oluştur.
- [ ] WAV, MP3 ve 8 kHz ses girişlerini destekle.
- [ ] Tahmin etiketi, olasılık ve kullanılan model bilgisini döndür.
- [ ] FastAPI veya benzeri servis katmanı ekle.
- [ ] Docker kurulumunu değerlendir.
- [ ] Örnek test sesleri ve örnek çıktı formatı hazırla.

## 6. Yayın ve kapanış kontrol listesi

Her kod, protokol veya doküman güncellemesinden önce çalıştırılacak depo kontrolleri:

```bash
python3 scripts/check_repository.py
python3 -m unittest discover -s tests
git status --short --branch
git diff --stat
```

- [ ] Birim testlerinin tamamı geçiyor (`python3 -m unittest discover -s tests`).
- [ ] `python3 scripts/check_repository.py` başarılı.
- [ ] Public depoda hassas veri, makineye özgü mutlak yol, `.env`, token, ham ses, manifest ve checkpoint yok.
- [ ] Yeni veri setleri ve deney çıktıları `.gitignore` kuralları doğrultusunda depo dışında tutuluyor.
- [ ] Değişiklikler gözden geçirilip ana dala (`main`) standart akışla (force-push veya `--mirror` olmadan) aktarılıyor.
- [ ] Açık bilimsel maddeler kabul kriterleri kanıtıyla doğrulanmadan `[x]` olarak işaretlenmiyor; kapanan her madde tarih ve kanıtla kaydediliyor.

## 7. Bilinen engeller

| Madde | Engel |
| --- | --- |
| `SCI-01` | Yerel kaynaklarda paired bona fide/spoof veri yok; `source_only=1.0`; dış adaylar için lisans/izin/erişim belirsiz |
| `SCI-04` | İzinli, bağımsız, iki sınıflı gerçek telefon/çağrı merkezi test seti yok |
| `DATA-01` | *Kapatıldı (31 Aralık 2026)* — CV27 farkı tarihsel bırakıldı; CV28 tam export (`65.270`) ve v5 ile devam ediliyor |
| `SCI-03` | `SCI-01` yönü ve nihai protokol kararı bekleniyor; pilot koşu yeterli değil |
| `SCI-02` | `SCI-01` + `SCI-03` + `SCI-04` sonuçlarına bağımlı |

## 8. Güncelleme kuralı

- Bu dosya açık işlerin tek yol haritasıdır; tamamlanan işler özet tabloda ve ilgili aşamada işaretlenir.
- Yeni bir deney/rapor eski dosyaları ezmeden yeni adla eklenir; yol haritası ilgili maddenin durumunu ve kanıtını günceller.
- `SCI-01` açık kaldığı sürece tüm deney raporlarında **KISAYOL UYARISI** ve metadata kısayol tablosu korunur.
- Aşama sırası değişirse bu dosyada gerekçe ve tarih belirtilir.
