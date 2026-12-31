# SCI-01 Kaynak Dengeleme Protokolü ve Koşu Standardı (Taslak v1)

**Tarih:** 31 Aralık 2026  
**Durum:** Tasarım taslağı (yeni veri/koşu çalıştırılmadı)  
**İlgili envanter maddeleri:** `SCI-01`, `SCI-02`, `SCI-03`, `SCI-04`, `DATA-02`, `DATA-03`, `REP-01`, `REP-02`, `METRIC-01`

Bu belge, mevcut v1 kanal deneyinde tespit edilen **kaynak–etiket karışmasını** (`source_only` balanced accuracy = `1.0`) gidermek için önerilen deney tasarımını ve yeni koşularda uygulanacak **REP-01/REP-02** kayıt standardını tanımlar.

---

## 1. Mevcut Sorunun Özeti (v1)

[`metadata-shortcut-v1.json`](metadata-shortcut-v1.json) bulgularına göre:

| Koşul | `source_only` | `duration_only` | `format_only` | `acoustic_metadata` |
| --- | ---: | ---: | ---: | ---: |
| Temiz (`clean`) | **1.0000** | 0.5019 | **0.9519** | **0.9625** |
| G.711 μ-law | **1.0000** | 0.5019 | 0.5000 | 0.5000 |
| Opus (12 kbps) | **1.0000** | 0.5019 | 0.5000 | 0.5000 |

Temel nedenler:
1. **Gerçek sınıf (`label=1`)** train/dev/test içinde neredeyse tamamen tek kaynaktan (`commonvoice_27_tr_fixed`) geliyor.
2. **Sentetik sınıf (`label=0`)** ayrı kaynaklardan (`MLAAD` 22.05 kHz, `girenit-tts-tr-synthetic` 48 kHz) geliyor.
3. Temiz koşulda örnekleme hızı (`sample_rate`) tek başına `0.9519` dengeli doğruluk üretiyor; G.711/Opus'ta format eşitlenince `format_only` `0.50`'ye düşüyor fakat mikrofon/kayıt koşulu/oda akustiği hâlâ kaynakla örtüşebiliyor.

> **Kural:** Yeni bir veri ve split kurulana kadar v1/M1 sonuçları **genel ses sahteciliği tespiti başarımı** olarak sunulmayacaktır.

---

## 2. Önerilen Split ve Kaynak Dengeleme Protokolü (`v2-shortcut-aware`)

### 2.1 Tasarım İlkeleri
1. **Çapraz kaynak kapsamı (Cross-source):** Hem gerçek hem sentetik sınıfta en az 2 bağımsız kaynak kullanılmalı; mümkünse aynı kaynak/kayıt koşulunda hem gerçek hem sentetik örnek (paired utterance veya eşleştirilmiş kayıt koşulu) bulunmalıdır.
2. **Ortak ön-işleme (Format eşitleme):** Eğitim, dev ve testin *tüm* kayıtları (temiz kol dâhil) model girişinden önce aynı ortak örnekleme hızı (`16 kHz`), tek kanal (`mono`), bit derinliği (`PCM_16`) ve tepe/RMS normalizasyonundan geçirilmelidir. Böylece `format_only` baseline temiz koşulda ≈ `0.50` seviyesine iner.
3. **Konuşmacı ve aile ayrımı (Disjointness):**
   - Gerçek seslerde doğrulanmış kişi/katılımcı kimliği (`client_id` veya doğrulanmış `speaker_roles`) split'ler arasında **sıfır kesişim** taşımalıdır.
   - `FLEURS_TR` satır kimlikleri doğrulanmış kişi kimliği olmadığından kişi-disjoint iddiasından **hariç** tutulur (`DATA-02`, `DATA-03`).
   - Sentetik tarafta TTS **üretici ailesi** split'ler arasında ayrık tutulmalıdır (örn. XTTS v1.1 ve v2 aynı split'te kalmalıdır).
4. **Süre ve enerji eşleştirme:** Gerçek ve sentetik sınıflar 2,5–8,0 sn aralığında 0,5 sn kutularda (bin) eşleştirilir; `duration_only` baseline ≈ `0.50` hedeflenir.
5. **Üçüncü parti dış test:** Gerçek ve sentetik iki sınıfı da içeren, izinli ve **bağımsız telefon/VoIP** test kümesi olmadan üretim/çağrı merkezi iddiası yapılmaz (`SCI-04`).

### 2.2 Önerilen Kaynak Matrisi (Hedef)

| Sınıf | Train | Dev | Held-out Test | Not |
| --- | --- | --- | --- | --- |
| Gerçek (`label=1`) | Common Voice 27 (`client_id` ayrık) + mümkünse 2. gerçek kaynak (izinli doğal/telefon konuşması) | Ayrı `client_id` grubu (+ 2. kaynak dev) | Ayrı `client_id` grubu + izinli bağımsız kanal/telefon testi | FLEURS yalnız ayrı harici okuma kontrolü |
| Sentetik (`label=0`) | MLAAD alt kümesi (train aileleri) + Girenit (ayrı aile) | Ayrı TTS ailesi | Görülmemiş TTS aileleri (+ aynı kaynak cümle/kanal koşulunda sentetik eşler) | Anilosan15 (Freya API) ayrı kol olarak değerlendirilir |

> **Önemli sınırlama:** Mevcut yerel veri setlerinde Common Voice dışında doğrulanmış kişi kimlikli 2. büyük Türkçe gerçek konuşma kaynağı ve gerçek çağrı merkezi/telefon iki-sınıflı test kümesi yoktur. Bu nedenle **tam** `source_only ≈ 0.50` hedefine ulaşmak için aynı kaynak/cümle tabanlı eşleştirilmiş (paired) veya çok-kaynaklı yeni veri edinimi gerekir (örn. izinli TurkASR-Bench TTS veya kendi kontrollü kayıtlarımız).

### 2.3 Değerlendirme Kısıtları ve Çoklu Tohum (`SCI-03`)
- Her model kolu (`M0`, `M1`, `M2`) en az **3 rastgelelik tohumu** ile (`2209`, `2210`, `2211`) çalıştırılır.
- Eşik yalnız temiz `dev` split'inde seçilir ve testte (`clean`, `g711_mulaw`, `opus`) **değiştirilmeden** kilitli kullanılır.
- Her rapor `mean ± std` (veya bootstrap %95 güven aralığı) içerir.

---

## 3. Zorunlu Metadata Kısayol Baseline Tablosu

Yeni veya mevcut her deney raporuna [`audit_metadata_shortcut.py`](../../scripts/audit_metadata_shortcut.py) çıktısından şu tablo **zorunlu** eklenir:

| Koşul | `source_only` (bal. acc.) | `duration_only` (bal. acc.) | `format_only` (bal. acc.) | `acoustic_metadata` (bal. acc.) | Yorum |
| --- | ---: | ---: | ---: | ---: | --- |
| `clean` | … | … | … | … | Hedef: hepsi ≈ 0.50 |
| `g711_mulaw` | … | … | … | … | Hedef: hepsi ≈ 0.50 |
| `opus` | … | … | … | … | Hedef: hepsi ≈ 0.50 |

Eğer `source_only > 0.65` veya `format_only > 0.60` ise raporun başında açık bir **`KISAYOL UYARISI`** yer alır ve sonuç genel tespit başarımı olarak raporlanmaz.

### Zorunlu Sınıf-Yönlü Metrik Etiketlemesi (`METRIC-01`)
Pozitif sınıf `label=1` (gerçek ses) olduğundan her sonuç tablosunda şu alanlar ayrı gösterilir:
- `EER`, `ROC-AUC`, `Balanced Accuracy`
- **Gerçek ses yanlış alarm oranı** (`real_false_alarm_rate`)
- **Sentetik kaçırma oranı** (`spoof_miss_rate`) ve **sentetik yakalama oranı** (`spoof_recall = 1 - spoof_miss_rate`)
- Konuşmacı ağırlıklı yanlış alarm oranı

---

## 4. Yeni Koşu İzlenebilirlik Standardı (`REP-01` / `REP-02`)

### 4.1 Göreli Yollar ve `run_info.json` (`REP-01`)
Tarihsel `metrics.json` dosyaları değiştirilmez. **Her yeni koşu**, kendi klasöründe aşağıdaki şemada bir `run_info.json` üretmelidir:

```json
{
  "schema_version": 1,
  "run_id": "2027-01-XX-aasist-l-m1-seed2209",
  "protocol_id": "v2-shortcut-aware",
  "arm": "M1",
  "seed": 2209,
  "git": {
    "commit": "<40-char-sha>",
    "dirty": false,
    "remote_url": "https://github.com/Sopwit/turkish-audio-antispoofing.git"
  },
  "command": ["python", "scripts/train_turkish.py", "..."],
  "inputs": {
    "config": {"relpath": "aasist-source/config/AASIST-L.conf", "sha256": "..."},
    "manifest_dev": {"relpath": "veri/manifestler/protokol-v2/...", "sha256": "..."},
    "initial_weights": {"relpath": "deneyler/model-agirliklari/AASIST-L.pth", "sha256": "..."}
  },
  "environment": {
    "python": "3.14.10",
    "torch": "...",
    "device": "mps",
    "ffmpeg": "..."
  },
  "artifacts": {
    "best_checkpoint": {"relpath": "best.pth", "sha256": "..."},
    "scores_gz": {"relpath": "scores.jsonl.gz", "sha256": "..."}
  }
}
```

Kurallar:
- Hiçbir alanda `/Users/...`, `/Volumes/...` veya `C:\...` gibi makineye özgü mutlak yol tutulmaz.
- Tüm dosya yolları çalışma alanı köküne veya koşu klasörüne göre **göreli** yazılır.
- Tüm girdiler ve çıktılar SHA-256 ile sabitlenir.

### 4.2 Deterministik Gzip Sıkıştırma (`REP-02`)
Skor dosyaları (`.jsonl.gz`) yazılırken gzip başlığındaki zaman damgası ve dosya adı sabitlenmelidir:

```python
import gzip

with open(out_path, "wb") as raw:
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(payload_bytes)
```

`mtime=0` ve `filename=""` kullanıldığında, aynı skor içeriği farklı tarihlerde yeniden üretildiğinde bile sıkıştırılmış `.gz` SHA-256 değeri birebir aynı çıkar.
