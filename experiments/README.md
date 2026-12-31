# Deney çıktıları

> 🌐 **Dil / Language:** **Türkçe** | [English](README.en.md)

Tek başına klonlanan depoda kontrol noktaları ve metrikler için varsayılan konum `experiments/turkish/` olur.
Etkin dizini `python scripts/project_paths.py runs` gösterir. Pipeline her
çalıştırma için bu dizinde benzersiz bir alt klasör oluşturur ve
`run_summary.json` dosyasını oraya yazar.

`train_turkish.py` yalnız eğitim ve doğrulama kullanır. Koşu klasörüne
`best.pth` ve doğrulama geçmişini içeren `metrics.json` yazar. Protokol
koluyla (`train_turkish.py --arm M1|M2`) çalıştırıldığında checkpoint kaydı
dev-EER en iyi seçimi yerine sabit optimizer adımıyla
(`checkpoint_optimizer_steps == 1000`) yapılır (bkz.
[yol haritası](../docs/ROADMAP.md)). Saklı test için doğrulamada eşik
dondurulduktan sonra [ayrı değerlendirme komutu](../scripts/README.md#aasist-l-telefon-kanalı-protokolü)
çalıştırılır. Tarihsel XLS-R giriş noktası bu AASIST-L protokolünün dışındadır.
Bir dönemlik kanal ön çalışması P0 olarak adlandırılır; güncel durum, kısıtlar
ve açık işler [yol haritasında](../docs/ROADMAP.md) özetlenir. M0, yayımlanmış
AASIST-L kontrol noktasını doğrudan kullanır.

`run_turkish_pipeline.py` çalıştırılan manifest, model ve seçenekleri
`run_summary.json` içinde kaydeder.

Deney paylaşırken manifest yolu/sürümü, config, model ağırlığı, epoch, batch
size, seed, cihaz ve metrikleri birlikte belirtin. Test kümesini eğitimde
kullanmayın; telefon kanalı ve görülmemiş üretici sonuçlarını temiz test
sonuçlarından ayrı raporlayın.

Eski `aasist-source/main.py` ASVspoof uyumlu akışa aittir ve çıktısını
`aasist-source/exp_result/` altında oluşturabilir. Türkçe deneylerde bunun
yerine `scripts/run_turkish_pipeline.py` kullanın.
