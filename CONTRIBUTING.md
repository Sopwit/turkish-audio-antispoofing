# Katkı rehberi

> 🌐 **Dil / Language:** **Türkçe** | [English](CONTRIBUTING.en.md)

## Başlamadan önce

1. Küçük ve tek bir amaca odaklanan değişiklikler yapın.
2. Veri setleri, manifestler, model ağırlıkları, başvuru belgeleri, sanal
   ortamlar ve deney çıktıları çalışma alanında tutulur. Bunları commit dışı bırakın.
   Kişisel bilgi, erişim anahtarı ve başvuru belgesi eklemeyin. Örneklerde bağıl
   yollar ve anonim veya sentetik test girdileri kullanın.
3. Veri setlerinin lisans ve atıf koşullarını koruyun.
4. Güncel kullanım ve komut değişikliklerini kök `README.md` ile ilgili
   alt README dosyalarında birlikte güncelleyin.

## Dosya adları

Python modülleri ve komutlar için `snake_case.py`, kabuk ve PowerShell
betikleri için `kebab-case.sh` ve `kebab-case.ps1` kullanın. Belgelerde
standart `README.md` ve `CONTRIBUTING.md` adlarını koruyun. Tarihli
geliştirme kayıtlarını `YYYY-AA-GG-kisa-konu.md` biçiminde adlandırın.
Üçüncü taraf kaynakların adlarını ve deney protokolündeki dosya kimliklerini
koruyun. Dosya adını değiştirirken çağıran betikleri ve rehber bağlantılarını
birlikte güncelleyin.

## Kontroller

```bash
make check
make compile
make test
```

`make check` bağımlılık gerektirmeyen repo yapısı, manifest JSONL biçimi ve
Python sözdizimi kontrolünü birlikte çalıştırır. `make compile` yalnızca
Python derleme kontrolünü tekrarlar; Make kurulu değilse aynı komutları
doğrudan `python3` ile çalıştırabilirsiniz. Make hedefleri yorumlayıcıyı
`PYTHON` değişkeninden alır (`python3` varsayılanı); farklı Python kurulumları
olan makinelerde yorumlayıcıyı açıkça verin:

```bash
make PYTHON=/absolute/path/to/venv/bin/python check compile test
```

Model eğitimi ve değerlendirmesi veri seti ile GPU gerektirebilir. Çalıştırılan
komutları ve kullanılan yapılandırmayı pull request açıklamasında belirtin.
Dokümantasyon değişikliklerinde hangi akışın ve hangi platformun doğrulandığını
ayrıca belirtin.

## Pull request

Pull request açıklamasında amaç, değişen dosyalar, doğrulama komutları ve
varsa metrik sonuçları yer almalıdır. Büyük ikili dosyaları doğrudan GitHub'a
yüklemek yerine sürüm kontrollü bir model/data deposuna veya harici bir
artifact deposuna bağlantı verin.
