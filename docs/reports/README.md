# Araştırma raporları ve denetim özetleri

Bu klasör, yerel veri ve model ağırlıkları olmadan paylaşılabilen **küçük,
mutlak yol ve kişisel bilgi içermeyen** protokol, manifest doğrulama ve
metadata kısayol denetimi özetlerini içerir.

> **Kapsam sınırı:** Ham ses dosyaları, tam JSONL manifestler, `.pth` model
> ağırlıkları, checkpoint'ler ve eski makineye özgü yollar içeren tarihsel
> `metrics.json` dosyaları bu klasöre ve public GitHub deposuna **eklenmez**.

## İçerik

| Dosya | Açıklama |
| --- | --- |
| [`protocol-sci01-shortcut-aware-v1.md`](protocol-sci01-shortcut-aware-v1.md) | Kaynak-etiket karışmasını azaltmaya yönelik `v2-shortcut-aware` protokol taslağı, zorunlu kısayol tabloları ve `REP-01`/`REP-02` kayıt standardı |
| [`metadata-shortcut-v1.json`](metadata-shortcut-v1.json) | v1 kanal deneyi için retrospektif metadata kısayol denetimi (`source_only = 1.0`) |
| [`metadata-shortcut-v2-dev.json`](metadata-shortcut-v2-dev.json) | `development_v2` manifesti (`train → dev`) metadata kısayol denetimi (`source_only = 1.0`, `format_only = 0.925`) |
| [`manifest-validation-v3.json`](manifest-validation-v3.json) | V3 manifest doğrulama özeti (SHA-256 hash'leri, split/source/label sayımları, FLEURS ve pilot örtüşme kontrolleri) |
