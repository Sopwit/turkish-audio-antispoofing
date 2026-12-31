# MLAAD Türkçe

MLAAD’ın `fake/tr/` altındaki Türkçe üretici klasörleri sentetik seslerden
oluşur ve manifestte `label=0` olarak işaretlenir.

Türkçe klasörleri sınırlı indirmek için:

```bash
python scripts/download_mlaad_tr.py --list
python scripts/download_mlaad_tr.py --model bark --limit 20
```

Tüm Türkçe dosyalar büyük olabilir (`--all` geriye dönük uyumlu eşanlamlı olarak çalışmaya devam eder):

```bash
python scripts/download_mlaad_tr.py --full
```

Hugging Face erişimi gerekirse önce `hf auth login` çalıştırın. Veri ve cache
dosyaları Git’e eklenmez.
