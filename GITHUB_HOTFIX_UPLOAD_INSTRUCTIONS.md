# GitHub v6.8.0 Hotfix Yükleme

1. ZIP içindeki `fb/` klasörünün içeriğini GitHub repo köküne kopyala.
2. Eski dosyaların üzerine yaz:
   - `astrogate_quant_v6.py`
   - `portal_app.py`
   - `gate_scanner_app.py`
   - `scanner_config.json`
   - `scanner_config.example.json`
   - `colab_self_test.py`
3. Commit et ve Colab notebooku baştan çalıştır.

Önerilen commit mesajı:

```bash
git add .
git commit -m "Hotfix v6.8.0 resilient OKX full-market scanner"
git push origin main
```

Colab içinde kontrol:

```bash
python -m py_compile astrogate_quant_v6.py portal_app.py gate_scanner_app.py
python colab_self_test.py
```

Self-test çıktısında şunları görmelisin:

```text
quant_version: v6.8.0-resilient-fullmarket-census
fullmarket_test_eligible: 300
fullmarket_test_fast: 300
fullmarket_test_lob: 0
```
