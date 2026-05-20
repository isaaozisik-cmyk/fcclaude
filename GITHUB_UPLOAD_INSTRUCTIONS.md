# GitHub Repo Güncelleme Talimatı

Repo: `https://github.com/isaaozisik-cmyk/fb`

Bu paketteki dosyalar repo köküne yüklenmelidir. En güvenli yol, mevcut repoyu lokal bilgisayara klonlayıp bu paketin içeriğini üzerine kopyalamaktır.

## Yöntem A — Git ile

```bash
git clone https://github.com/isaaozisik-cmyk/fb.git
cd fb
# Bu paketin içeriğini fb klasörünün içine kopyala.
python -m py_compile astrogate_quant_v6.py portal_app.py gate_scanner_app.py run_colab.py run_colab_bg.py colab_self_test.py
python colab_self_test.py
git status
git add .
git commit -m "Upgrade AstroGate to v6.8.0 resilient OKX full-market GitHub build"
git push origin main
```

## Yöntem B — GitHub web arayüzü ile

1. Bu ZIP'i bilgisayarda aç.
2. GitHub repo sayfasında `Add file` / `Upload files` seçeneğini kullan.
3. Dosyaları repo köküne sürükle-bırak.
4. Aynı isimli dosyaları replace et.
5. Commit mesajı olarak şunu kullan:

```text
Upgrade AstroGate to v6.8.0 resilient OKX full-market GitHub build
```

## Kontrol listesi

- `scanner_config.json` içinde gerçek token/API key yok.
- `COLAB_API_TOKEN` boş.
- `README.md` v6.7.0 başlığıyla açılıyor.
- Portal kontrol panelinde `OKX Spot` seçeneği görünüyor.
- `Direct max pairs` varsayılanı `6000`.
- Hero alanında yalnızca `Playbook KPI ve Scanner Funnel` metni var.
- `python colab_self_test.py` çıktısında `quant_version` değeri `v6.8.0-resilient-fullmarket-census`.

