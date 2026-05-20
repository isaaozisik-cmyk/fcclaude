# v6.7.0 GitHub Update Notes

## Amaç

Colab runtime patch ile geçici uygulanan v6.7.0 OKX/6000 full-market değişikliklerini GitHub kaynak dosyalarına kalıcı hale getirmek.

## Değiştirilecek ana dosyalar

- `astrogate_quant_v6.py`
- `portal_app.py`
- `gate_scanner_app.py`
- `scanner_config.json`
- `scanner_config.example.json`
- `README.md`
- `COLAB_README.md`
- `requirements.txt`
- `colab_self_test.py`
- `run_colab.py`
- `run_colab_bg.py`
- `run_local.sh`

## Davranış değişiklikleri

- OKX Spot varsayılan public REST market kaynağıdır.
- Kontrol panelinde OKX, Gate.io, Auto fallback ve Binance TR seçimleri görünür.
- Original Scanner Funnel 108 benzeri auto-cap'e takılmaz; `all` mode + `6000` hedef kullanır.
- Direct Quant Scan `6000` hedef full-market moduyla çalışır.
- Snapshot spoofing cezalandırıcı hard-veto değildir.
- LOB history penceresi `20 x 0.5s` olarak genişletildi.
- Orderbook/microstructure eksikliği flag'lerle görünürdür.
- Karar motoru regime-conditional probabilistic fusion kullanır.
- Hero alanı `Playbook KPI ve Scanner Funnel` olarak sadeleştirildi.

## Public repo güvenliği

`scanner_config.json` ve `scanner_config.example.json` içindeki `COLAB_API_TOKEN` boş bırakılmalıdır. Colab oturumu tokenı runtime sırasında üretir.

