# AstroGate Adaptive Quant Terminal v6.8.0 Resilient OKX Full-Market GitHub Build

Bu repo Google Colab tarafında **GitHub'dan doğrudan çekilerek** çalıştırılmak üzere güncellenmiştir. Gömülü ZIP/base64 proje paketi yoktur; Colab notebook ilk hücrede bu repoyu klonlar, sonraki hücrelerde config ve portalı başlatır.

## v6.8.0 ana değişiklikleri

- Varsayılan market kaynağı: **OKX Spot**.
- Gate.io Spot ve Auto fallback: **OKX -> Gate.io** korunur.
- Binance TR opsiyonel kalır; HTTP 451/bloklanma durumunda varsayılan akışı bozmaz.
- Hedef tarama evreni: `6000` pair veya borsanın/filtrelerin döndürdüğü en yakın uygun USDT spot evreni.
- Leveraged/ETF tokenlar dışlanır: `BULL`, `BEAR`, `2L`, `2S`, `3L`, `3S`, `5L`, `5S`, `UP`, `DOWN`, `HALF`, `HEDGE`, `MOON`, `ETF`.
- Scanner Funnel tarafındaki 96/108/420 benzeri otomatik cap davranışı bypass edildi: original scanner `pair_scan_mode=all` ve `pair_scan_limit=6000` ile çalışır.
- Kontrol Paneli -> Tarama parametreleri bölümünde OKX açıkça seçilebilir hale getirildi.
- Hero/üst açıklama alanı sadeleştirildi: **Playbook KPI ve Scanner Funnel**.
- `READY/WATCH` sayıları artık market kapsamı değildir; karar kovalarıdır. Market kapsamı ayrıca `tickers_received`, `stage1_universe_passed`, `stage2_fast_analyzed`, `stage3_orderbook_analyzed`, `full_market_export_rows` gibi metriklerle raporlanır.

## Quant karar motoru

- Çoklu hard-veto zinciri yerine probabilistic/log-odds decision fusion kullanılır.
- Snapshot orderbook asimetrisi cezalandırıcı spoofing kanıtı değildir; `liquidity_skew_score` ve `snapshot_spoofing_proxy_score` olarak raporlanır.
- LOB time-series katmanı REST snapshot penceresiyle çalışır: varsayılan `20` snapshot x `0.5s` ~= `10s` gözlem. Public REST aggregate snapshot kullandığı için gerçek order_id lifecycle kanıtı yerine sınırlı book-pressure/time-series sinyali olarak yorumlanmalıdır.
- Orderbook veya mikro-yapı verisi yoksa silent default 50 skorlar karar kanıtı gibi kullanılmaz; `microstructure_reliable`, `microstructure_weight`, `microstructure_warning` alanları görünürdür.
- Karar mantığı rejim-koşullu eşiklerle çalışır.
- Wyckoff katmanı supervised model varmış gibi gösterilmez; sequence/probabilistic, supervised-ready rule-confidence yapısı olarak raporlanır.
- Playbook-specific quick backtest filtreleri ve counterfactual açıklama alanları korunur.

## Güvenlik

Varsayılan mod paper/testtir. Canlı emir gönderme kilitlidir.

- `COLAB_FORCE_EXECUTION_MODE = paper`
- `COLAB_ALLOW_LIVE_TRADING = false`
- Public GitHub'a gerçek API key veya Colab token commit edilmemelidir.
- `scanner_config.json` içindeki `COLAB_API_TOKEN` boş bırakılmıştır; Colab runtime sırasında otomatik üretilir.

## Ana endpointler

- `/portal` — trading cockpit.
- `/api/portal/summary` — scanner + quant özet.
- `/api/trigger-scan?profile=full` — original scanner full-market scan tetikler.
- `/api/quant-v6/direct-scan` — OKX/Gate.io/Binance TR public REST direct scan.
- `/api/quant-v6/snapshot.csv` — quant aday ve market radar CSV çıktısı.
- `/api/quant-v6/watchlist` — watchlist planı.
- `/api/quant-v6/pair-analysis` — tek pair analiz.

## Lokal doğrulama

```bash
python -m py_compile astrogate_quant_v6.py portal_app.py gate_scanner_app.py run_colab.py run_colab_bg.py colab_self_test.py
python colab_self_test.py
```

Beklenen sürüm çıktısı:

```text
quant_version: v6.8.0-resilient-fullmarket-census
```

## Colab akışı

1. Notebook 1. hücre: GitHub repo klonlanır.
2. Notebook 2. hücre: config yazılır; runtime token üretilir; v6.8.0 config değerleri environment'a basılır.
3. Notebook 3. hücre: `requirements.txt` bağımlılıkları kurulur.
4. Portal hücresi: FastAPI/uvicorn portalı başlatılır.
5. Tünel hücresi: Cloudflare Quick Tunnel veya fallback link üretir.


## v6.8.0 Hotfix

Colab portalındaki full-market direct scan artık 6000 hedefli marketi önce ticker/instrument census olarak tarar. Candle ve LOB işlemleri tüm markete aynı HTTP isteğinde uygulanmaz; bu sayede "veri bekliyor → hata" timeout davranışı azaltılır. CSV `market_scan_candidates` üzerinden filtreye uyan tüm market census satırlarını verir.
