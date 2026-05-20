# AstroGate v6.6.1 patch notes

- OKX Spot artık portalın ana kontrol panelinde, sol menü kartında ve üst hızlı aksiyonlarında görünür.
- `triggerScan()` JavaScript hatası düzeltildi; portal script artık async sözdizimiyle çalışır.
- `max_pairs = 0` davranışı netleştirildi: seçili public exchange tarafından dönen tüm USDT spot evreni, kaldıraçlı/ETF/stable filtrelerinden sonra taranır.
- `deep_limit` artık UI ve JSON çıktısında açıkça sadece ağır orderbook/LOB enrichment limiti olarak anlatılır; evren limiti değildir.
- Direct scan JSON çıktısına `tickers_received_before_filters`, `universe_pairs_after_filters`, `fast_candle_analyzed_pairs`, `deep_orderbook_analyzed_pairs`, `full_market_usdt_mode` alanları eklendi.
- Portal funnel tablosu gerçek market-source ve full-market teşhislerini gösterir.
