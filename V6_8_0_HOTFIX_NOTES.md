# AstroGate v6.8.0 Hotfix — Resilient Full-Market Scan

Bu sürüm, Colab portalında görülen **"veri bekliyor → hata"** davranışını düzeltmek için hazırlanmıştır.

## Ana sebep
v6.7.0 akışında 6000 hedefli full-market scan aynı HTTP isteğinde çok ağır çalışabiliyordu:

- tüm market ticker/instrument listesi,
- 4 timeframe candle analizi,
- yüzlerce pair için orderbook,
- LOB history snapshot döngüsü.

Colab + Cloudflare Quick Tunnel bu kadar uzun süren tek HTTP isteğinde zaman aşımına veya kopmaya yatkındır.

## Çözüm
v6.8.0 taramayı iki kavrama ayırır:

1. **Full-market coverage**: OKX/Gate.io ticker + instrument census. Filtreye uyan tüm USDT spot pairler `market_scan_candidates` içinde tutulur.
2. **Heavy enrichment**: Candle / orderbook / LOB katmanı bütçelidir ve tüm 6000 hedefe aynı istekte uygulanmaz.

Böylece portal hızlı yanıt verir, CSV tüm market census satırlarını içerir ve READY/WATCH sayıları market kapsamı sanılmaz.

## Varsayılanlar

```json
{
  "ASTROGATE_QUANT_V6_EXCHANGE": "okx",
  "ASTROGATE_QUANT_V6_MAX_PAIRS": 6000,
  "ASTROGATE_QUANT_V6_DEEP_LIMIT": 0,
  "ASTROGATE_FULLMARKET_CANDLE_ENRICH_LIMIT": 0,
  "ASTROGATE_FULLMARKET_CANDIDATE_BUILD_LIMIT": 240,
  "ASTROGATE_LOB_HISTORY_ENABLED": false
}
```

## Beklenen portal metrikleri

- `tickers_received`: borsadan gelen toplam ticker.
- `stage1_universe_passed`: stable/leveraged/ETF filtrelerinden geçen uygun USDT spot evreni.
- `stage2_fast_analyzed`: full-market ticker census satırları; bu sayı artık 108'e takılmamalı.
- `technical_candle_analyzed`: opsiyonel candle enrichment sayısı.
- `stage3_orderbook_analyzed`: full-market modunda varsayılan 0.

## Neden orderbook full-market modda kapalı?

LOB history, her deep pair için çoklu snapshot + bekleme süresi demektir. 240 deep pair × 20 snapshot × 0.5s tek HTTP isteğinde pratik değildir. Deep LOB için pair detail veya düşük `max_pairs` kullanılmalıdır.
