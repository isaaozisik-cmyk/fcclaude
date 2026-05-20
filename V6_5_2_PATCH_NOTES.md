# AstroGate v6.5.2 Colab Decision Fusion Patch

Bu paket, yuklenen quant review metnindeki oncelikli bulgulara gore guncellendi.

## Degisiklikler

- Hard-veto zinciri, rejime kosullu Bayesian log-odds karar fuzyonu ile degistirildi.
- `enhanced_spoofing_score >= 84` gibi snapshot kaynakli tek-metrik red davranisi kaldirildi.
- Snapshot orderbook wall/asimetri sinyalleri `liquidity_skew_score` / `snapshot_spoofing_proxy_score` olarak raporlanir; gercek spoofing kabul edilmez.
- `enhanced_spoofing_score` yalnizca LOB time-series spoofing intensity verisi varsa doldurulur; aksi halde `None` kalir.
- Orderbook yoksa microstructure alanlari explicit unavailable olur, `microstructure_weight=0.0`, `microstructure_reliable=False` ve UI/CSV uyari alanlari doldurulur.
- Liquidity gate artik sadece veri butunlugu ve asiri execution riski icin hard block uygular; zayif lead-lag, Granger, entropy, liquidity-skew ve inventory riskleri posterior penalty'dir.
- Karar esikleri rejim kosulludur: trend rejiminde AL esigi yumusar, shock/range/risk-off rejimlerinde daha secici hale gelir.
- Counterfactual explainability alanlari karar paketine eklenir.

## Not

Bu Colab paketi gercek LOB time-series veya etiketli Wyckoff egitim seti olmadan calisir. Bu nedenle supervised Wyckoff transformer ve gercek spoofing event detector mimarisi icin gerekli veri toplama katmanlari bu patch'te simule edilmemis, guvenli fallback davranisi uygulanmistir.
