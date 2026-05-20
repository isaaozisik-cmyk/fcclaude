# AstroGate v6.8.0 GitHub-Only Colab Kullanımı

Bu sürümde Colab notebook proje kodunu notebook içine base64/ZIP olarak gömmez. İlk hücre doğrudan GitHub reposunu klonlar:

```python
REPO_URL = "https://github.com/isaaozisik-cmyk/fb.git"
```

## Hücre sırası

1. GitHub'dan projeyi çek.
2. v6.8.0 resilient OKX full-market config değerlerini yaz.
3. Bağımlılıkları kur.
4. Smoke test çalıştır.
5. Portalı arka planda başlat.
6. Public web tünelini başlat.
7. Portalda `OKX 6000 USDT Scan` veya `Quant v6 Direct Scan` kullan.

## Varsayılanlar

- Veri kaynağı: OKX Spot.
- Quote: USDT.
- Hedef evren: 6000 pair veya filtreye uyan en yakın uygun evren.
- Deep LOB limiti: 240; bu sadece ağır orderbook/LOB enrichment sınırıdır, market evreni sınırı değildir.
- Paper/test mode aktiftir; canlı emir kilitlidir.

## Önemli not

`READY`, `WATCH`, `RISK` ve `AVOID` sayıları kaç pair tarandığını değil, taranan evrenden karar kovalarına düşen adayları gösterir. Gerçek kapsam metrikleri Scanner Funnel ve full-market coverage alanlarında ayrıca raporlanır.

