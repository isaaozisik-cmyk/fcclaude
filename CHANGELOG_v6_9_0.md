# AstroGate Changelog — v6.9.0

**Sürüm:** v6.9.0-quant-analyst-strategist
**Tarih:** 2026-05-20
**Önceki sürüm:** v6.8.0-github-only

---

## Yenilikler (Additive — mevcut v6.8 katmanı korundu)

### Yeni Modüller
| Dosya | Amaç |
|---|---|
| `astrogate_analyst_v1.py` | Çok-zaman-dilimli (15m/1h/4h/1d) analist motoru. MTF konfluans, edge tespiti, risk-ayarlı metrikler (Sharpe/Sortino/Calmar), composite skor. |
| `astrogate_strategist_v1.py` | Portföy stratejisti. Kelly + Vol-Target + Fixed-Risk karma sizing, korelasyon kümeleme, HHI konsantrasyon, risk profili çarpanları. |
| `astrogate_risk_engine_v1.py` | VaR/CVaR (historical/parametric/Monte Carlo), risk-of-ruin, 4 stres senaryosu (flash crash, sustained DD, funding spike, liquidity withdrawal). |
| `astrogate_regime_v1.py` | Volatilite + trend + BTC dominance rejim tespiti, Türkçe composite etiket. |
| `astrogate_backtest_v1.py` | Vektörel backtester (lag=1bar, 5+5bps maliyet), walk-forward, Monte Carlo trade resampling. |
| `astrogate_fusion_v2.py` | Karar füzyon katmanı: v6.8 skorları + analyst composite + regime alignment → go/wait/pass kararı. |

### Yeni testler
- `tests/test_analyst_strategist.py` → 10 smoke testi (göstergeler, analist, stratejist, korelasyon, VaR, risk-of-ruin, rejim, backtest, füzyon end-to-end).

### Dokümantasyon
- `ANALYST_STRATEGIST_README.md` → modüllerin Türkçe kullanım rehberi, pipeline örneği, `portal_app.py` entegrasyon notları.

---

## Değişiklik YAPILMAYAN Dosyalar
- `astrogate_quant_v6.py` ✅ değişmedi
- `portal_app.py` ✅ değişmedi
- `gate_scanner_app.py` ✅ değişmedi
- `run_colab_bg.py` ✅ değişmedi
- `scanner_config.json` ✅ değişmedi
- `requirements.txt` ✅ değişmedi (numpy + pandas zaten mevcut)

---

## Notebook Değişiklikleri (`AstroGate_v6_9_0_GitHub_Quant_Upgrade.ipynb`)

1. **Cell 1** — GitHub clone (aynı) + yeni quant modüllerini ZIP'ten kopyalama adımı eklendi.
2. **Cell 2** — Config: `ASTROGATE_DECISION_ENGINE_VERSION` → "v6.9.0-fusion-analyst-strategist".
3. **Cell 3** — Bağımlılıklar (değişmedi).
4. **Cell 4** — Portal + tunnel başlatma (değişmedi, sadece versiyon etiketi güncellendi).
5. **YENİ Cell 5** — Smoke testi çalıştırma (`tests/test_analyst_strategist.py`).
6. **YENİ Cell 6** — Analist + Stratejist + Risk + Füzyon demo (sentetik OHLCV ile).
7. **YENİ Cell 7** — Backtest demo (EMA cross stratejisi).
8. **YENİ Cell 8** — Sonuçları pandas DataFrame olarak görüntüleme.

---

## Skor formülleri özeti

**Analyst composite:**
```
composite = 35% MTF_confluence + 25% edge + 25% risk_adjusted + 15% volume_profile
```

**Strategist blended sizing:**
```
weight = 0.40 * kelly_capped + 0.40 * vol_targeted + 0.20 * fixed_risk
       (×) risk_profile_multiplier (0.55 / 1.00 / 1.45)
```

**Fusion fused_score:**
```
fused = 35% v68_strategy + 45% analyst_composite + 20% regime_alignment
gates:
  v68_strategy ≥ 68, v68_hazard ≤ 62, v68_liquidity ≥ 30
  analyst_composite ≥ 60, analyst_confidence ≥ 0.40
decision: go≥72 / wait≥55 / else pass
```

---

## Doğrulama
```
✓ Tüm 10 test geçti.
```

Çalıştırma:
```bash
cd astrogate_insight_portal
python tests/test_analyst_strategist.py
```
