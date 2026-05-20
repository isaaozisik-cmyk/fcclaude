# AstroGate v6.9.0 — Quantitative Analyst & Strategist Katmanı

Bu doküman, **v6.8.0 GitHub-only** üzerine eklenen profesyonel finansal analiz / portföy stratejisti / risk mühendisliği katmanını açıklar. Mevcut `astrogate_quant_v6.py`, `portal_app.py`, `gate_scanner_app.py` modülleri **hiç değiştirilmemiştir** — yeni katman bunların üzerine **toplamsal (additive)** çalışır.

---

## 1. Genel Mimari

```
                ┌───────────────────────────────────────────┐
                │   Mevcut v6.8 katmanı (DEĞİŞTİRİLMEDİ)    │
                │   • OKX 6000 pair tam census              │
                │   • LOB spoofing, NPI                     │
                │   • strategy / hazard / liquidity score   │
                └────────────────────┬──────────────────────┘
                                     │
                                     ▼
        ┌────────────────────────────────────────────────────────┐
        │            v6.9.0 Yeni Quant Katmanı                   │
        │                                                        │
        │  ┌──────────────────────┐   ┌──────────────────────┐   │
        │  │ analyst_v1           │   │ regime_v1            │   │
        │  │ MTF + edge + risk-adj│   │ vol + trend + BTC.D  │   │
        │  └─────────┬────────────┘   └─────────┬────────────┘   │
        │            │                          │                │
        │            ▼                          ▼                │
        │  ┌──────────────────────┐   ┌──────────────────────┐   │
        │  │ strategist_v1        │   │ risk_engine_v1       │   │
        │  │ Kelly + VolTgt + Risk│   │ VaR/CVaR + stres     │   │
        │  └─────────┬────────────┘   └─────────┬────────────┘   │
        │            │                          │                │
        │            └──────────┬───────────────┘                │
        │                       ▼                                │
        │            ┌──────────────────────┐                    │
        │            │   fusion_v2          │                    │
        │            │   v6.8 + analyst +   │                    │
        │            │   regime → karar     │                    │
        │            └──────────────────────┘                    │
        │                                                        │
        │  ┌──────────────────────┐                              │
        │  │ backtest_v1          │  (ofline doğrulama)          │
        │  └──────────────────────┘                              │
        └────────────────────────────────────────────────────────┘
```

---

## 2. Modüller

### 2.1 `astrogate_analyst_v1.py` — Çok-zaman-dilimli analist motoru
- **Sınıflar:** `AnalystEngine`, `AnalystConfig`, `AnalystReport`, `TimeframeSignal`
- **Göstergeler:** EMA, RSI, ATR, Bollinger %B, ADX, OBV, Anchored VWAP
- **Risk-ayarlı metrikler:** Sharpe, Sortino, Max Drawdown, Calmar
- **MTF konfluans:** 15m (0.15) + 1h (0.40) + 4h (0.30) + 1d (0.15)
- **Composite score formülü:**
  - 35% MTF + 25% edge + 25% risk-ayarlı + 15% hacim profili
- **Çıktı:** `bias` ∈ {long, short, neutral}, `composite_score` [0,100], `confidence` [0,1], Türkçe `notes_tr`

```python
from astrogate_analyst_v1 import AnalystEngine, AnalystConfig

eng = AnalystEngine(AnalystConfig())
rep = eng.analyze_symbol(
    symbol="BTC/USDT",
    ohlcv_by_tf={"15m": df15, "1h": df1h, "4h": df4h, "1d": df1d},
)
print(rep.bias, rep.composite_score, rep.notes_tr)
```

### 2.2 `astrogate_strategist_v1.py` — Portföy stratejisti
- **Sınıflar:** `StrategistEngine`, `StrategistConfig`, `PositionPlan`, `PortfolioPlan`
- **Position sizing** (karma):
  - 40% Kelly (cap'li, fractional)
  - 40% Vol-targeted (yıllık %40 hedef)
  - 20% Fixed-risk (işlem başı %0.5)
- **Risk profili çarpanları:** conservative=0.55, balanced=1.00, aggressive=1.45
- **Korelasyon:** matris, ortalama çift korelasyon, **union-find** ile yüksek-korelasyon kümeleri (eşik 0.75)
- **Konsantrasyon limitleri:** tek pozisyon ≤ %15, toplam gross ≤ %100, max 10 pozisyon
- **HHI** konsantrasyon endeksi + tahmini portföy yıllık vol

```python
from astrogate_strategist_v1 import (
    StrategistEngine, StrategistConfig, build_portfolio_from_analyst_reports
)

plan = build_portfolio_from_analyst_reports(
    reports=[rep1, rep2, rep3],
    returns_by_symbol={"BTC/USDT": ret_btc, "ETH/USDT": ret_eth, ...},
    config=StrategistConfig(risk_profile="balanced"),
)
print(plan.positions, plan.total_gross_weight, plan.hhi)
```

### 2.3 `astrogate_risk_engine_v1.py` — Risk metrikleri ve stres testi
- **Sınıflar:** `RiskEngine`, `RiskConfig`, `RiskReport`, `VaRResult`, `StressResult`
- **VaR/CVaR 3 yöntem:** historical, parametric (Acklam normal CDF ters fonksiyonu), Monte Carlo (10k path bootstrap)
- **Risk-of-ruin:** Monte Carlo simülasyon
- **Stres senaryoları:**
  - `stress_flash_crash`: BTC −%30, beta 1.10, +%2 slippage
  - `stress_sustained_drawdown`: −%50 / 30 gün
  - `stress_funding_spike`: %30 yıllık fonlama, 7 gün
  - `stress_liquidity_withdrawal`: %5 slippage
- **Şiddet etiketleri:** minor / moderate / severe / critical

### 2.4 `astrogate_regime_v1.py` — Piyasa rejimi tespiti
- **Volatilite rejimi:** thresholds 0.40 / 0.90 / 1.50 yıllık → low/normal/high/extreme
- **Trend rejimi:** ADX>22 + EMA21 eğimi → uptrend / downtrend / range
- **BTC.D rejimi:** rising / falling / flat / unknown
- **Composite Türkçe etiket** örn: `"yükseliş trendi + normal volatilite; BTC dominance düşüyor"`

### 2.5 `astrogate_backtest_v1.py` — Vektörel backtester
- **Sinyal gecikmesi:** 1 bar (look-ahead bias yok)
- **Maliyetler:** commission 5bps + slippage 5bps
- **Metrikler:** Total Return, CAGR, Sharpe, Sortino, Calmar, Max DD, Win Rate, Profit Factor, Expectancy, Max Consecutive Loss, Avg Bars Held
- **Walk-forward** ve **Monte Carlo** trade resampling (5k path)
- **Hazır sinyaller:** `signal_from_ema_cross`, `signal_from_rsi_reversal`

### 2.6 `astrogate_fusion_v2.py` — Karar füzyon katmanı
v6.8 skorlarını + yeni quant katmanını + rejim hizasını birleştirir.

- **Füzyon ağırlıkları:** 35% v6.8_strategy + 45% analyst_composite + 20% regime_alignment
- **Geçit eşikleri (gates):**
  - v6.8 strategy_score ≥ 68
  - v6.8 hazard_score ≤ 62
  - v6.8 liquidity_score ≥ 30
  - analyst_composite ≥ 60
  - analyst_confidence ≥ 0.40
- **Karar eşikleri:** `go` ≥ 72 / `wait` ≥ 55 / aksi → `pass`
- **Rejim hizalama matrisi:** uptrend+long=78, uptrend+short=28, downtrend+long=22, downtrend+short=75, range+nötr=55 (yüksek volatilitede ceza)

---

## 3. Tipik pipeline (uçtan uca)

```python
# 1. v6.8 tarayıcısından her sembol için strategy/hazard/liquidity skorları geliyor
v68_scores_by_symbol = {...}  # mevcut portal_app çıktısı

# 2. Analist raporu üret (MTF OHLCV ile)
analyst = AnalystEngine()
reports = analyst.batch_analyze(ohlcv_lookup)

# 3. Portföy planı çıkar (Kelly + VolTgt + FixedRisk karma)
strategist = StrategistEngine(StrategistConfig(risk_profile="balanced"))
portfolio = strategist.build_portfolio(reports, returns_by_symbol)

# 4. Risk metriklerini hesapla
risk = RiskEngine()
risk_report = risk.analyze_portfolio(
    portfolio_returns=port_ret,
    capital_usd=100_000,
    btc_returns=ret_btc,
)

# 5. Rejim tespiti
regime = RegimeEngine()
regime_report = regime.analyze(btc_ohlcv_1d, btcd_series=btcd_1d)

# 6. Karar füzyonu (v6.8 + analyst + regime)
fusion = FusionEngine()
fused = fusion.decide_portfolio(
    v68_scores_by_symbol=v68_scores_by_symbol,
    analyst_reports={r.symbol: r for r in reports},
    regime_report=regime_report,
    portfolio_plan=portfolio,
)

for d in fused.symbol_decisions:
    print(d.symbol, d.decision, d.fused_score, d.rationale_tr)
```

---

## 4. `portal_app.py` Entegrasyon Notları

`portal_app.py` dosyasını **değiştirmeden** yeni bir endpoint eklemek için:

```python
# portal_app.py'a eklenebilecek opsiyonel route (örnek):
from astrogate_fusion_v2 import FusionEngine
from astrogate_analyst_v1 import AnalystEngine
# ...

@app.route("/api/v69/fused_decisions")
def fused_decisions():
    # mevcut v6.8 cache'ten skorları al
    v68 = load_latest_scanner_snapshot()
    ohlcv = load_mtf_ohlcv_cache()
    analyst = AnalystEngine()
    reports = analyst.batch_analyze(ohlcv)
    fusion = FusionEngine()
    fused = fusion.decide_portfolio(v68, {r.symbol: r for r in reports}, ...)
    return jsonify([d.to_dict() for d in fused.symbol_decisions])
```

Tüm dataclass'lar `.to_dict()` döndürür → doğrudan JSON serialize edilebilir.

---

## 5. Bağımlılıklar

Sadece **numpy** ve **pandas** — `requirements.txt` değişmiyor. scikit-learn, scipy, statsmodels gerekmez.

---

## 6. Test

```bash
cd astrogate_insight_portal
python tests/test_analyst_strategist.py
```

10 smoke testi geçer (gösterge sınırları, analist, stratejist, korelasyon, VaR, risk-of-ruin, rejim, backtest, füzyon end-to-end).
