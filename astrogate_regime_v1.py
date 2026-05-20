"""
astrogate_regime_v1.py
======================
AstroGate Piyasa Rejim Tespit Motoru — v1.0
(v6.9.0 sürümü için yeni eklenen modül)

Piyasa rejimi, sinyallerin nasıl yorumlanacağını belirleyen kritik bir
bağlam katmanıdır. Aynı sinyal, trend rejiminde "trend follow", aralık
rejiminde "mean reversion" gibi farklı şekilde okunmalıdır.

Bu modül:
  • Volatilite rejimi (low/normal/high/extreme)
  • Trend rejimi (uptrend/downtrend/range) — ADX ve EMA eğimi tabanlı
  • BTC dominance rejimi (yükseliyor/düşüyor/yatay)
  • Bileşik rejim etiketi + Türkçe gerekçe

Sadece NumPy/Pandas kullanır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Veri sınıfları
# ---------------------------------------------------------------------------

@dataclass
class RegimeReport:
    timestamp: Optional[str]
    volatility_regime: str         # low/normal/high/extreme
    trend_regime: str              # uptrend/downtrend/range
    btc_dominance_regime: str      # rising/falling/flat/unknown
    composite_label_tr: str        # tek satır özet
    confidence: float              # 0..1
    diagnostics: Dict[str, float] = field(default_factory=dict)
    notes_tr: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class RegimeConfig:
    # Volatilite eşikleri (yıllıklandırılmış std)
    vol_low: float = 0.40
    vol_high: float = 0.90
    vol_extreme: float = 1.50
    # Trend
    adx_trend_threshold: float = 22.0
    ema_slope_threshold: float = 0.0008    # bar başına eğim eşiği
    # BTC dominance
    dom_window: int = 30
    dom_change_threshold: float = 0.01     # %1 mutlak değişim → "değişiyor"


# ---------------------------------------------------------------------------
# Rejim tespit fonksiyonları
# ---------------------------------------------------------------------------

def detect_volatility_regime(returns: pd.Series, cfg: RegimeConfig,
                             periods_per_year: float = 24 * 365) -> Tuple[str, float]:
    """Son 100 mum (varsa) üzerinde yıllıklandırılmış std → rejim etiketi."""
    r = returns.dropna()
    if len(r) < 20:
        return "normal", 0.0
    window = r.iloc[-min(100, len(r)):]
    ann_vol = float(window.std(ddof=0) * math.sqrt(periods_per_year))
    if ann_vol < cfg.vol_low:
        return "low", ann_vol
    if ann_vol < cfg.vol_high:
        return "normal", ann_vol
    if ann_vol < cfg.vol_extreme:
        return "high", ann_vol
    return "extreme", ann_vol


def detect_trend_regime(close: pd.Series, high: pd.Series, low: pd.Series,
                        cfg: RegimeConfig) -> Tuple[str, Dict[str, float]]:
    """ADX > eşik VE EMA21 eğimi pozitif/negatif → trend; aksi takdirde range."""
    if len(close) < 50:
        return "range", {"adx": 0.0, "ema_slope": 0.0}

    # ADX hesabı (yerel — analist modülünden bağımsız tutuyoruz)
    from astrogate_analyst_v1 import adx, ema
    adx_val = float(adx(high, low, close, 14).iloc[-1])
    e21 = ema(close, 21)
    # Eğimi son 10 bar üzerinden lineer fit
    n = min(10, len(e21.dropna()))
    if n < 5:
        return "range", {"adx": adx_val, "ema_slope": 0.0}
    y = e21.dropna().iloc[-n:].values
    x = np.arange(n)
    slope = float(np.polyfit(x, y, 1)[0])
    # Slope'u fiyata göre normalize et
    norm_slope = slope / max(float(close.iloc[-1]), 1e-9)

    diag = {"adx": adx_val, "ema_slope": float(norm_slope)}

    if adx_val < cfg.adx_trend_threshold:
        return "range", diag
    if norm_slope > cfg.ema_slope_threshold:
        return "uptrend", diag
    if norm_slope < -cfg.ema_slope_threshold:
        return "downtrend", diag
    return "range", diag


def detect_btc_dominance_regime(dominance_series: Optional[pd.Series],
                                cfg: RegimeConfig) -> Tuple[str, float]:
    """
    BTC dominance verisi (yüzde, örn 52.3) verilirse rejimi sınıflar.
    Veri yoksa "unknown" döner.
    """
    if dominance_series is None or len(dominance_series.dropna()) < cfg.dom_window:
        return "unknown", 0.0
    s = dominance_series.dropna()
    delta = float(s.iloc[-1] - s.iloc[-cfg.dom_window])
    if delta > cfg.dom_change_threshold * 100.0:
        return "rising", delta
    if delta < -cfg.dom_change_threshold * 100.0:
        return "falling", delta
    return "flat", delta


# ---------------------------------------------------------------------------
# Rejim motoru
# ---------------------------------------------------------------------------

class RegimeEngine:
    """OHLCV + opsiyonel BTC dominance → rejim etiketi."""

    def __init__(self, config: Optional[RegimeConfig] = None):
        self.cfg = config or RegimeConfig()

    def detect(self,
               ohlcv: pd.DataFrame,
               timeframe: str = "1h",
               btc_dominance: Optional[pd.Series] = None,
               timestamp: Optional[str] = None) -> RegimeReport:
        from astrogate_analyst_v1 import _periods_per_year
        ppy = _periods_per_year(timeframe)

        close = ohlcv["close"]
        high  = ohlcv["high"]
        low   = ohlcv["low"]
        rets  = close.pct_change().dropna()

        vol_reg, ann_vol = detect_volatility_regime(rets, self.cfg, ppy)
        trend_reg, trend_diag = detect_trend_regime(close, high, low, self.cfg)
        dom_reg, dom_delta = detect_btc_dominance_regime(btc_dominance, self.cfg)

        # Güven: yeterli veri varsa yüksek
        confidence = min(1.0, len(rets) / 200.0)

        # Bileşik etiket
        composite = self._compose_label(vol_reg, trend_reg, dom_reg)

        notes = self._build_notes(vol_reg, ann_vol, trend_reg, trend_diag,
                                  dom_reg, dom_delta)

        return RegimeReport(
            timestamp=timestamp,
            volatility_regime=vol_reg,
            trend_regime=trend_reg,
            btc_dominance_regime=dom_reg,
            composite_label_tr=composite,
            confidence=float(confidence),
            diagnostics={
                "annualized_volatility": ann_vol,
                **trend_diag,
                "btc_dominance_delta": dom_delta,
            },
            notes_tr=notes,
        )

    @staticmethod
    def _compose_label(vol: str, trend: str, dom: str) -> str:
        vol_tr = {"low": "düşük volatilite", "normal": "normal volatilite",
                  "high": "yüksek volatilite", "extreme": "ekstrem volatilite"}[vol]
        trend_tr = {"uptrend": "yükseliş trendi", "downtrend": "düşüş trendi",
                    "range": "yatay aralık"}[trend]
        dom_tr = {"rising": "; BTC dominance yükseliyor",
                  "falling": "; BTC dominance düşüyor",
                  "flat": "; BTC dominance yatay",
                  "unknown": ""}[dom]
        return f"{trend_tr} + {vol_tr}{dom_tr}"

    @staticmethod
    def _build_notes(vol: str, ann_vol: float,
                     trend: str, trend_diag: Dict[str, float],
                     dom: str, dom_delta: float) -> List[str]:
        notes: List[str] = []
        adx_v = trend_diag.get("adx", 0.0)

        # Rejim → strateji eşleştirmesi
        if trend in ("uptrend", "downtrend"):
            notes.append(
                f"Trend rejimi tespit edildi (ADX={adx_v:.1f}); momentum / trend-follow "
                "stratejileri öncelikli, mean-reversion sinyallerine temkinli yaklaşın."
            )
        else:
            notes.append(
                f"Aralık rejimi (ADX={adx_v:.1f} eşiğin altında); mean-reversion / "
                "range trading uygun, breakout sinyalleri yanıltıcı olabilir."
            )

        if vol == "extreme":
            notes.append(
                f"Ekstrem volatilite (yıllık ≈ {ann_vol:.0%}); pozisyon büyüklüklerini "
                "vol-target ile yarıya indirmeyi düşünün, stop mesafelerini genişletin."
            )
        elif vol == "high":
            notes.append(
                f"Yüksek volatilite (yıllık ≈ {ann_vol:.0%}); risk başına pozisyon "
                "büyüklüğü standardın altında tutulmalı."
            )
        elif vol == "low":
            notes.append(
                f"Düşük volatilite (yıllık ≈ {ann_vol:.0%}); breakout potansiyeli "
                "yüksek, ancak yanlış kırılımlara dikkat."
            )

        if dom == "rising":
            notes.append(
                f"BTC dominance yükseliyor (Δ={dom_delta:+.2f} puan); altcoin'lerde "
                "kırılganlık artmış olabilir, BTC göreceli güçlü."
            )
        elif dom == "falling":
            notes.append(
                f"BTC dominance düşüyor (Δ={dom_delta:+.2f} puan); altcoin sezonu "
                "lehte, kalite altcoin'lerinde fırsat artmış olabilir."
            )

        return notes


__all__ = [
    "RegimeEngine", "RegimeConfig", "RegimeReport",
    "detect_volatility_regime", "detect_trend_regime",
    "detect_btc_dominance_regime",
]
