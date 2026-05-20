"""
astrogate_analyst_v1.py
=======================
AstroGate Kantitatif Analist Motoru — v1.0
(v6.9.0 sürümü için yeni eklenen modül)

Bu modül, mevcut v6.8 tarayıcısının ürettiği OHLCV ve ticker verisini alıp
profesyonel kantitatif analist seviyesinde sinyaller üretir:

  • Çoklu zaman dilimi (MTF) konfluans skoru
  • İstatistiksel kenar (edge) metrikleri: z-skor, BB %B, RSI, ATR oranı
  • Hacim profili: anchored VWAP, OBV/VPT, hacim-fiyat divergansı
  • Risk-uyarlı getiri metrikleri: Sharpe, Sortino, Calmar, max DD

Tüm fonksiyonlar saf NumPy/Pandas — ek bağımlılık gerektirmez.
Bu modül "saf" bir kütüphanedir: I/O yapmaz, hiçbir borsayı çağırmaz,
sadece kendisine verilen veri üzerinde hesaplama yapar. Bu sayede unit
testlerle doğrulanabilir ve portal/scanner akışına temiz şekilde takılır.

Kullanım:
    from astrogate_analyst_v1 import AnalystEngine
    engine = AnalystEngine()
    report = engine.analyze_symbol(ohlcv_dict)   # {"1h": df, "4h": df, ...}
    # report -> dict; portal_app/portal_render bunu okuyabilir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------

#: Yıllık çalışma saat eşdeğeri (kripto 7/24).
HOURS_PER_YEAR = 24 * 365

#: Standart MTF sıralaması (en hızlıdan en yavaşa).
DEFAULT_TIMEFRAMES = ("15m", "1h", "4h", "1d")

#: Her bir MTF için varsayılan ağırlık. 1h ana zaman dilimi olarak ağırlıklıdır.
DEFAULT_TF_WEIGHTS: Dict[str, float] = {
    "15m": 0.15,
    "1h":  0.40,
    "4h":  0.30,
    "1d":  0.15,
}


# ---------------------------------------------------------------------------
# Veri sınıfları
# ---------------------------------------------------------------------------

@dataclass
class TimeframeSignal:
    """Tek bir zaman diliminden çıkan ham sinyal demeti."""
    timeframe: str
    trend_score: float       # [-1, +1] — negatif düşüş, pozitif yükseliş
    momentum_score: float    # [-1, +1]
    mean_reversion_score: float  # [-1, +1]; pozitif = aşırı satım, yukarı sıçrama olası
    volatility_regime: str   # "low" | "normal" | "high" | "extreme"
    confidence: float        # [0, 1] — örnek sayısı/kalite
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class AnalystReport:
    """Bir sembolün tam analist raporu."""
    symbol: str
    mtf_confluence: float            # [-1, +1] ağırlıklı yön sinyali
    edge_score: float                # [0, 100] — istatistiksel kenar gücü
    risk_adjusted_score: float       # [0, 100] — Sharpe/Sortino/DD kompoziti
    volume_profile_score: float      # [0, 100] — hacim/likidite kalitesi
    composite_score: float           # [0, 100] — yukarıdakilerin ağırlıklı toplamı
    direction_bias: str              # "long" | "short" | "neutral"
    confidence: float                # [0, 1]
    metrics: Dict[str, float]        # ham metrikler
    timeframes: List[TimeframeSignal]
    notes_tr: List[str]              # Türkçe rasyonel açıklamalar

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["timeframes"] = [asdict(s) for s in self.timeframes]
        return d


# ---------------------------------------------------------------------------
# Yardımcı göstergeler
# ---------------------------------------------------------------------------

def ema(series: pd.Series, span: int) -> pd.Series:
    """Üstel hareketli ortalama."""
    return series.ewm(span=span, adjust=False, min_periods=max(2, span // 2)).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Klasik Wilder RSI. Yetersiz veri varsa NaN doldurulur."""
    if len(close) < period + 1:
        return pd.Series(np.nan, index=close.index)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder smoothing — EMA(alpha=1/period)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def bollinger_pct_b(close: pd.Series, period: int = 20, k: float = 2.0) -> pd.Series:
    """Bollinger Band %B — fiyatın bantlar içindeki konumu (0=alt, 1=üst)."""
    ma = close.rolling(period, min_periods=period).mean()
    sd = close.rolling(period, min_periods=period).std(ddof=0)
    upper = ma + k * sd
    lower = ma - k * sd
    span = (upper - lower).replace(0.0, np.nan)
    return ((close - lower) / span).clip(lower=-0.5, upper=1.5)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder ADX — trend gücü göstergesi (0-100)."""
    up = high.diff()
    dn = -low.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([
        (high - low).abs(),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_w = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(
        alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr_w.replace(0.0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(
        alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr_w.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().fillna(0.0)


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(close.diff().fillna(0.0))
    return (direction * volume).cumsum()


def anchored_vwap(high: pd.Series, low: pd.Series, close: pd.Series,
                  volume: pd.Series, anchor_idx: int = 0) -> pd.Series:
    """Belirli bir noktadan demirlenmiş VWAP."""
    typical = (high + low + close) / 3.0
    pv = (typical * volume).iloc[anchor_idx:]
    v = volume.iloc[anchor_idx:].replace(0.0, np.nan)
    cum_pv = pv.cumsum()
    cum_v = v.cumsum()
    out = (cum_pv / cum_v)
    return out.reindex(close.index)


# ---------------------------------------------------------------------------
# Risk-uyarlı performans metrikleri
# ---------------------------------------------------------------------------

def _periods_per_year(timeframe: str) -> float:
    """'1h', '4h', '1d' gibi etiketleri yıllık örnek sayısına çevirir."""
    tf = timeframe.lower().strip()
    if tf.endswith("m"):
        m = int(tf[:-1])
        return HOURS_PER_YEAR * 60.0 / m
    if tf.endswith("h"):
        h = int(tf[:-1])
        return HOURS_PER_YEAR / h
    if tf.endswith("d"):
        d = int(tf[:-1])
        return 365.0 / d
    # Bilinmeyen -> 1h varsay
    return HOURS_PER_YEAR


def sharpe_ratio(returns: pd.Series, timeframe: str = "1h",
                 rf_annual: float = 0.0) -> float:
    """Yıllıklandırılmış Sharpe (geometrik değil — basit yaklaşım)."""
    r = returns.dropna()
    if len(r) < 8 or r.std(ddof=0) == 0:
        return 0.0
    ppy = _periods_per_year(timeframe)
    rf_per_period = rf_annual / ppy
    excess = r - rf_per_period
    return float(excess.mean() / r.std(ddof=0) * math.sqrt(ppy))


def sortino_ratio(returns: pd.Series, timeframe: str = "1h",
                  rf_annual: float = 0.0) -> float:
    """Yıllıklandırılmış Sortino — yalnızca downside std."""
    r = returns.dropna()
    if len(r) < 8:
        return 0.0
    ppy = _periods_per_year(timeframe)
    rf_per_period = rf_annual / ppy
    excess = r - rf_per_period
    downside = excess.clip(upper=0.0)
    dd_std = math.sqrt((downside ** 2).mean())
    if dd_std == 0:
        return 0.0
    return float(excess.mean() / dd_std * math.sqrt(ppy))


def max_drawdown(prices: pd.Series) -> float:
    """En büyük düşüş (negatif kesir, örn. -0.32 = %32 düşüş)."""
    p = prices.dropna()
    if len(p) < 2:
        return 0.0
    roll_max = p.cummax()
    dd = (p / roll_max) - 1.0
    return float(dd.min())


def calmar_ratio(returns: pd.Series, prices: pd.Series,
                 timeframe: str = "1h") -> float:
    """Yıllık getiri / |max drawdown|."""
    r = returns.dropna()
    if len(r) < 8:
        return 0.0
    ppy = _periods_per_year(timeframe)
    ann_ret = (1.0 + r.mean()) ** ppy - 1.0
    mdd = abs(max_drawdown(prices))
    if mdd < 1e-9:
        return 0.0
    return float(ann_ret / mdd)


# ---------------------------------------------------------------------------
# Çekirdek analist motoru
# ---------------------------------------------------------------------------

@dataclass
class AnalystConfig:
    """Analist motoru için yapılandırma."""
    timeframes: Tuple[str, ...] = DEFAULT_TIMEFRAMES
    tf_weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_TF_WEIGHTS))
    ema_fast: int = 21
    ema_slow: int = 55
    bb_period: int = 20
    bb_k: float = 2.0
    rsi_period: int = 14
    atr_period: int = 14
    adx_period: int = 14
    risk_free_annual: float = 0.0
    # Kompozit skorda her bileşenin ağırlığı
    composite_weights: Mapping[str, float] = field(default_factory=lambda: {
        "mtf_confluence": 0.35,
        "edge_score":     0.25,
        "risk_adjusted":  0.25,
        "volume_profile": 0.15,
    })


class AnalystEngine:
    """OHLCV verisini alır, çok-zaman dilimli kantitatif rapor üretir."""

    def __init__(self, config: Optional[AnalystConfig] = None):
        self.cfg = config or AnalystConfig()

    # ---- Tek zaman dilimi sinyali ----
    def _analyze_one_timeframe(self, df: pd.DataFrame, tf: str) -> TimeframeSignal:
        df = self._ensure_ohlcv(df)
        close = df["close"]
        high  = df["high"]
        low   = df["low"]
        volume = df["volume"]

        # Yeterli veri var mı?
        min_needed = max(self.cfg.ema_slow, self.cfg.bb_period, self.cfg.adx_period * 2)
        confidence = float(min(1.0, max(0.0, (len(df) - min_needed) / max(min_needed, 1))))

        if len(df) < min_needed:
            return TimeframeSignal(
                timeframe=tf,
                trend_score=0.0, momentum_score=0.0, mean_reversion_score=0.0,
                volatility_regime="normal",
                confidence=confidence,
                diagnostics={"n_bars": float(len(df))},
            )

        # ---- Trend bileşeni: EMA21 vs EMA55 ----
        e_fast = ema(close, self.cfg.ema_fast).iloc[-1]
        e_slow = ema(close, self.cfg.ema_slow).iloc[-1]
        last   = float(close.iloc[-1])
        # tan-h ile normalize: çok büyük açıklıkları sıkıştır
        trend_raw = (e_fast - e_slow) / max(e_slow, 1e-9)
        trend_score = float(math.tanh(trend_raw * 25.0))  # ~±1 doygunluk

        # ---- Trend gücü: ADX (büyütücü olarak) ----
        adx_val = float(adx(high, low, close, self.cfg.adx_period).iloc[-1])
        trend_strength = min(1.0, adx_val / 40.0)  # 0..1
        trend_score *= (0.55 + 0.45 * trend_strength)  # ADX zayıfsa trend sinyalini azalt

        # ---- Momentum: RSI - 50 + fiyat momentumu ----
        rsi_val = float(rsi(close, self.cfg.rsi_period).iloc[-1])
        momentum_rsi = (rsi_val - 50.0) / 50.0  # -1..1
        # Son 10 mum getiri momentum
        if len(close) >= 11:
            mom_ret = (last / float(close.iloc[-10]) - 1.0)
        else:
            mom_ret = 0.0
        momentum_price = math.tanh(mom_ret * 15.0)
        momentum_score = float(0.6 * momentum_rsi + 0.4 * momentum_price)

        # ---- Mean reversion: BB %B sapması ----
        bbp = float(bollinger_pct_b(close, self.cfg.bb_period, self.cfg.bb_k).iloc[-1])
        # %B>1 → aşırı alım, %B<0 → aşırı satım. Pozitif = aşağıdan yukarı dönüş bekleniyor.
        if math.isnan(bbp):
            mean_rev = 0.0
        else:
            if bbp < 0.0:
                mean_rev = min(1.0, (0.0 - bbp) * 2.0)
            elif bbp > 1.0:
                mean_rev = -min(1.0, (bbp - 1.0) * 2.0)
            else:
                # bant içinde — küçük sinyal
                mean_rev = (0.5 - bbp) * 0.4
        mean_rev = float(mean_rev)

        # ---- Volatilite rejimi: ATR/Fiyat oranı ----
        atr_val = float(atr(high, low, close, self.cfg.atr_period).iloc[-1])
        atr_ratio = atr_val / max(last, 1e-9)
        # Kripto için kabaca: <0.5% düşük, 0.5-1.5% normal, 1.5-3% yüksek, >3% ekstrem
        if   atr_ratio < 0.005: vol_regime = "low"
        elif atr_ratio < 0.015: vol_regime = "normal"
        elif atr_ratio < 0.030: vol_regime = "high"
        else:                   vol_regime = "extreme"

        diagnostics = {
            "ema_fast": float(e_fast),
            "ema_slow": float(e_slow),
            "adx": adx_val,
            "rsi": rsi_val,
            "bb_pct_b": bbp,
            "atr_ratio": float(atr_ratio),
            "last_close": last,
            "n_bars": float(len(df)),
        }

        return TimeframeSignal(
            timeframe=tf,
            trend_score=trend_score,
            momentum_score=momentum_score,
            mean_reversion_score=mean_rev,
            volatility_regime=vol_regime,
            confidence=confidence,
            diagnostics=diagnostics,
        )

    # ---- Ana giriş ----
    def analyze_symbol(self,
                       ohlcv_by_tf: Mapping[str, pd.DataFrame],
                       symbol: str = "?") -> AnalystReport:
        """
        ohlcv_by_tf: {"1h": dataframe, "4h": dataframe, ...}
        Her dataframe ['open','high','low','close','volume'] içermeli.
        """
        signals: List[TimeframeSignal] = []
        for tf in self.cfg.timeframes:
            df = ohlcv_by_tf.get(tf)
            if df is None or len(df) == 0:
                continue
            signals.append(self._analyze_one_timeframe(df, tf))

        if not signals:
            return AnalystReport(
                symbol=symbol,
                mtf_confluence=0.0, edge_score=0.0, risk_adjusted_score=0.0,
                volume_profile_score=0.0, composite_score=0.0,
                direction_bias="neutral", confidence=0.0,
                metrics={}, timeframes=[],
                notes_tr=["Yeterli OHLCV verisi yok; analist raporu üretilemedi."],
            )

        # ---- MTF konfluans ----
        mtf_confluence, dir_bias = self._mtf_confluence(signals)

        # ---- Edge skoru (istatistiksel kenar) ----
        edge_score = self._edge_score(signals)

        # ---- Risk-uyarlı skor — birincil TF üzerinde hesapla ----
        primary_tf = self._pick_primary_tf(ohlcv_by_tf)
        primary_df = self._ensure_ohlcv(ohlcv_by_tf[primary_tf])
        risk_adj_score, ra_metrics = self._risk_adjusted_score(primary_df, primary_tf)

        # ---- Hacim profili ----
        vp_score, vp_metrics = self._volume_profile_score(primary_df)

        # ---- Kompozit ----
        w = self.cfg.composite_weights
        composite = (
            self._scale_pm1_to_100(mtf_confluence) * w["mtf_confluence"]
            + edge_score                            * w["edge_score"]
            + risk_adj_score                        * w["risk_adjusted"]
            + vp_score                              * w["volume_profile"]
        )
        composite = float(max(0.0, min(100.0, composite)))

        # Güven: zaman dilimlerinin ortalama güveni
        avg_conf = float(np.mean([s.confidence for s in signals]))

        metrics = {
            "mtf_confluence_raw": float(mtf_confluence),
            **{f"ra_{k}": float(v) for k, v in ra_metrics.items()},
            **{f"vp_{k}": float(v) for k, v in vp_metrics.items()},
        }

        notes = self._build_notes_tr(symbol, signals, mtf_confluence, dir_bias,
                                     edge_score, risk_adj_score, vp_score, composite)

        return AnalystReport(
            symbol=symbol,
            mtf_confluence=float(mtf_confluence),
            edge_score=float(edge_score),
            risk_adjusted_score=float(risk_adj_score),
            volume_profile_score=float(vp_score),
            composite_score=composite,
            direction_bias=dir_bias,
            confidence=avg_conf,
            metrics=metrics,
            timeframes=signals,
            notes_tr=notes,
        )

    # ---- Alt-hesaplamalar ----
    def _mtf_confluence(self, signals: Sequence[TimeframeSignal]) -> Tuple[float, str]:
        """Zaman dilimleri arası ağırlıklı yön sinyali."""
        total_w = 0.0
        weighted = 0.0
        for s in signals:
            w = self.cfg.tf_weights.get(s.timeframe, 0.1) * (0.4 + 0.6 * s.confidence)
            # Trend + momentum + (zıt yönlü) mean-reversion
            combined = (
                0.55 * s.trend_score
                + 0.30 * s.momentum_score
                + 0.15 * s.mean_reversion_score
            )
            weighted += combined * w
            total_w += w
        confluence = weighted / total_w if total_w > 1e-9 else 0.0
        confluence = float(max(-1.0, min(1.0, confluence)))
        if confluence > 0.20:
            bias = "long"
        elif confluence < -0.20:
            bias = "short"
        else:
            bias = "neutral"
        return confluence, bias

    def _edge_score(self, signals: Sequence[TimeframeSignal]) -> float:
        """
        İstatistiksel kenar gücü (0-100):
          • Yön sinyallerinin tutarlılığı (sign-agreement)
          • Trend gücü (ADX)
          • Mean-reversion fırsatları
        """
        if not signals:
            return 0.0
        trend_signs = [np.sign(s.trend_score) for s in signals if abs(s.trend_score) > 0.05]
        if trend_signs:
            agreement = abs(sum(trend_signs)) / len(trend_signs)  # 0..1
        else:
            agreement = 0.0

        adx_norm = float(np.mean([
            min(1.0, s.diagnostics.get("adx", 0.0) / 40.0) for s in signals
        ]))

        mr_strength = float(np.mean([abs(s.mean_reversion_score) for s in signals]))

        # Karışım — agreement en önemlisi
        raw = 0.55 * agreement + 0.30 * adx_norm + 0.15 * mr_strength
        return float(max(0.0, min(100.0, raw * 100.0)))

    def _risk_adjusted_score(self, df: pd.DataFrame,
                             timeframe: str) -> Tuple[float, Dict[str, float]]:
        close = df["close"]
        rets = close.pct_change().dropna()
        if len(rets) < 24:
            return 0.0, {"sharpe": 0.0, "sortino": 0.0, "calmar": 0.0, "max_dd": 0.0}

        sh = sharpe_ratio(rets, timeframe, self.cfg.risk_free_annual)
        so = sortino_ratio(rets, timeframe, self.cfg.risk_free_annual)
        cal = calmar_ratio(rets, close, timeframe)
        mdd = max_drawdown(close)

        # 0-100 ölçeğine taşı. Sharpe~2 → çok iyi, ~0 → nötr, <0 → kötü.
        sh_s   = self._sigmoid_to_100(sh, mid=0.8, slope=1.2)
        so_s   = self._sigmoid_to_100(so, mid=1.0, slope=1.0)
        cal_s  = self._sigmoid_to_100(cal, mid=1.5, slope=0.6)
        dd_s   = self._sigmoid_to_100(-mdd, mid=0.20, slope=8.0)  # küçük DD → yüksek skor
        score = 0.35 * sh_s + 0.30 * so_s + 0.20 * cal_s + 0.15 * dd_s

        metrics = {
            "sharpe": sh, "sortino": so, "calmar": cal, "max_dd": mdd,
        }
        return float(max(0.0, min(100.0, score))), metrics

    def _volume_profile_score(self, df: pd.DataFrame) -> Tuple[float, Dict[str, float]]:
        """Hacim/likidite ve hacim-fiyat tutarlılığı skoru (0-100)."""
        close = df["close"]; volume = df["volume"]
        if len(df) < 30:
            return 0.0, {"avg_quote_vol": 0.0, "vol_trend": 0.0, "obv_corr": 0.0}

        # 1) Ortalama quote-volume (USDT) — son 50 mum, fiyat × hacim
        quote_vol = (close * volume).rolling(50, min_periods=10).mean().iloc[-1]
        # 50_000 USDT/saat altı zayıf, 1_000_000 üstü çok iyi (kabaca)
        vol_quality = self._sigmoid_to_100(math.log10(max(float(quote_vol), 1.0)),
                                           mid=5.0, slope=1.4)  # log10 USDT

        # 2) Hacim trendi — son 20 mumun ortalaması vs önceki 50
        v_recent = volume.iloc[-20:].mean()
        v_prior  = volume.iloc[-70:-20].mean() if len(volume) >= 70 else volume.iloc[:-20].mean()
        vol_trend = 0.0 if v_prior <= 0 else (v_recent / v_prior) - 1.0
        vol_trend_s = self._sigmoid_to_100(vol_trend, mid=0.0, slope=4.0)

        # 3) OBV ↔ fiyat korelasyonu (hacim-fiyat divergansı için)
        ob = obv(close, volume)
        # Son 50 nokta üzerinde Spearman'e gerek yok, basit Pearson yeterli
        n = min(50, len(close))
        if n >= 10:
            obv_corr = float(np.corrcoef(ob.iloc[-n:], close.iloc[-n:])[0, 1])
            if math.isnan(obv_corr):
                obv_corr = 0.0
        else:
            obv_corr = 0.0
        # Pozitif korelasyon iyi (hacim yönü doğruluyor), negatif divergans
        obv_s = self._sigmoid_to_100(obv_corr, mid=0.0, slope=2.5)

        score = 0.55 * vol_quality + 0.20 * vol_trend_s + 0.25 * obv_s
        return float(max(0.0, min(100.0, score))), {
            "avg_quote_vol": float(quote_vol),
            "vol_trend": float(vol_trend),
            "obv_corr": float(obv_corr),
        }

    # ---- Yardımcılar ----
    @staticmethod
    def _scale_pm1_to_100(x: float) -> float:
        """[-1, +1] → [0, 100] doğrusal."""
        return float(max(0.0, min(100.0, (x + 1.0) * 50.0)))

    @staticmethod
    def _sigmoid_to_100(x: float, mid: float, slope: float) -> float:
        """Sigmoid ile [0,100] aralığına bastırır; mid noktasında 50 verir."""
        try:
            val = 100.0 / (1.0 + math.exp(-slope * (x - mid)))
        except OverflowError:
            val = 100.0 if x > mid else 0.0
        return float(max(0.0, min(100.0, val)))

    @staticmethod
    def _ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        """Sütun adlarını normalize eder."""
        cols = {c.lower(): c for c in df.columns}
        rename = {}
        for need in ("open", "high", "low", "close", "volume"):
            if need in cols and cols[need] != need:
                rename[cols[need]] = need
        out = df.rename(columns=rename) if rename else df
        missing = [c for c in ("open", "high", "low", "close", "volume") if c not in out.columns]
        if missing:
            raise ValueError(f"OHLCV verisinde eksik sütun: {missing}")
        return out

    def _pick_primary_tf(self, ohlcv_by_tf: Mapping[str, pd.DataFrame]) -> str:
        for pref in ("1h", "4h", "15m", "1d"):
            if pref in ohlcv_by_tf and len(ohlcv_by_tf[pref]) > 0:
                return pref
        # ilk uygun olanı al
        for k, v in ohlcv_by_tf.items():
            if len(v) > 0:
                return k
        return "1h"

    def _build_notes_tr(self, symbol: str,
                        signals: Sequence[TimeframeSignal],
                        confluence: float, bias: str,
                        edge: float, ra: float, vp: float,
                        composite: float) -> List[str]:
        notes: List[str] = []
        bias_tr = {"long": "alış", "short": "satış", "neutral": "nötr"}[bias]
        notes.append(
            f"{symbol}: MTF konfluans {confluence:+.2f} → {bias_tr} eğilimi "
            f"(kompozit skor {composite:.1f}/100)."
        )

        # Yön tutarlılığı yorumu
        signs = [np.sign(s.trend_score) for s in signals if abs(s.trend_score) > 0.05]
        if signs and abs(sum(signs)) == len(signs):
            notes.append(
                f"Tüm zaman dilimleri ({', '.join(s.timeframe for s in signals)}) "
                "aynı yönde — yüksek konfluans."
            )
        elif signs and abs(sum(signs)) <= 1:
            notes.append("Zaman dilimleri arasında yön uyuşmazlığı var — kenar zayıf.")

        # Volatilite uyarısı
        extreme = [s.timeframe for s in signals if s.volatility_regime == "extreme"]
        if extreme:
            notes.append(
                f"Ekstrem volatilite tespit edildi ({', '.join(extreme)}); "
                "pozisyon büyüklüğünü volatiliteye uyarlayın."
            )

        # Risk-uyarlı yorumu
        if ra >= 70:
            notes.append(f"Risk-uyarlı performans güçlü ({ra:.0f}/100); Sharpe/Sortino lehte.")
        elif ra <= 30:
            notes.append(
                f"Risk-uyarlı performans zayıf ({ra:.0f}/100); geçmiş getiriler "
                "riskleri haklı çıkarmıyor — agresif boyutlamadan kaçının."
            )

        # Hacim yorumu
        if vp >= 70:
            notes.append(f"Likidite/hacim kalitesi yüksek ({vp:.0f}/100); slipajı düşük tutar.")
        elif vp <= 35:
            notes.append(
                f"Likidite zayıf ({vp:.0f}/100); büyük emirlerde slipaj ve "
                "fill riski belirgin."
            )

        return notes


# ---------------------------------------------------------------------------
# Toplu çalıştırma yardımcısı (portal_app entegrasyonu için)
# ---------------------------------------------------------------------------

def batch_analyze(symbols_ohlcv: Mapping[str, Mapping[str, pd.DataFrame]],
                  config: Optional[AnalystConfig] = None) -> List[AnalystReport]:
    """
    symbols_ohlcv: {symbol: {tf: ohlcv_df}}
    Her sembol için AnalystReport döndürür.
    """
    engine = AnalystEngine(config)
    out: List[AnalystReport] = []
    for sym, by_tf in symbols_ohlcv.items():
        try:
            out.append(engine.analyze_symbol(by_tf, symbol=sym))
        except Exception as exc:
            # Tek sembol hatası tüm batch'i bozmasın
            out.append(AnalystReport(
                symbol=sym,
                mtf_confluence=0.0, edge_score=0.0, risk_adjusted_score=0.0,
                volume_profile_score=0.0, composite_score=0.0,
                direction_bias="neutral", confidence=0.0,
                metrics={"error": 1.0}, timeframes=[],
                notes_tr=[f"Analist hatası: {exc}"],
            ))
    return out


__all__ = [
    "AnalystEngine", "AnalystConfig", "AnalystReport", "TimeframeSignal",
    "batch_analyze",
    "ema", "rsi", "atr", "bollinger_pct_b", "adx", "obv", "anchored_vwap",
    "sharpe_ratio", "sortino_ratio", "max_drawdown", "calmar_ratio",
    "DEFAULT_TIMEFRAMES", "DEFAULT_TF_WEIGHTS",
]
