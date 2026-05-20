"""
astrogate_strategist_v1.py
==========================
AstroGate Portföy Stratejisti Motoru — v1.0
(v6.9.0 sürümü için yeni eklenen modül)

Analist motoru bireysel sinyaller üretir; stratejist motoru bu sinyalleri
gerçek portföye çevirir:

  • Pozisyon büyüklüğü:
      - Fraksiyonel Kelly (sınırlı)
      - Volatiliteyi hedefleyen boyutlama
      - Sabit risk (stop-mesafesine göre)
  • Portföy inşası:
      - Eşit ağırlık, ters-volatilite, basit risk-parite
      - Yoğunlaşma limitleri
  • Korelasyon analizi:
      - İkili korelasyon matrisi
      - Ortalama korelasyon (yoğunlaşma riski göstergesi)
      - Yüksek korele kümeleri ayıklama

Bu modül de saf NumPy/Pandas; ek bağımlılık yok.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Veri sınıfları
# ---------------------------------------------------------------------------

@dataclass
class PositionPlan:
    """Tek bir sembol için pozisyon planı."""
    symbol: str
    side: str                       # "long" | "short" | "flat"
    weight: float                   # 0..1 — toplam sermayedeki pay
    notional_usd: float             # $ cinsinden büyüklük
    stop_distance_pct: float        # zarar-kes mesafesi (% fiyat)
    risk_per_trade_usd: float       # bu pozisyonda riske edilen $
    sizing_method: str              # "kelly_capped" | "vol_target" | "fixed_risk" | "blended"
    expected_edge_pct: float        # beklenen kenar (% — analist çıktısına dayalı)
    rationale_tr: List[str] = field(default_factory=list)


@dataclass
class PortfolioPlan:
    """Tüm seçimlerin portföy planı."""
    positions: List[PositionPlan]
    cash_weight: float
    total_gross_exposure: float     # toplam |ağırlık|
    total_net_exposure: float       # long − short
    avg_pair_correlation: float
    concentration_hhi: float        # Herfindahl-Hirschman
    estimated_portfolio_vol_ann: float
    notes_tr: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


@dataclass
class StrategistConfig:
    """Stratejist motoru yapılandırması."""
    account_equity_usd: float = 10_000.0
    max_total_gross_exposure: float = 1.0   # toplam |ağırlık| üst sınırı
    max_single_position: float = 0.15       # tek sembol max ağırlık
    max_positions: int = 10
    # Pozisyon büyüklüğü politikası
    kelly_fraction: float = 0.25            # Kelly'nin %25'i (kalbur agresifliği)
    kelly_cap: float = 0.10                 # tek sembol Kelly üst sınırı
    target_annual_vol: float = 0.40         # vol-target stratejisi (40% yıllık)
    fixed_risk_per_trade: float = 0.005     # her trade'de eşit %0.5 risk
    blend_weights: Mapping[str, float] = field(default_factory=lambda: {
        "kelly_capped": 0.4, "vol_target": 0.4, "fixed_risk": 0.2,
    })
    # Stop politikası
    default_stop_atr_mult: float = 2.0      # ATR × 2 stop
    min_stop_distance_pct: float = 0.005
    max_stop_distance_pct: float = 0.08
    # Korelasyon politikası
    high_corr_threshold: float = 0.75       # üzerinde "yüksek korele"
    avg_corr_warn_threshold: float = 0.55
    # Risk profili çarpanları
    risk_profile: str = "balanced"          # "conservative" | "balanced" | "aggressive"


_RISK_PROFILE_MULTIPLIERS = {
    "conservative": 0.55,
    "balanced":     1.00,
    "aggressive":   1.45,
}


# ---------------------------------------------------------------------------
# Pozisyon büyüklüğü hesaplayıcıları
# ---------------------------------------------------------------------------

def kelly_capped_fraction(win_rate: float, win_loss_ratio: float,
                          fraction_of_kelly: float = 0.25,
                          cap: float = 0.10) -> float:
    """
    Klasik Kelly: f* = p − (1-p)/R, R = ortalama kazanç / ortalama kayıp.
    Negatif gelirse 0; fraction_of_kelly ile yumuşatılır; üst sınır cap.
    """
    p = max(0.0, min(1.0, win_rate))
    if win_loss_ratio <= 0:
        return 0.0
    f_star = p - (1.0 - p) / win_loss_ratio
    if f_star <= 0:
        return 0.0
    f = f_star * fraction_of_kelly
    return float(max(0.0, min(cap, f)))


def vol_targeted_weight(symbol_ann_vol: float, target_ann_vol: float,
                        max_weight: float = 0.15) -> float:
    """
    Volatiliteyi hedefleyen ağırlık: w = target_vol / symbol_vol
    Yüksek volatilite → küçük ağırlık. Üst sınır max_weight.
    """
    if symbol_ann_vol is None or symbol_ann_vol <= 1e-6:
        return 0.0
    w = target_ann_vol / symbol_ann_vol
    return float(max(0.0, min(max_weight, w)))


def fixed_risk_weight(stop_distance_pct: float,
                      risk_per_trade: float = 0.005,
                      max_weight: float = 0.15) -> float:
    """
    Sabit risk: w × stop_distance = risk_per_trade  →  w = risk / stop
    """
    if stop_distance_pct is None or stop_distance_pct <= 1e-6:
        return 0.0
    w = risk_per_trade / stop_distance_pct
    return float(max(0.0, min(max_weight, w)))


# ---------------------------------------------------------------------------
# Korelasyon analizi
# ---------------------------------------------------------------------------

def pairwise_returns(closes: Mapping[str, pd.Series]) -> pd.DataFrame:
    """
    Aynı uzunlukta olmasa bile sembollerin getirilerini hizalar.
    Ortak index alır; eksik değerleri düşürür.
    """
    if not closes:
        return pd.DataFrame()
    frames = []
    for sym, s in closes.items():
        frames.append(s.pct_change().rename(sym))
    df = pd.concat(frames, axis=1, join="inner").dropna()
    return df


def correlation_matrix(closes: Mapping[str, pd.Series]) -> pd.DataFrame:
    rets = pairwise_returns(closes)
    if rets.empty or rets.shape[1] < 2:
        return pd.DataFrame()
    return rets.corr()


def average_pair_correlation(corr: pd.DataFrame) -> float:
    """Köşegen dışı ortalama korelasyon."""
    if corr.empty or corr.shape[0] < 2:
        return 0.0
    arr = corr.values
    n = arr.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = arr[iu]
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return 0.0
    return float(vals.mean())


def high_correlation_clusters(corr: pd.DataFrame,
                              threshold: float = 0.75) -> List[List[str]]:
    """
    Basit transitif kümeleme: |corr| ≥ threshold olan çiftleri grupla.
    Union-Find ile.
    """
    if corr.empty:
        return []
    names = list(corr.columns)
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if abs(corr.loc[a, b]) >= threshold:
                union(a, b)
    groups: Dict[str, List[str]] = {}
    for n in names:
        r = find(n)
        groups.setdefault(r, []).append(n)
    # sadece >1 üyeli kümeleri döndür
    return [g for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------------------
# Stratejist motoru
# ---------------------------------------------------------------------------

class StrategistEngine:
    """
    Analist çıktılarını alıp pozisyon büyüklükleri ve portföy ağırlıkları
    üreten karar katmanı.
    """

    def __init__(self, config: Optional[StrategistConfig] = None):
        self.cfg = config or StrategistConfig()

    # ---- Tekil pozisyon ----
    def size_single_position(self,
                             symbol: str,
                             direction_bias: str,
                             composite_score: float,
                             expected_edge_pct: float,
                             win_rate: float,
                             win_loss_ratio: float,
                             symbol_ann_vol: float,
                             atr_ratio: float) -> PositionPlan:
        """
        Tek bir sembol için pozisyon planını üç yöntemin harmanı ile hesapla.
        """
        profile_mult = _RISK_PROFILE_MULTIPLIERS.get(self.cfg.risk_profile, 1.0)
        if direction_bias not in ("long", "short"):
            return PositionPlan(
                symbol=symbol, side="flat",
                weight=0.0, notional_usd=0.0,
                stop_distance_pct=0.0, risk_per_trade_usd=0.0,
                sizing_method="blended", expected_edge_pct=expected_edge_pct,
                rationale_tr=[f"{symbol}: yön sinyali nötr; pozisyon açılmadı."],
            )

        # ---- Stop mesafesi: ATR oranı × varsayılan çarpan ----
        stop_pct = max(
            self.cfg.min_stop_distance_pct,
            min(self.cfg.max_stop_distance_pct,
                (atr_ratio or 0.01) * self.cfg.default_stop_atr_mult),
        )

        # ---- Üç yöntemle ağırlık ----
        w_kelly = kelly_capped_fraction(win_rate, win_loss_ratio,
                                        self.cfg.kelly_fraction, self.cfg.kelly_cap)
        w_vol = vol_targeted_weight(symbol_ann_vol, self.cfg.target_annual_vol,
                                    self.cfg.max_single_position)
        w_risk = fixed_risk_weight(stop_pct, self.cfg.fixed_risk_per_trade,
                                   self.cfg.max_single_position)

        # ---- Composite score ile ölçekle (50 = baseline) ----
        score_scale = max(0.0, min(1.5, (composite_score - 50.0) / 50.0 + 1.0))

        # ---- Risk profili çarpanı + harmanlama ----
        bw = self.cfg.blend_weights
        blended = (
            bw.get("kelly_capped", 0.4) * w_kelly
            + bw.get("vol_target",    0.4) * w_vol
            + bw.get("fixed_risk",    0.2) * w_risk
        ) * profile_mult * score_scale

        blended = float(max(0.0, min(self.cfg.max_single_position, blended)))

        notional = blended * self.cfg.account_equity_usd
        risk_usd = notional * stop_pct

        rationale = [
            f"{symbol}: yön={direction_bias}; kompozit={composite_score:.1f}.",
            f"Kelly (frac={self.cfg.kelly_fraction:.0%}, cap={self.cfg.kelly_cap:.0%}) → "
            f"{w_kelly:.3f}; vol-target ({self.cfg.target_annual_vol:.0%}) → {w_vol:.3f}; "
            f"sabit risk ({self.cfg.fixed_risk_per_trade:.2%}) → {w_risk:.3f}.",
            f"Risk profili '{self.cfg.risk_profile}' çarpanı {profile_mult:.2f}, "
            f"skor ölçeği {score_scale:.2f}.",
            f"Stop mesafesi ≈ {stop_pct:.2%} (ATR×{self.cfg.default_stop_atr_mult}); "
            f"trade başına risk ≈ ${risk_usd:.2f}.",
        ]

        return PositionPlan(
            symbol=symbol,
            side=direction_bias,
            weight=blended,
            notional_usd=float(notional),
            stop_distance_pct=float(stop_pct),
            risk_per_trade_usd=float(risk_usd),
            sizing_method="blended",
            expected_edge_pct=float(expected_edge_pct),
            rationale_tr=rationale,
        )

    # ---- Portföy planı ----
    def build_portfolio(self,
                        candidates: Sequence[Dict],
                        closes: Optional[Mapping[str, pd.Series]] = None
                        ) -> PortfolioPlan:
        """
        candidates: her biri dict ile:
            {symbol, direction_bias, composite_score, expected_edge_pct,
             win_rate, win_loss_ratio, symbol_ann_vol, atr_ratio}
        closes: korelasyon için sembollerin kapanış serileri.
        """
        # 1) Tüm pozisyonları hesapla
        plans: List[PositionPlan] = []
        for c in candidates:
            plans.append(self.size_single_position(
                symbol=c["symbol"],
                direction_bias=c.get("direction_bias", "neutral"),
                composite_score=float(c.get("composite_score", 50.0)),
                expected_edge_pct=float(c.get("expected_edge_pct", 0.0)),
                win_rate=float(c.get("win_rate", 0.50)),
                win_loss_ratio=float(c.get("win_loss_ratio", 1.0)),
                symbol_ann_vol=float(c.get("symbol_ann_vol", 0.80)),
                atr_ratio=float(c.get("atr_ratio", 0.012)),
            ))

        # 2) Pozitif ağırlıklıları al, kompozit skora göre sırala
        active = [p for p in plans if p.weight > 0 and p.side in ("long", "short")]
        active.sort(key=lambda p: (-p.weight, p.symbol))

        # 3) Max pozisyon sayısına kıs
        active = active[: self.cfg.max_positions]

        # 4) Toplam gross-exposure üst sınırına ölçekle
        gross = sum(p.weight for p in active)
        if gross > self.cfg.max_total_gross_exposure and gross > 0:
            scale = self.cfg.max_total_gross_exposure / gross
            for p in active:
                p.weight *= scale
                p.notional_usd *= scale
                p.risk_per_trade_usd *= scale

        # 5) Korelasyon kontrolü
        notes: List[str] = []
        avg_corr = 0.0
        if closes is not None and len(closes) >= 2:
            corr = correlation_matrix(closes)
            avg_corr = average_pair_correlation(corr)
            if avg_corr > self.cfg.avg_corr_warn_threshold:
                notes.append(
                    f"Portföy ortalama korelasyonu yüksek ({avg_corr:.2f}); "
                    "çeşitlendirme zayıf, yoğunlaşma riski yüksek."
                )
            clusters = high_correlation_clusters(corr, self.cfg.high_corr_threshold)
            if clusters:
                cluster_str = "; ".join("[" + ", ".join(c) + "]" for c in clusters)
                notes.append(
                    f"Yüksek korele küme(ler) tespit edildi (≥{self.cfg.high_corr_threshold:.2f}): "
                    f"{cluster_str}. Bu kümelerden bir veya iki temsilci tutmak yeterli olabilir."
                )

        # 6) Portföy istatistikleri
        gross_final = float(sum(p.weight for p in active))
        net_final = float(sum(p.weight * (1 if p.side == "long" else -1) for p in active))
        weights = np.array([p.weight for p in active], dtype=float)
        if weights.sum() > 0:
            normalized = weights / weights.sum()
            hhi = float(np.sum(normalized ** 2))
        else:
            hhi = 0.0

        # Tahmini portföy volatilitesi
        port_vol_ann = self._estimate_portfolio_vol(active, closes) if closes else 0.0

        cash_weight = float(max(0.0, 1.0 - gross_final))

        # Genel notlar
        if not active:
            notes.append("Hiçbir aday yeterli sinyal/skor üretmedi; tüm sermaye nakit.")
        else:
            notes.append(
                f"{len(active)} pozisyon açıldı; toplam gross ≈ {gross_final:.0%}, "
                f"net ≈ {net_final:+.0%}, HHI={hhi:.3f}, "
                f"tahmini yıllık vol ≈ {port_vol_ann:.0%}."
            )
        if hhi > 0.30:
            notes.append(
                f"Yoğunlaşma yüksek (HHI={hhi:.3f}); pozisyon sayısını artırmayı veya "
                "büyük ağırlıkları azaltmayı değerlendirin."
            )

        return PortfolioPlan(
            positions=active,
            cash_weight=cash_weight,
            total_gross_exposure=gross_final,
            total_net_exposure=net_final,
            avg_pair_correlation=avg_corr,
            concentration_hhi=hhi,
            estimated_portfolio_vol_ann=float(port_vol_ann),
            notes_tr=notes,
        )

    # ---- Yardımcılar ----
    def _estimate_portfolio_vol(self, plans: Sequence[PositionPlan],
                                closes: Optional[Mapping[str, pd.Series]]) -> float:
        if not plans or not closes:
            return 0.0
        symbols = [p.symbol for p in plans if p.symbol in closes]
        if len(symbols) < 1:
            return 0.0
        weights = np.array([p.weight * (1 if p.side == "long" else -1)
                            for p in plans if p.symbol in closes], dtype=float)
        rets = pairwise_returns({s: closes[s] for s in symbols})
        if rets.empty or rets.shape[1] != len(weights):
            # boyut uyuşmazsa hücreye geri çekil
            stds = np.array([rets[c].std(ddof=0) if c in rets.columns else 0.0 for c in symbols])
            return float(np.sqrt((weights ** 2 * stds ** 2).sum()) * math.sqrt(24 * 365))
        cov = rets.cov().values * 24 * 365  # yıllık varsayım: 1h kareli
        port_var = float(weights @ cov @ weights.T)
        return float(math.sqrt(max(0.0, port_var)))


# ---------------------------------------------------------------------------
# Konfor fonksiyonu
# ---------------------------------------------------------------------------

def build_portfolio_from_analyst_reports(reports: Sequence,
                                         closes: Optional[Mapping[str, pd.Series]] = None,
                                         config: Optional[StrategistConfig] = None,
                                         min_composite: float = 60.0,
                                         min_confidence: float = 0.4,
                                         default_win_rate: float = 0.52,
                                         default_win_loss_ratio: float = 1.4
                                         ) -> PortfolioPlan:
    """
    AnalystReport listesini doğrudan portföy planına çevirir.
    """
    candidates: List[Dict] = []
    for r in reports:
        # AnalystReport veya dict olabilir
        rep = r if isinstance(r, dict) else r.to_dict()
        if rep["composite_score"] < min_composite:
            continue
        if rep["confidence"] < min_confidence:
            continue
        if rep["direction_bias"] not in ("long", "short"):
            continue

        # ATR oranını ana zaman diliminden çıkar
        atr_r = 0.012
        ann_vol = 0.80  # varsayılan
        for tf in rep["timeframes"]:
            if tf["timeframe"] in ("1h", "4h", "15m"):
                atr_r = tf["diagnostics"].get("atr_ratio", atr_r)
                # ATR oranını yıllık vol'a kaba çevrim (1h bar varsayımı):
                if tf["timeframe"] == "1h":
                    ann_vol = atr_r * math.sqrt(24 * 365)
                elif tf["timeframe"] == "4h":
                    ann_vol = atr_r * math.sqrt(6 * 365)
                elif tf["timeframe"] == "15m":
                    ann_vol = atr_r * math.sqrt(96 * 365)
                break

        # Edge'i % beklenen kar olarak basitleştir: edge_score'un kısmı
        expected_edge_pct = rep["edge_score"] / 100.0 * 0.02  # %2 baz tavan

        candidates.append({
            "symbol": rep["symbol"],
            "direction_bias": rep["direction_bias"],
            "composite_score": rep["composite_score"],
            "expected_edge_pct": expected_edge_pct,
            "win_rate": default_win_rate,
            "win_loss_ratio": default_win_loss_ratio,
            "symbol_ann_vol": max(0.10, min(4.0, ann_vol)),
            "atr_ratio": atr_r,
        })

    engine = StrategistEngine(config)
    return engine.build_portfolio(candidates, closes=closes)


__all__ = [
    "StrategistEngine", "StrategistConfig",
    "PositionPlan", "PortfolioPlan",
    "kelly_capped_fraction", "vol_targeted_weight", "fixed_risk_weight",
    "correlation_matrix", "average_pair_correlation", "high_correlation_clusters",
    "build_portfolio_from_analyst_reports",
]
