"""
astrogate_fusion_v2.py
======================
AstroGate Karar Füzyon Motoru — v2.0
(v6.9.0 sürümü için yeni eklenen modül; mevcut v6.8 karar motorunu
yıkmadan üstüne katman ekler.)

Bu modül, dört yeni kantitatif motoru tek bir karar zincirinde birleştirir:

  v6.8 tarayıcı çıktısı (strategy_score, hazard_score, liquidity_score)
            +
  AnalystEngine        →  MTF konfluans, edge, risk-uyarlı, hacim profili
  RegimeEngine         →  trend / volatilite / BTC dominance rejimi
  StrategistEngine     →  pozisyon büyüklüğü, korelasyon, portföy planı
  RiskEngine           →  VaR/CVaR, stres testleri, risk-of-ruin
            ↓
  Birleşik karar:  go / wait / pass
                   + güven aralığı
                   + Türkçe gerekçe satırları
                   + portföy seviyesinde rapor

Mevcut v6.8 tarayıcısı ürettiği skorları olduğu gibi tutar; bu motor
ek bir "decision_confidence" alanı ve karar gerekçesi üretir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from astrogate_analyst_v1 import (
    AnalystEngine, AnalystConfig, AnalystReport,
)
from astrogate_strategist_v1 import (
    StrategistEngine, StrategistConfig, PortfolioPlan,
    build_portfolio_from_analyst_reports,
)
from astrogate_risk_engine_v1 import (
    RiskEngine, RiskConfig, RiskReport,
)
from astrogate_regime_v1 import (
    RegimeEngine, RegimeConfig, RegimeReport,
)


# ---------------------------------------------------------------------------
# Veri sınıfları
# ---------------------------------------------------------------------------

@dataclass
class SymbolDecision:
    symbol: str
    decision: str                    # "go" | "wait" | "pass"
    decision_confidence: float       # 0..100
    direction_bias: str              # "long" | "short" | "neutral"
    v68_strategy_score: Optional[float] = None
    v68_hazard_score: Optional[float] = None
    v68_liquidity_score: Optional[float] = None
    analyst_composite: float = 0.0
    regime_label: str = ""
    rationale_tr: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class FusedReport:
    symbol_decisions: List[SymbolDecision]
    portfolio_plan: Optional[PortfolioPlan]
    risk_report: Optional[RiskReport]
    regime: Optional[RegimeReport]
    summary_tr: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "symbol_decisions": [s.to_dict() for s in self.symbol_decisions],
            "portfolio_plan":   self.portfolio_plan.to_dict() if self.portfolio_plan else None,
            "risk_report":      self.risk_report.to_dict() if self.risk_report else None,
            "regime":           self.regime.to_dict() if self.regime else None,
            "summary_tr":       self.summary_tr,
        }


@dataclass
class FusionConfig:
    # v6.8 skorları için min eşikler (yoksa atlanır)
    v68_min_strategy_score: float = 68.0
    v68_max_hazard_score: float = 62.0
    v68_min_liquidity_score: float = 30.0
    # Analist eşikleri
    min_analyst_composite: float = 60.0
    min_analyst_confidence: float = 0.40
    # Karar konfidans eşikleri
    go_threshold: float = 72.0
    wait_threshold: float = 55.0
    # Rejim ayarları
    regime_timeframe: str = "1h"
    # Skor harmanı
    fusion_weights: Mapping[str, float] = field(default_factory=lambda: {
        "v68_strategy":     0.35,   # mevcut sistem
        "analyst_composite": 0.45,  # yeni
        "regime_alignment":  0.20,  # yeni
    })


# ---------------------------------------------------------------------------
# Füzyon motoru
# ---------------------------------------------------------------------------

class FusionEngine:
    """v6.8 + v6.9 katmanlarını tek karar çıktısında birleştirir."""

    def __init__(self,
                 fusion_cfg: Optional[FusionConfig] = None,
                 analyst_cfg: Optional[AnalystConfig] = None,
                 strategist_cfg: Optional[StrategistConfig] = None,
                 risk_cfg: Optional[RiskConfig] = None,
                 regime_cfg: Optional[RegimeConfig] = None):
        self.cfg = fusion_cfg or FusionConfig()
        self.analyst = AnalystEngine(analyst_cfg)
        self.strategist_cfg = strategist_cfg or StrategistConfig()
        self.risk = RiskEngine(risk_cfg)
        self.regime = RegimeEngine(regime_cfg)

    # ---- Tek sembol kararı ----
    def decide_symbol(self,
                      symbol: str,
                      ohlcv_by_tf: Mapping[str, pd.DataFrame],
                      v68_scores: Optional[Mapping[str, float]] = None,
                      regime: Optional[RegimeReport] = None) -> SymbolDecision:
        # 1) Analist raporu
        rep = self.analyst.analyze_symbol(ohlcv_by_tf, symbol=symbol)

        # 2) Mevcut v6.8 skorları
        v68_strat = (v68_scores or {}).get("strategy_score")
        v68_haz = (v68_scores or {}).get("hazard_score")
        v68_liq = (v68_scores or {}).get("liquidity_score")

        # 3) Rejim hizalaması skoru (0..100)
        regime_align = self._regime_alignment_score(rep.direction_bias, regime)

        # 4) Bileşen skorlarını harmanla
        weights = self.cfg.fusion_weights
        components = {
            "v68_strategy":     float(v68_strat) if v68_strat is not None else rep.composite_score,
            "analyst_composite": rep.composite_score,
            "regime_alignment":  regime_align,
        }
        decision_conf = float(sum(weights[k] * components[k] for k in weights))
        decision_conf = max(0.0, min(100.0, decision_conf))

        # 5) Kapı kuralları — herhangi biri başarısız olursa "pass"
        passes_gates, gate_notes = self._check_gates(rep, v68_strat, v68_haz, v68_liq)
        if not passes_gates:
            decision = "pass"
        elif decision_conf >= self.cfg.go_threshold:
            decision = "go"
        elif decision_conf >= self.cfg.wait_threshold:
            decision = "wait"
        else:
            decision = "pass"

        # 6) Türkçe gerekçeler
        rationale = self._build_rationale(symbol, decision, decision_conf, components,
                                          rep, v68_strat, v68_haz, v68_liq, regime,
                                          gate_notes)

        return SymbolDecision(
            symbol=symbol,
            decision=decision,
            decision_confidence=decision_conf,
            direction_bias=rep.direction_bias,
            v68_strategy_score=float(v68_strat) if v68_strat is not None else None,
            v68_hazard_score=float(v68_haz) if v68_haz is not None else None,
            v68_liquidity_score=float(v68_liq) if v68_liq is not None else None,
            analyst_composite=rep.composite_score,
            regime_label=(regime.composite_label_tr if regime else ""),
            rationale_tr=rationale,
        )

    # ---- Portföy düzeyi karar ----
    def decide_portfolio(self,
                         symbol_inputs: Sequence[Dict],
                         account_equity_usd: float = 10_000.0,
                         risk_profile: str = "balanced",
                         benchmark_ohlcv: Optional[pd.DataFrame] = None,
                         btc_dominance_series: Optional[pd.Series] = None,
                         ) -> FusedReport:
        """
        symbol_inputs: her biri
            {
              "symbol": str,
              "ohlcv_by_tf": {tf: df, ...},
              "close": series (korelasyon ve risk için),
              "v68_scores": {"strategy_score": .., "hazard_score": .., ...}  (opsiyonel)
            }
        benchmark_ohlcv: BTC veya endeks — rejim için
        """
        # 1) Rejim
        regime_rep: Optional[RegimeReport] = None
        if benchmark_ohlcv is not None and len(benchmark_ohlcv) > 30:
            regime_rep = self.regime.detect(
                benchmark_ohlcv,
                timeframe=self.cfg.regime_timeframe,
                btc_dominance=btc_dominance_series,
            )

        # 2) Her sembol için karar
        decisions: List[SymbolDecision] = []
        analyst_reports: List[AnalystReport] = []
        for item in symbol_inputs:
            sym = item["symbol"]
            ohlcv_by_tf = item.get("ohlcv_by_tf") or {}
            v68 = item.get("v68_scores")
            dec = self.decide_symbol(sym, ohlcv_by_tf, v68, regime_rep)
            decisions.append(dec)
            # Strateji portföyü için analist raporunu yeniden üretmek yerine cache'le
            # — burada basit tutmak için yeniden üretiyoruz
            analyst_reports.append(self.analyst.analyze_symbol(ohlcv_by_tf, symbol=sym))

        # 3) "go" işaretli olanları portföye gönder
        go_symbols = {d.symbol for d in decisions if d.decision == "go"}
        go_reports = [r for r in analyst_reports if r.symbol in go_symbols]

        strategist_cfg = StrategistConfig(
            **{**asdict(self.strategist_cfg),
               "account_equity_usd": account_equity_usd,
               "risk_profile": risk_profile}
        )

        closes_map = {
            item["symbol"]: item["close"]
            for item in symbol_inputs
            if item["symbol"] in go_symbols and "close" in item
        }

        portfolio_plan: Optional[PortfolioPlan] = None
        risk_report: Optional[RiskReport] = None
        if go_reports:
            portfolio_plan = build_portfolio_from_analyst_reports(
                go_reports, closes=closes_map, config=strategist_cfg,
                min_composite=self.cfg.min_analyst_composite,
                min_confidence=self.cfg.min_analyst_confidence,
            )

            # 4) Risk analizi
            risk_report = self.risk.analyze_portfolio(
                portfolio_plan.to_dict(),
                closes=closes_map,
                equity_usd=account_equity_usd,
            )

        # 5) Özet
        summary = self._build_summary(decisions, portfolio_plan, risk_report, regime_rep)

        return FusedReport(
            symbol_decisions=decisions,
            portfolio_plan=portfolio_plan,
            risk_report=risk_report,
            regime=regime_rep,
            summary_tr=summary,
        )

    # ---- İç yardımcılar ----
    def _regime_alignment_score(self, bias: str, regime: Optional[RegimeReport]) -> float:
        """Sinyal yönünün piyasa rejimine hizalanma derecesi (0..100)."""
        if regime is None:
            return 50.0
        if bias == "neutral":
            return 50.0
        # Trend hizalaması
        if regime.trend_regime == "uptrend" and bias == "long":
            base = 78.0
        elif regime.trend_regime == "downtrend" and bias == "short":
            base = 78.0
        elif regime.trend_regime == "uptrend" and bias == "short":
            base = 28.0
        elif regime.trend_regime == "downtrend" and bias == "long":
            base = 28.0
        else:  # range
            base = 50.0
        # Volatilite cezası
        if regime.volatility_regime == "extreme":
            base -= 12.0
        elif regime.volatility_regime == "high":
            base -= 5.0
        elif regime.volatility_regime == "low":
            base += 3.0
        return float(max(0.0, min(100.0, base)))

    def _check_gates(self, rep: AnalystReport,
                     v68_strat: Optional[float],
                     v68_haz: Optional[float],
                     v68_liq: Optional[float]):
        notes: List[str] = []
        ok = True
        if rep.composite_score < self.cfg.min_analyst_composite:
            notes.append(
                f"Analist kompozit {rep.composite_score:.0f} < "
                f"{self.cfg.min_analyst_composite:.0f} eşiği."
            )
            ok = False
        if rep.confidence < self.cfg.min_analyst_confidence:
            notes.append(
                f"Analist güveni {rep.confidence:.2f} < {self.cfg.min_analyst_confidence:.2f} eşiği."
            )
            ok = False
        if v68_strat is not None and v68_strat < self.cfg.v68_min_strategy_score:
            notes.append(
                f"v6.8 strategy_score {v68_strat:.0f} < {self.cfg.v68_min_strategy_score:.0f} eşiği."
            )
            ok = False
        if v68_haz is not None and v68_haz > self.cfg.v68_max_hazard_score:
            notes.append(
                f"v6.8 hazard_score {v68_haz:.0f} > {self.cfg.v68_max_hazard_score:.0f} eşiği."
            )
            ok = False
        if v68_liq is not None and v68_liq < self.cfg.v68_min_liquidity_score:
            notes.append(
                f"v6.8 liquidity_score {v68_liq:.0f} < {self.cfg.v68_min_liquidity_score:.0f} eşiği."
            )
            ok = False
        return ok, notes

    def _build_rationale(self, symbol: str, decision: str, conf: float,
                         components: Dict[str, float], rep: AnalystReport,
                         v68_strat, v68_haz, v68_liq,
                         regime: Optional[RegimeReport],
                         gate_notes: List[str]) -> List[str]:
        notes: List[str] = []
        notes.append(
            f"{symbol}: karar = {decision.upper()} (güven {conf:.1f}/100). "
            f"v68 strat={components.get('v68_strategy', 0):.0f}, "
            f"analist={components.get('analyst_composite', 0):.0f}, "
            f"rejim hizalama={components.get('regime_alignment', 0):.0f}."
        )
        if regime:
            notes.append(f"Rejim: {regime.composite_label_tr}.")
        if v68_strat is not None:
            notes.append(
                f"v6.8 skorları → strategy={v68_strat:.0f}, hazard={v68_haz:.0f}, "
                f"liquidity={v68_liq:.0f}."
            )
        # Analist notlarını eklemeden özetle
        if rep.notes_tr:
            notes.extend(rep.notes_tr[:3])
        # Kapı uyarıları
        notes.extend(gate_notes)
        return notes

    def _build_summary(self, decisions, portfolio_plan, risk_report, regime) -> List[str]:
        out: List[str] = []
        n_go = sum(1 for d in decisions if d.decision == "go")
        n_wait = sum(1 for d in decisions if d.decision == "wait")
        n_pass = sum(1 for d in decisions if d.decision == "pass")
        out.append(
            f"Toplam {len(decisions)} aday değerlendirildi: "
            f"GO={n_go}, WAIT={n_wait}, PASS={n_pass}."
        )
        if regime:
            out.append(f"Piyasa rejimi: {regime.composite_label_tr}.")
        if portfolio_plan:
            out.extend(portfolio_plan.notes_tr[:3])
        if risk_report:
            out.extend(risk_report.notes_tr[:3])
        return out


__all__ = [
    "FusionEngine", "FusionConfig",
    "SymbolDecision", "FusedReport",
]
