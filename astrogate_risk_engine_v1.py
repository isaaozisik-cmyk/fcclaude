"""
astrogate_risk_engine_v1.py
===========================
AstroGate Risk Motoru — v1.0
(v6.9.0 sürümü için yeni eklenen modül)

Portföy seviyesinde nicel risk metrikleri:

  • Value-at-Risk (VaR):
      - Tarihsel (HVaR)
      - Parametrik (Gauss)
      - Monte Carlo (bootstrap)
  • Conditional VaR / Expected Shortfall (CVaR / ES)
  • Stres senaryoları:
      - Flash crash (BTC -%30 anlık)
      - Sürekli düşüş (-%50, 30 gün)
      - Funding spike
      - Likidite çekilmesi
  • Risk-of-ruin tahmini (Markov / kapalı form)

Saf NumPy/Pandas. Olasılıklar % olarak değil ondalık olarak verilir
(örn. 0.95 → %95 güven).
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
class VaRResult:
    """Tek bir VaR/CVaR hesabı sonucu."""
    method: str                  # "historical" | "parametric" | "monte_carlo"
    confidence: float            # 0..1 (örn. 0.95)
    horizon_periods: int         # kaç bar ileri
    var_pct: float               # negatif sayı (kayıp): -0.04 = -%4
    cvar_pct: float              # VaR'dan daha kötü kuyruk ortalaması (negatif)
    var_usd: float               # portföye uygulandığında $
    cvar_usd: float


@dataclass
class StressResult:
    """Tek bir stres senaryosunun PnL etkisi."""
    scenario: str
    description_tr: str
    expected_pnl_pct: float      # portföy üzerine yüzde etki
    expected_pnl_usd: float      # $ etki
    severity: str                # "minor" | "moderate" | "severe" | "critical"


@dataclass
class RiskReport:
    """Portföy düzeyinde toplu risk raporu."""
    portfolio_equity_usd: float
    var_results: List[VaRResult]
    stress_results: List[StressResult]
    risk_of_ruin_pct: float      # tek bir % rakamı (0..100)
    notes_tr: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "portfolio_equity_usd": self.portfolio_equity_usd,
            "var_results": [asdict(v) for v in self.var_results],
            "stress_results": [asdict(s) for s in self.stress_results],
            "risk_of_ruin_pct": self.risk_of_ruin_pct,
            "notes_tr": self.notes_tr,
        }


@dataclass
class RiskConfig:
    """Risk motoru yapılandırması."""
    confidence_levels: Tuple[float, ...] = (0.95, 0.99)
    horizon_periods: int = 24                # 1h bar varsayımı → 24h = 1 gün
    monte_carlo_paths: int = 10_000
    monte_carlo_seed: Optional[int] = 42
    # Risk-of-ruin parametreleri
    ruin_threshold_pct: float = 0.50         # %50 sermaye kaybı = "ruin"
    ruin_num_trades: int = 200
    # Stres senaryoları
    flash_crash_pct: float = -0.30
    flash_crash_btc_beta_default: float = 1.10
    sustained_drawdown_pct: float = -0.50
    funding_spike_annual_cost: float = 0.30  # %30 yıllık funding maliyeti
    funding_spike_days: int = 7
    liquidity_slippage_pct: float = 0.05     # %5 ekstra slipaj çıkışta


# ---------------------------------------------------------------------------
# VaR hesaplayıcıları
# ---------------------------------------------------------------------------

def historical_var(returns: pd.Series, confidence: float = 0.95,
                   horizon_periods: int = 1) -> Tuple[float, float]:
    """
    Tarihsel VaR ve CVaR. Getiriler tek-bar getirileridir; horizon için
    sqrt(horizon) ölçeklemesi yapılır (Gauss varsayımıyla uyumlu).
    Dönüş: (var_pct, cvar_pct) — her ikisi de negatif sayı.
    """
    r = returns.dropna()
    if len(r) < 30:
        return 0.0, 0.0
    alpha = 1.0 - confidence
    quantile = float(np.quantile(r, alpha))   # negatif kuyruk
    cvar = float(r[r <= quantile].mean()) if (r <= quantile).any() else quantile
    # Horizon ölçeği
    scale = math.sqrt(max(1, horizon_periods))
    return quantile * scale, cvar * scale


def parametric_var(returns: pd.Series, confidence: float = 0.95,
                   horizon_periods: int = 1) -> Tuple[float, float]:
    """
    Gauss parametrik VaR. Normal dağılım varsayımı — kuyruklar gerçekte
    daha kalın olduğundan VaR'ı küçümseme eğilimindedir.
    """
    r = returns.dropna()
    if len(r) < 30:
        return 0.0, 0.0
    mu = float(r.mean())
    sd = float(r.std(ddof=0))
    if sd <= 0:
        return 0.0, 0.0
    # z-değeri normal dağılım — basit yaklaşımla:
    from math import erf, sqrt as msqrt
    # ters CDF (probit) yaklaşımı — Acklam algoritması yerine bisection:
    z = _inverse_normal_cdf(1.0 - confidence)
    horizon_scale = math.sqrt(horizon_periods)
    var = (mu * horizon_periods + z * sd * horizon_scale)
    # CVaR (Gauss): mu*h - sd*sqrt(h) * phi(z) / (1-conf)
    phi_z = math.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi)
    cvar = (mu * horizon_periods - sd * horizon_scale * phi_z / (1.0 - confidence))
    return float(var), float(cvar)


def monte_carlo_var(returns: pd.Series, confidence: float = 0.95,
                    horizon_periods: int = 1,
                    n_paths: int = 10_000,
                    seed: Optional[int] = 42) -> Tuple[float, float]:
    """
    Bootstrap Monte Carlo: tarihsel getirilerden yerine koyarak örnekle,
    horizon kadar topla, n_paths yol üret.
    """
    r = returns.dropna().to_numpy()
    if len(r) < 30:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    samples = rng.choice(r, size=(n_paths, horizon_periods), replace=True)
    # log getirileri yerine basit getirilerin toplamı yaklaşımı
    path_returns = samples.sum(axis=1)
    alpha = 1.0 - confidence
    var = float(np.quantile(path_returns, alpha))
    tail = path_returns[path_returns <= var]
    cvar = float(tail.mean()) if tail.size else var
    return var, cvar


def _inverse_normal_cdf(p: float) -> float:
    """Beasley-Springer-Moro yaklaşımı. p ∈ (0, 1)."""
    p = max(1e-12, min(1.0 - 1e-12, p))
    # Acklam'ın rasyonel yaklaşımı (kısa form)
    a = [-3.969683028665376e+01,  2.209460984245205e+02,
         -2.759285104469687e+02,  1.383577518672690e+02,
         -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02,
         -1.556989798598866e+02,  6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,
          2.445134137142996e+00,  3.754408661907416e+00]
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)


# ---------------------------------------------------------------------------
# Risk-of-ruin
# ---------------------------------------------------------------------------

def risk_of_ruin(win_rate: float, win_loss_ratio: float,
                 risk_per_trade: float, ruin_threshold: float = 0.50,
                 num_trades: int = 200, seed: Optional[int] = 42,
                 n_sims: int = 5000) -> float:
    """
    Monte Carlo ile risk-of-ruin: yüzde olarak (0..100).
    Eşit büyüklükte trade'ler, win=R kazanç, loss=−1 kayıp, risk_per_trade fraksiyonu.
    """
    p = max(0.0, min(1.0, win_rate))
    if win_loss_ratio <= 0 or risk_per_trade <= 0:
        return 100.0
    rng = np.random.default_rng(seed)
    rolls = rng.random((n_sims, num_trades))
    win_mask = rolls < p
    pnl = np.where(win_mask, win_loss_ratio * risk_per_trade, -risk_per_trade)
    # Kümülatif sermaye (kapital × (1+pnl_per_trade))
    log_growth = np.log1p(pnl)
    cum_log = np.cumsum(log_growth, axis=1)
    equity = np.exp(cum_log)  # başlangıç=1.0
    floor = 1.0 - ruin_threshold
    ruined = (equity.min(axis=1) <= floor)
    return float(100.0 * ruined.mean())


# ---------------------------------------------------------------------------
# Stres senaryoları
# ---------------------------------------------------------------------------

def stress_flash_crash(portfolio_net_exposure: float,
                       portfolio_gross_exposure: float,
                       equity: float,
                       drop_pct: float = -0.30,
                       avg_beta_to_btc: float = 1.10) -> StressResult:
    """
    Anlık flash crash: BTC drop_pct düşer; portföy net exposure × beta kadar etkilenir.
    Likidite kuyruğu için ek slipaj %2 varsayımı.
    """
    slip = -0.02 * portfolio_gross_exposure
    pnl_pct = portfolio_net_exposure * avg_beta_to_btc * drop_pct + slip
    severity = _classify_severity(pnl_pct)
    return StressResult(
        scenario="flash_crash",
        description_tr=(
            f"Flash crash: BTC %{drop_pct * -100:.0f} anlık düşüş, "
            f"ortalama beta {avg_beta_to_btc:.2f}, çıkış slipajı %2."
        ),
        expected_pnl_pct=float(pnl_pct),
        expected_pnl_usd=float(pnl_pct * equity),
        severity=severity,
    )


def stress_sustained_drawdown(portfolio_net_exposure: float,
                              equity: float,
                              drop_pct: float = -0.50) -> StressResult:
    """30 gün boyunca −%50 düşüş — bear piyasa senaryosu."""
    pnl_pct = portfolio_net_exposure * drop_pct
    return StressResult(
        scenario="sustained_drawdown",
        description_tr=f"Bear senaryo: piyasa 30 gün içinde %{drop_pct * -100:.0f} düşer.",
        expected_pnl_pct=float(pnl_pct),
        expected_pnl_usd=float(pnl_pct * equity),
        severity=_classify_severity(pnl_pct),
    )


def stress_funding_spike(portfolio_gross_exposure: float,
                         equity: float,
                         annual_cost: float = 0.30,
                         days: int = 7) -> StressResult:
    """
    Sürekli vadeli kontratlarda funding patlaması: yıllık 30%'a denk gelen
    funding 7 gün sürerse maliyet ≈ 30% × 7/365 = ~%0.58.
    Yalnızca gross exposure üzerinden etkilenir (her iki yönde de funding ödenir).
    """
    cost_pct = -annual_cost * days / 365.0
    pnl_pct = portfolio_gross_exposure * cost_pct
    return StressResult(
        scenario="funding_spike",
        description_tr=(
            f"Funding patlaması: yıllık %{annual_cost * 100:.0f} oranı "
            f"{days} gün sürer."
        ),
        expected_pnl_pct=float(pnl_pct),
        expected_pnl_usd=float(pnl_pct * equity),
        severity=_classify_severity(pnl_pct),
    )


def stress_liquidity_withdrawal(portfolio_gross_exposure: float,
                                equity: float,
                                slippage_pct: float = 0.05) -> StressResult:
    """Acil çıkışta her pozisyonda %5 ekstra slipaj."""
    pnl_pct = -slippage_pct * portfolio_gross_exposure
    return StressResult(
        scenario="liquidity_withdrawal",
        description_tr=(
            f"Likidite çekilmesi: acil çıkışta pozisyon başına %{slippage_pct * 100:.0f} "
            "slipaj."
        ),
        expected_pnl_pct=float(pnl_pct),
        expected_pnl_usd=float(pnl_pct * equity),
        severity=_classify_severity(pnl_pct),
    )


def _classify_severity(pnl_pct: float) -> str:
    p = abs(pnl_pct)
    if p < 0.05:
        return "minor"
    if p < 0.15:
        return "moderate"
    if p < 0.30:
        return "severe"
    return "critical"


# ---------------------------------------------------------------------------
# Risk motoru ana sınıfı
# ---------------------------------------------------------------------------

class RiskEngine:
    """Portföy düzeyinde VaR/CVaR + stres + risk-of-ruin orkestratörü."""

    def __init__(self, config: Optional[RiskConfig] = None):
        self.cfg = config or RiskConfig()

    def compute_portfolio_returns(self,
                                  weights: Mapping[str, float],
                                  closes: Mapping[str, pd.Series]) -> pd.Series:
        """Ağırlıklı portföy getirisi serisi (signed)."""
        if not weights:
            return pd.Series(dtype=float)
        frames = []
        for sym, w in weights.items():
            if sym not in closes:
                continue
            r = closes[sym].pct_change().rename(sym) * float(w)
            frames.append(r)
        if not frames:
            return pd.Series(dtype=float)
        df = pd.concat(frames, axis=1, join="inner").dropna()
        return df.sum(axis=1)

    def analyze_portfolio(self,
                          portfolio_plan: Dict,
                          closes: Optional[Mapping[str, pd.Series]] = None,
                          equity_usd: Optional[float] = None,
                          win_rate: float = 0.52,
                          win_loss_ratio: float = 1.4,
                          risk_per_trade: float = 0.005) -> RiskReport:
        """
        portfolio_plan: PortfolioPlan.to_dict() çıktısı.
        closes: sembollerin kapanış serileri (VaR için gerekli).
        """
        equity = float(equity_usd if equity_usd is not None else
                       sum(p["notional_usd"] for p in portfolio_plan["positions"]) /
                       max(portfolio_plan["total_gross_exposure"], 1e-6))

        # Ağırlık sözlüğü (yönlü)
        signed_weights = {
            p["symbol"]: p["weight"] * (1 if p["side"] == "long" else -1)
            for p in portfolio_plan["positions"]
        }

        var_results: List[VaRResult] = []
        if closes:
            port_rets = self.compute_portfolio_returns(signed_weights, closes)
            if len(port_rets) >= 30:
                for conf in self.cfg.confidence_levels:
                    h_var, h_cvar = historical_var(port_rets, conf, self.cfg.horizon_periods)
                    p_var, p_cvar = parametric_var(port_rets, conf, self.cfg.horizon_periods)
                    mc_var, mc_cvar = monte_carlo_var(
                        port_rets, conf, self.cfg.horizon_periods,
                        n_paths=self.cfg.monte_carlo_paths,
                        seed=self.cfg.monte_carlo_seed,
                    )
                    for method, v, c in (
                        ("historical", h_var, h_cvar),
                        ("parametric", p_var, p_cvar),
                        ("monte_carlo", mc_var, mc_cvar),
                    ):
                        var_results.append(VaRResult(
                            method=method,
                            confidence=conf,
                            horizon_periods=self.cfg.horizon_periods,
                            var_pct=float(v),
                            cvar_pct=float(c),
                            var_usd=float(v * equity),
                            cvar_usd=float(c * equity),
                        ))

        # Stres senaryoları
        gross = float(portfolio_plan.get("total_gross_exposure", 0.0))
        net   = float(portfolio_plan.get("total_net_exposure", 0.0))
        stress_results = [
            stress_flash_crash(net, gross, equity,
                               self.cfg.flash_crash_pct,
                               self.cfg.flash_crash_btc_beta_default),
            stress_sustained_drawdown(net, equity, self.cfg.sustained_drawdown_pct),
            stress_funding_spike(gross, equity, self.cfg.funding_spike_annual_cost,
                                 self.cfg.funding_spike_days),
            stress_liquidity_withdrawal(gross, equity, self.cfg.liquidity_slippage_pct),
        ]

        # Risk-of-ruin
        ror = risk_of_ruin(
            win_rate=win_rate,
            win_loss_ratio=win_loss_ratio,
            risk_per_trade=risk_per_trade,
            ruin_threshold=self.cfg.ruin_threshold_pct,
            num_trades=self.cfg.ruin_num_trades,
        )

        # Notlar
        notes: List[str] = []
        # En kötü senaryo
        worst = min(stress_results, key=lambda s: s.expected_pnl_pct, default=None)
        if worst:
            notes.append(
                f"En kötü stres senaryosu '{worst.scenario}' "
                f"({worst.severity}): tahmini PnL ≈ {worst.expected_pnl_pct:+.2%} "
                f"(≈ ${worst.expected_pnl_usd:+,.0f})."
            )
        if var_results:
            v95 = next((v for v in var_results
                        if v.confidence == 0.95 and v.method == "historical"), None)
            if v95:
                notes.append(
                    f"1-günlük %95 historical VaR ≈ {v95.var_pct:+.2%} "
                    f"(${v95.var_usd:+,.0f}); CVaR ≈ {v95.cvar_pct:+.2%}."
                )
        notes.append(
            f"Risk-of-ruin tahmini (200 trade, %{self.cfg.ruin_threshold_pct * 100:.0f} "
            f"kayıp eşiği, win={win_rate:.2f}, R={win_loss_ratio:.2f}, "
            f"risk={risk_per_trade:.2%}): {ror:.2f}%."
        )
        if ror > 5.0:
            notes.append(
                f"⚠️ Risk-of-ruin %{ror:.1f}; kabul edilebilir genelde <%1. "
                "Pozisyon başına riski azaltın veya R'yi artırın."
            )

        return RiskReport(
            portfolio_equity_usd=equity,
            var_results=var_results,
            stress_results=stress_results,
            risk_of_ruin_pct=ror,
            notes_tr=notes,
        )


__all__ = [
    "RiskEngine", "RiskConfig", "RiskReport",
    "VaRResult", "StressResult",
    "historical_var", "parametric_var", "monte_carlo_var",
    "risk_of_ruin",
    "stress_flash_crash", "stress_sustained_drawdown",
    "stress_funding_spike", "stress_liquidity_withdrawal",
]
