"""
astrogate_backtest_v1.py
========================
AstroGate Vektörel Backtest Motoru — v1.0
(v6.9.0 sürümü için yeni eklenen modül)

Sinyal serisini (long=+1, short=-1, flat=0) alıp performansı hesaplar:

  • Vektörel PnL (long/short/flat) — gecikmeyle bir bar
  • Trade-bazlı metrikler: win-rate, profit factor, expectancy,
    ortalama kazanç/kayıp, ardışık kayıp, ortalama trade süresi
  • Risk-uyarlı metrikler: Sharpe, Sortino, Calmar, max DD
  • Walk-forward analizi (basit eğitim/test bölmesi)
  • Bootstrap Monte Carlo (trade resampling ile equity yolu güven aralıkları)
  • İşlem maliyetleri: komisyon (bps) ve slipaj (bps)

Bu modül, gerçek emir yürütmeyi simüle etmez; analist/stratejist
sinyallerinin geçmiş veride nasıl performans gösterdiğini değerlendirir.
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
class TradeRecord:
    entry_idx: int
    exit_idx: int
    side: int                 # +1 long, -1 short
    entry_price: float
    exit_price: float
    pnl_pct: float            # net (maliyetler dahil)
    bars_held: int


@dataclass
class BacktestResult:
    n_bars: int
    n_trades: int
    total_return_pct: float
    cagr_pct: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown_pct: float
    win_rate: float
    profit_factor: float
    expectancy_pct: float     # ortalama trade getirisi
    avg_win_pct: float
    avg_loss_pct: float
    max_consecutive_losses: int
    avg_bars_held: float
    equity_curve: List[float] = field(default_factory=list)
    trades: List[TradeRecord] = field(default_factory=list)
    notes_tr: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["trades"] = [asdict(t) for t in self.trades]
        return d


@dataclass
class BacktestConfig:
    commission_bps: float = 5.0       # tek yön bps (5 bps = %0.05)
    slippage_bps: float = 5.0         # tek yön
    signal_lag_bars: int = 1          # sinyal → emir → fiyat gecikmesi
    allow_short: bool = True
    periods_per_year: float = 24 * 365  # 1h bar varsayımı
    initial_equity: float = 10_000.0


# ---------------------------------------------------------------------------
# Vektörel backtester
# ---------------------------------------------------------------------------

class Backtester:
    """Sinyal serisini geçmişe uygulayıp performans raporu üretir."""

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.cfg = config or BacktestConfig()

    def run(self, close: pd.Series, signal: pd.Series) -> BacktestResult:
        """
        close: kapanış fiyatı serisi
        signal: aynı indeksli +1/0/-1 serisi (bara ait kararla başlar,
                cfg.signal_lag_bars sonra uygulanır)
        """
        if len(close) != len(signal):
            # hizalama: kesişimi al
            df = pd.concat([close.rename("close"), signal.rename("sig")], axis=1).dropna()
            close = df["close"]; signal = df["sig"]

        n = len(close)
        if n < 30:
            return self._empty_result(n, "Yetersiz veri (en az 30 bar gerekir).")

        # Sinyali geciktir
        pos = signal.shift(self.cfg.signal_lag_bars).fillna(0.0)
        if not self.cfg.allow_short:
            pos = pos.clip(lower=0.0)

        # Bar getirileri
        bar_ret = close.pct_change().fillna(0.0)
        gross_strategy_ret = pos * bar_ret

        # İşlem maliyetleri: pozisyon değişiminde tek-yön komisyon + slipaj
        cost_per_side = (self.cfg.commission_bps + self.cfg.slippage_bps) / 10_000.0
        pos_change = pos.diff().fillna(pos)  # ilk pozisyon açılış sayılır
        # Boyut değişimi mutlak hacim kadar maliyet
        costs = pos_change.abs() * cost_per_side
        net_strategy_ret = gross_strategy_ret - costs

        # Equity eğrisi
        equity = (1.0 + net_strategy_ret).cumprod() * self.cfg.initial_equity

        # Trade kayıtlarını çıkar
        trades = self._extract_trades(close, pos, net_strategy_ret)

        # Metrikler
        total_return = float(equity.iloc[-1] / self.cfg.initial_equity - 1.0)
        years = n / self.cfg.periods_per_year
        cagr = float((1.0 + total_return) ** (1.0 / max(years, 1e-9)) - 1.0)

        if net_strategy_ret.std(ddof=0) > 0:
            sharpe = float(net_strategy_ret.mean() / net_strategy_ret.std(ddof=0)
                           * math.sqrt(self.cfg.periods_per_year))
        else:
            sharpe = 0.0

        downside = net_strategy_ret.clip(upper=0.0)
        dd_std = math.sqrt((downside ** 2).mean())
        sortino = (float(net_strategy_ret.mean() / dd_std * math.sqrt(self.cfg.periods_per_year))
                   if dd_std > 0 else 0.0)

        roll_max = equity.cummax()
        dd = (equity / roll_max) - 1.0
        max_dd = float(dd.min())
        calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

        if trades:
            wins = [t for t in trades if t.pnl_pct > 0]
            losses = [t for t in trades if t.pnl_pct < 0]
            win_rate = len(wins) / len(trades)
            gross_win = sum(t.pnl_pct for t in wins)
            gross_loss = -sum(t.pnl_pct for t in losses)
            profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (
                float("inf") if gross_win > 0 else 0.0
            )
            expectancy = float(np.mean([t.pnl_pct for t in trades]))
            avg_win = float(np.mean([t.pnl_pct for t in wins])) if wins else 0.0
            avg_loss = float(np.mean([t.pnl_pct for t in losses])) if losses else 0.0
            max_cons_loss = self._max_consecutive_losses(trades)
            avg_bars = float(np.mean([t.bars_held for t in trades]))
        else:
            win_rate = 0.0; profit_factor = 0.0; expectancy = 0.0
            avg_win = 0.0; avg_loss = 0.0; max_cons_loss = 0; avg_bars = 0.0

        notes: List[str] = []
        if not trades:
            notes.append("Hiç trade üretilmedi; sinyal serisini kontrol edin.")
        else:
            notes.append(
                f"{len(trades)} trade; win-rate={win_rate:.1%}, "
                f"profit factor={profit_factor:.2f}, beklenti={expectancy:+.3%}/trade."
            )
            if profit_factor < 1.1:
                notes.append("Profit factor < 1.1; sistem marjı zayıf, parametre arayışı gerekli.")
            if max_dd < -0.30:
                notes.append(
                    f"Max DD = {max_dd:.1%}; risk yönetimi sıkılaştırılmalı."
                )
            if max_cons_loss > 8:
                notes.append(
                    f"Ardışık {max_cons_loss} kayıp gözlendi; psikolojik dayanıklılık ve "
                    "pozisyon büyüklüğü buna göre planlanmalı."
                )

        return BacktestResult(
            n_bars=n,
            n_trades=len(trades),
            total_return_pct=total_return,
            cagr_pct=cagr,
            sharpe=sharpe,
            sortino=sortino,
            calmar=calmar,
            max_drawdown_pct=max_dd,
            win_rate=win_rate,
            profit_factor=profit_factor,
            expectancy_pct=expectancy,
            avg_win_pct=avg_win,
            avg_loss_pct=avg_loss,
            max_consecutive_losses=max_cons_loss,
            avg_bars_held=avg_bars,
            equity_curve=equity.tolist(),
            trades=trades,
            notes_tr=notes,
        )

    # ---- Walk-Forward analizi ----
    def walk_forward(self,
                     close: pd.Series,
                     signal_factory,
                     train_bars: int = 1000,
                     test_bars: int = 200,
                     step_bars: Optional[int] = None) -> List[BacktestResult]:
        """
        signal_factory: (close_train, close_test) -> test üzerinde uygulanacak sinyal serisi
        train_bars/test_bars: kayan pencere boyutları.
        """
        step = step_bars or test_bars
        n = len(close)
        if n < train_bars + test_bars:
            return []
        results: List[BacktestResult] = []
        start = 0
        while start + train_bars + test_bars <= n:
            train = close.iloc[start: start + train_bars]
            test  = close.iloc[start + train_bars: start + train_bars + test_bars]
            sig = signal_factory(train, test)
            res = self.run(test, sig)
            results.append(res)
            start += step
        return results

    # ---- Monte Carlo (trade resampling) ----
    def monte_carlo_equity_paths(self,
                                 trades: List[TradeRecord],
                                 n_paths: int = 5000,
                                 path_length: Optional[int] = None,
                                 seed: int = 42) -> Dict[str, float]:
        """
        Trade'leri yerine koyarak örnekle, equity yolları üret.
        Dönüş: medyan, %5 ve %95 kuantilleri ve ruin olasılığı (-%50).
        """
        if not trades:
            return {"median_return": 0.0, "p05_return": 0.0, "p95_return": 0.0,
                    "ruin_prob_50pct": 0.0}
        rng = np.random.default_rng(seed)
        pnls = np.array([t.pnl_pct for t in trades])
        path_length = path_length or len(trades)
        samples = rng.choice(pnls, size=(n_paths, path_length), replace=True)
        path_log = np.cumsum(np.log1p(samples), axis=1)
        path_eq = np.exp(path_log)
        final = path_eq[:, -1] - 1.0
        ruin = (path_eq.min(axis=1) <= 0.5).mean()
        return {
            "median_return": float(np.median(final)),
            "p05_return": float(np.quantile(final, 0.05)),
            "p95_return": float(np.quantile(final, 0.95)),
            "ruin_prob_50pct": float(ruin),
        }

    # ---- Yardımcılar ----
    def _extract_trades(self, close: pd.Series, pos: pd.Series,
                        net_ret: pd.Series) -> List[TradeRecord]:
        trades: List[TradeRecord] = []
        n = len(close)
        i = 0
        while i < n:
            cur = float(pos.iloc[i])
            if cur == 0.0:
                i += 1; continue
            start = i
            side = int(np.sign(cur))
            entry = float(close.iloc[i])
            # Aynı yönde devam ettiği sürece tut
            while i + 1 < n and np.sign(pos.iloc[i + 1]) == side:
                i += 1
            exit_idx = i
            exit_price = float(close.iloc[exit_idx])
            # Bu trade'in net getirisi: net_ret toplamı bu aralıkta
            seg_net = net_ret.iloc[start: exit_idx + 1]
            pnl = float((1.0 + seg_net).prod() - 1.0)
            trades.append(TradeRecord(
                entry_idx=start, exit_idx=exit_idx, side=side,
                entry_price=entry, exit_price=exit_price,
                pnl_pct=pnl, bars_held=exit_idx - start + 1,
            ))
            i = exit_idx + 1
        return trades

    @staticmethod
    def _max_consecutive_losses(trades: List[TradeRecord]) -> int:
        max_run = 0; run = 0
        for t in trades:
            if t.pnl_pct < 0:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        return max_run

    def _empty_result(self, n: int, msg: str) -> BacktestResult:
        return BacktestResult(
            n_bars=n, n_trades=0,
            total_return_pct=0.0, cagr_pct=0.0,
            sharpe=0.0, sortino=0.0, calmar=0.0, max_drawdown_pct=0.0,
            win_rate=0.0, profit_factor=0.0, expectancy_pct=0.0,
            avg_win_pct=0.0, avg_loss_pct=0.0,
            max_consecutive_losses=0, avg_bars_held=0.0,
            equity_curve=[], trades=[], notes_tr=[msg],
        )


# ---------------------------------------------------------------------------
# Hazır sinyal üretici örnekleri (referans amaçlı)
# ---------------------------------------------------------------------------

def signal_from_ema_cross(close: pd.Series, fast: int = 21, slow: int = 55,
                          allow_short: bool = True) -> pd.Series:
    """EMA fast > slow → +1; tersi → -1 (allow_short=False ise 0)."""
    ef = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    es = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    sig = np.where(ef > es, 1.0, -1.0 if allow_short else 0.0)
    return pd.Series(sig, index=close.index).fillna(0.0)


def signal_from_rsi_reversal(close: pd.Series, period: int = 14,
                             oversold: float = 30, overbought: float = 70) -> pd.Series:
    """RSI < 30 → +1 (long), RSI > 70 → -1 (short); aksi takdirde son sinyalde kal."""
    from astrogate_analyst_v1 import rsi as rsi_fn
    r = rsi_fn(close, period)
    sig = np.where(r < oversold, 1.0, np.where(r > overbought, -1.0, np.nan))
    s = pd.Series(sig, index=close.index).ffill().fillna(0.0)
    return s


__all__ = [
    "Backtester", "BacktestConfig", "BacktestResult", "TradeRecord",
    "signal_from_ema_cross", "signal_from_rsi_reversal",
]
