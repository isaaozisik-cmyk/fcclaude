"""AstroGate Adaptive Quant Terminal v6.

This module is intentionally self-contained so the Colab build can stay as a
single notebook file. It adds the institutional scanner/risk/playbook layer on
top of the original Gate.io scanner without requiring live trading permissions.

Design goals:
- Multi-stage universe -> technical -> microstructure -> strategy funnel
- Strategy playbooks with explainable scoring
- Liquidity gate and no-trade intelligence
- Backtest/expectancy approximation with fee+slippage cost
- Bayesian signal confidence and confidence interval
- Portfolio/risk guardrails and alert levels
- Optional direct Gate.io or Binance TR public REST scan; no private keys required
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import copy
import csv
import io
import json
import math
import os
import re
import threading
import time

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

VERSION = "v6.5.0-net-positioning-intelligence"
DEFAULT_API_BASES = [
    "https://api.gateio.ws/api/v4",
    "https://api.gateeu.com/api/v4",
    "https://api.gate.us/api/v4",
]
BINANCE_TR_SITE_BASE = "https://www.binance.tr"
BINANCE_TR_DATA_BASES = [
    "https://api.binance.me",
    "https://www.binance.tr",
]
BINANCE_TR_CLOUD_BASE = "https://cloudme-tr.2meta.app"
KNOWN_QUOTE_ASSETS = ("USDT", "TRY", "FDUSD", "USDC", "BTC", "ETH", "BNB", "EUR", "USD")
HEADERS = {
    "Accept": "application/json",
    "Content-Type": "application/json",
    "User-Agent": "astrogate-adaptive-quant-terminal-v6.5.0-net-positioning-intelligence/1.0",
}
LEVERAGED_PAIR_RE = re.compile(
    r"(?:\d+[LS]$|[235]L$|[235]S$|BULL$|BEAR$|HALF$|HEDGE$|MOON$|DOWN$|UP$)",
    re.IGNORECASE,
)
STABLE_BASES = {
    "USDT", "USDC", "DAI", "TUSD", "FDUSD", "USDD", "BUSD", "EUR", "USD", "TRY", "BRL", "JPY", "GBP",
}

# Binance TR symbols endpoint is the authoritative source. This compact fallback
# keeps Colab scans usable when that endpoint is temporarily blocked, rate-limited,
# or unavailable from the runtime network. Unsupported pairs are skipped later when
# kline requests return no data.
BINANCE_TR_FALLBACK_BASES = (
    "BTC", "ETH", "BNB", "SOL", "XRP", "AVAX", "DOGE", "ADA", "LINK", "TRX",
    "DOT", "LTC", "SHIB", "PEPE", "NEAR", "APT", "ARB", "OP", "ATOM", "UNI",
    "INJ", "FET", "RENDER", "SUI", "TON", "WLD", "ENA", "SEI", "ETC", "FIL",
    "AAVE", "CHZ", "MANA", "SAND", "AXS", "GALA", "CAKE", "ENS", "ALGO", "ICP",
    "POL", "HBAR", "EOS", "XLM",
)


def make_binance_tr_fallback_symbols(quote_assets: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    quotes = normalize_quote_assets(quote_assets, "binance_tr") if "normalize_quote_assets" in globals() else tuple(quote_assets or ("TRY", "USDT"))
    rows: List[Dict[str, Any]] = []
    for quote in quotes or ("TRY", "USDT"):
        quote = str(quote or "").upper().strip()
        if not quote:
            continue
        for base in BINANCE_TR_FALLBACK_BASES:
            if base == quote:
                continue
            rows.append({
                "type": 1,
                "symbol": f"{base}_{quote}",
                "baseAsset": base,
                "quoteAsset": quote,
                "basePrecision": 8,
                "quotePrecision": 8,
                "spotTradingEnable": 1,
                "marginTradingEnable": 0,
                "exchange": "binance_tr",
                "trade_url": default_trade_url(f"{base}_{quote}", "binance_tr") if "default_trade_url" in globals() else "",
                "fallback_symbol": True,
            })
    return rows


def normalize_direct_exchange(exchange: Any = "gateio") -> str:
    """Normalize exchange aliases used by Colab cells, portal and API calls."""
    value = str(exchange or "gateio").strip().lower().replace(".", "").replace("-", "_")
    if value in {"binance_tr", "trbinance", "tr_binance", "binancetr", "binancetrcom", "trbinancecom", "binancetrcomtr"}:
        return "binance_tr"
    if value in {"gate", "gateio", "gate_io"}:
        return "gateio"
    return "gateio"


def normalize_quote_assets(quote_assets: Optional[Sequence[str]] = None, exchange: Any = "gateio") -> Tuple[str, ...]:
    """Return uppercase quote assets. Binance TR defaults to TRY+USDT, Gate defaults to USDT."""
    exchange_id = normalize_direct_exchange(exchange)
    raw: List[str] = []
    if isinstance(quote_assets, str):
        raw = [x.strip() for x in re.split(r"[,;\s]+", quote_assets) if x.strip()]
    elif quote_assets is not None:
        raw = [str(x).strip() for x in quote_assets if str(x or "").strip()]
    if not raw:
        raw = ["TRY", "USDT"] if exchange_id == "binance_tr" else ["USDT"]
    out: List[str] = []
    for item in raw:
        asset = re.sub(r"[^A-Za-z0-9]", "", item).upper()
        if asset and asset not in out:
            out.append(asset)
    return tuple(out or (["TRY", "USDT"] if exchange_id == "binance_tr" else ["USDT"]))


def pair_to_compact_symbol(pair: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(pair or "").upper())


def normalize_pair_symbol(pair: Any, default_quote: str = "USDT", exchange: Any = "gateio") -> str:
    """Normalize BTCUSDT / BTC-USDT / BTC/USDT / BTC to BTC_USDT style."""
    raw = str(pair or "").upper().strip().replace("-", "_").replace("/", "_").replace(" ", "")
    default_quote = re.sub(r"[^A-Za-z0-9]", "", str(default_quote or ("TRY" if normalize_direct_exchange(exchange) == "binance_tr" else "USDT")).upper())
    if not raw:
        return ""
    if "_" in raw:
        left, right = raw.rsplit("_", 1)
        return f"{left}_{right}" if left and right else raw
    for quote in sorted(set(KNOWN_QUOTE_ASSETS + (default_quote,)), key=len, reverse=True):
        if raw.endswith(quote) and len(raw) > len(quote):
            return f"{raw[:-len(quote)]}_{quote}"
    return f"{raw}_{default_quote}"


def default_trade_url(pair: Any, exchange: Any = "gateio") -> str:
    pair = normalize_pair_symbol(pair, exchange=exchange)
    if not pair:
        return ""
    if normalize_direct_exchange(exchange) == "binance_tr":
        return f"https://www.binance.tr/trade/{pair}"
    return f"https://www.gate.io/trade/{pair}"


def unwrap_exchange_data(payload: Any) -> Any:
    """Binance TR public endpoints often wrap market data under code/msg/data."""
    if isinstance(payload, dict) and "data" in payload and ("code" in payload or "msg" in payload or "timestamp" in payload):
        return payload.get("data")
    return payload

_CACHE_LOCK = threading.Lock()
_DIRECT_SCAN_CACHE: Dict[str, Any] = {
    "last_scan_at": None,
    "payload": None,
    "error": None,
}
_PAPER_LEDGER_LOCK = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return float(default)
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return float(default)
        return out
    except Exception:
        return float(default)


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return int(default)


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(max(low, min(high, float(value))))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def zscore_latest(series: pd.Series, window: int = 40) -> float:
    s = pd.Series(series).dropna().tail(window)
    if len(s) < 5:
        return 0.0
    sd = float(s.std(ddof=0))
    if sd <= 1e-12:
        return 0.0
    return float((s.iloc[-1] - s.mean()) / sd)


def rank_percentile(values: Iterable[float], value: float) -> float:
    s = pd.Series(list(values), dtype="float64").dropna()
    if len(s) < 4:
        return 0.5
    return float((s <= float(value)).mean())


def linreg_slope_pct(series: pd.Series, window: int = 20) -> float:
    s = pd.Series(series, dtype="float64").replace([np.inf, -np.inf], np.nan).dropna().tail(window)
    if len(s) < 5 or safe_float(s.iloc[-1]) <= 0:
        return 0.0
    y = np.log(np.maximum(s.values.astype(float), 1e-12))
    x = np.arange(len(y), dtype=float)
    slope = np.polyfit(x, y, 1)[0]
    return float(slope * 100.0 * len(y))


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    s = pd.Series(series, dtype="float64")
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)


def atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return (atr / close.replace(0, np.nan) * 100.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    return dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().fillna(18.0)


def bollinger_width_pct(close: pd.Series, window: int = 20) -> pd.Series:
    s = pd.Series(close, dtype="float64")
    ma = s.rolling(window).mean()
    sd = s.rolling(window).std(ddof=0)
    return ((4.0 * sd) / ma.replace(0, np.nan) * 100.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _ema(close: pd.Series, span: int) -> pd.Series:
    return pd.Series(close, dtype="float64").ewm(span=span, adjust=False).mean()


def _quality_flag(name: str, ok: bool, note: str = "") -> Dict[str, Any]:
    return {"name": name, "ok": bool(ok), "note": note}


ADVANCED_NUMERIC_KEYS = [
    "hjb_optimal_bid_distance_bps", "hjb_optimal_ask_distance_bps", "hjb_half_spread_bps",
    "hjb_reservation_shift_bps", "hjb_grid_value_gradient", "stochastic_inventory_pct",
    "inventory_risk_score", "inventory_control_score", "optimal_execution_score", "stochastic_no_trade_score",
    "stochastic_position_multiplier", "kalman_eff_price_gap_pct", "kalman_trend_score", "kalman_noise_ratio",
    "latent_regime_score", "hidden_regime_confidence", "particle_squeeze_prob", "particle_momentum_crash_prob",
    "particle_mean_reversion_prob", "particle_momentum_prob", "return_entropy_score", "volume_entropy_score",
    "mutual_info_score", "transfer_entropy_score", "information_edge_score", "entropy_penalty",
    "depth_entropy_score", "entropy_imbalance", "orderflow_entropy_score", "graph_liquidity_score",
    "graph_spoofing_risk", "hidden_liquidity_score", "order_flow_network_score", "spectral_cluster_count",
    "graph_pressure_score", "gp_edge_score", "mean_field_pressure_score",
]


def default_advanced_quant_features() -> Dict[str, Any]:
    return {
        "advanced_quant_ready": False,
        "advanced_quant_note": "Proxy advanced features; candle/order-book verisi bekleniyor",
        "hjb_optimal_bid_distance_bps": 0.0,
        "hjb_optimal_ask_distance_bps": 0.0,
        "hjb_half_spread_bps": 0.0,
        "hjb_reservation_shift_bps": 0.0,
        "hjb_grid_value_gradient": 0.0,
        "stochastic_inventory_pct": 0.0,
        "inventory_risk_score": 50.0,
        "inventory_control_score": 50.0,
        "optimal_execution_score": 50.0,
        "stochastic_no_trade_score": 45.0,
        "stochastic_position_multiplier": 0.72,
        "hidden_regime_label": "latent-neutral",
        "kalman_eff_price_gap_pct": 0.0,
        "kalman_trend_score": 50.0,
        "kalman_noise_ratio": 50.0,
        "latent_regime_score": 50.0,
        "hidden_regime_confidence": 35.0,
        "particle_squeeze_prob": 33.0,
        "particle_momentum_crash_prob": 18.0,
        "particle_mean_reversion_prob": 33.0,
        "particle_momentum_prob": 33.0,
        "return_entropy_score": 50.0,
        "volume_entropy_score": 50.0,
        "mutual_info_score": 35.0,
        "transfer_entropy_score": 35.0,
        "information_edge_score": 45.0,
        "entropy_penalty": 12.0,
        "depth_entropy_score": 50.0,
        "entropy_imbalance": 50.0,
        "orderflow_entropy_score": 50.0,
        "graph_liquidity_score": 50.0,
        "graph_spoofing_risk": 25.0,
        "hidden_liquidity_score": 45.0,
        "order_flow_network_score": 50.0,
        "spectral_cluster_count": 1.0,
        "graph_pressure_score": 0.0,
        "gp_edge_score": 50.0,
        "mean_field_pressure_score": 50.0,
    }


def _normalized_entropy(values: Sequence[float]) -> float:
    arr = np.array([safe_float(v, 0.0) for v in values], dtype=float)
    arr = np.abs(arr[np.isfinite(arr)])
    if arr.size <= 1 or float(arr.sum()) <= 1e-12:
        return 0.0
    p = arr / max(float(arr.sum()), 1e-12)
    h = -float(np.sum(p * np.log(p + 1e-12)))
    return clamp(100.0 * h / max(math.log(len(p)), 1e-12), 0, 100)


def _discrete_entropy(values: Sequence[float], bins: int = 6) -> float:
    arr = np.array([safe_float(v, 0.0) for v in values], dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 8 or float(np.std(arr)) <= 1e-12:
        return 0.0
    hist, _ = np.histogram(arr, bins=max(2, int(bins)))
    return _normalized_entropy(hist)


def _mutual_information_discrete(x: Sequence[float], y: Sequence[float], bins: int = 5) -> float:
    xa = np.array([safe_float(v, 0.0) for v in x], dtype=float)
    ya = np.array([safe_float(v, 0.0) for v in y], dtype=float)
    n = min(len(xa), len(ya))
    if n < 16:
        return 0.0
    xa, ya = xa[-n:], ya[-n:]
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if len(xa) < 16 or float(np.std(xa)) <= 1e-12 or float(np.std(ya)) <= 1e-12:
        return 0.0
    bins = max(2, int(bins))
    xi = np.digitize(xa, np.quantile(xa, np.linspace(0, 1, bins + 1)[1:-1]), right=False)
    yi = np.digitize(ya, np.quantile(ya, np.linspace(0, 1, bins + 1)[1:-1]), right=False)
    joint = np.zeros((bins, bins), dtype=float)
    for a, b in zip(xi, yi):
        joint[min(max(int(a), 0), bins - 1), min(max(int(b), 0), bins - 1)] += 1.0
    pxy = joint / max(joint.sum(), 1e-12)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log((pxy[nz] / (px @ py)[nz]) + 1e-12)))
    hx = -float(np.sum(px[px > 0] * np.log(px[px > 0] + 1e-12)))
    hy = -float(np.sum(py[py > 0] * np.log(py[py > 0] + 1e-12)))
    nmi = mi / max(math.sqrt(max(hx * hy, 1e-12)), 1e-12)
    return clamp(100.0 * nmi, 0, 100)


class RegimeKalmanFilter:
    """Lightweight latent efficient-price and particle-regime detector.

    It uses a 1D Kalman filter on log price and a deterministic particle-style
    regime posterior from latent slope, innovation/noise, squeeze and tail-risk
    statistics. The goal is not to predict price; it gates playbooks when the
    observable price is too noisy for an edge.
    """

    def __init__(self, process_scale: float = 0.055, observation_scale: float = 0.42):
        self.process_scale = float(process_scale)
        self.observation_scale = float(observation_scale)

    def _filter_log_price(self, log_price: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(log_price) == 0:
            return np.array([]), np.array([]), np.array([])
        returns = np.diff(log_price)
        base_var = float(np.nanvar(returns[-120:])) if len(returns) else 1e-6
        q = max(base_var * self.process_scale, 1e-9)
        r = max(base_var * self.observation_scale, 1e-8)
        x = float(log_price[0])
        p_var = 1.0
        latent, innov, gains = [], [], []
        for y in log_price:
            p_pred = p_var + q
            k = p_pred / max(p_pred + r, 1e-12)
            innovation = float(y - x)
            x = x + k * innovation
            p_var = (1.0 - k) * p_pred
            latent.append(x)
            innov.append(innovation)
            gains.append(k)
        return np.array(latent), np.array(innov), np.array(gains)

    def features(self, df: pd.DataFrame) -> Dict[str, Any]:
        close = pd.to_numeric(df.get("close"), errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        out = default_advanced_quant_features()
        if len(close) < 35:
            out.update({"hidden_regime_label": "latent-insufficient", "advanced_quant_note": "Kalman için yetersiz mum"})
            return {k: out[k] for k in out if k in ADVANCED_NUMERIC_KEYS or k in {"hidden_regime_label", "advanced_quant_note", "advanced_quant_ready"}}
        logp = np.log(np.maximum(close.values.astype(float), 1e-12))
        latent, innov, gains = self._filter_log_price(logp)
        latent_price = pd.Series(np.exp(latent), index=close.index)
        gap_pct = (safe_float(close.iloc[-1]) / max(safe_float(latent_price.iloc[-1]), 1e-12) - 1.0) * 100.0
        latent_slope = linreg_slope_pct(latent_price, 24)
        returns = pd.Series(logp).diff().dropna()
        latent_returns = pd.Series(latent).diff().dropna()
        resid = returns.tail(len(latent_returns)).values - latent_returns.tail(len(returns)).values if len(latent_returns) else returns.values
        noise_ratio = clamp(100.0 * float(np.nanstd(resid[-80:])) / max(float(np.nanstd(returns.tail(80))), 1e-9), 0, 100)
        atr_now = safe_float(atr_pct(df, 14).iloc[-1], 0.0)
        bb_now = safe_float(bollinger_width_pct(close, 20).iloc[-1], 0.0)
        bb_rank = rank_percentile(bollinger_width_pct(close, 20).tail(120), bb_now)
        ret12 = safe_float(close.pct_change(12).iloc[-1]) * 100.0
        ret24 = safe_float(close.pct_change(24).iloc[-1]) * 100.0
        squeeze_prob = clamp(100.0 * sigmoid((0.36 - bb_rank) / 0.11) * sigmoid((68.0 - noise_ratio) / 16.0), 0, 100)
        momentum_prob = clamp(100.0 * sigmoid((latent_slope - 1.1) / 2.1) * sigmoid((ret12 + 0.3) / 2.6), 0, 100)
        crash_prob = clamp(100.0 * sigmoid((-ret12 - 3.0) / 2.2) * sigmoid((atr_now - 4.5) / 2.2) * sigmoid((54.0 - latent_slope) / 25.0), 0, 100)
        mean_rev_prob = clamp(100.0 * sigmoid((abs(gap_pct) - max(0.45, atr_now * 0.18)) / max(0.35, atr_now * 0.18)) * sigmoid((72.0 - crash_prob) / 18.0), 0, 100)
        probs = {
            "latent-squeeze": squeeze_prob,
            "latent-momentum": momentum_prob,
            "latent-mean-reversion": mean_rev_prob,
            "latent-crash-risk": crash_prob,
        }
        label, prob = max(probs.items(), key=lambda kv: kv[1])
        latent_score = clamp(0.38 * momentum_prob + 0.24 * squeeze_prob + 0.20 * mean_rev_prob + 0.18 * (100.0 - crash_prob), 0, 100)
        return {
            "advanced_quant_ready": True,
            "hidden_regime_label": label,
            "kalman_eff_price_gap_pct": round(gap_pct, 3),
            "kalman_trend_score": round(clamp(50.0 + latent_slope * 2.6 + ret24 * 0.65, 0, 100), 2),
            "kalman_noise_ratio": round(noise_ratio, 2),
            "latent_regime_score": round(latent_score, 2),
            "hidden_regime_confidence": round(clamp(prob, 0, 100), 2),
            "particle_squeeze_prob": round(squeeze_prob, 2),
            "particle_momentum_crash_prob": round(crash_prob, 2),
            "particle_mean_reversion_prob": round(mean_rev_prob, 2),
            "particle_momentum_prob": round(momentum_prob, 2),
            "advanced_quant_note": "Kalman latent efficient price + particle regime posterior aktif",
        }


class InformationTheoryFeatures:
    """Entropy and information-flow proxies for candle/order-book data."""

    @staticmethod
    def from_candles(df: pd.DataFrame) -> Dict[str, Any]:
        close = pd.to_numeric(df.get("close"), errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        quote_vol = pd.to_numeric(df.get("quote_volume", pd.Series([0] * len(df))), errors="coerce").fillna(0.0)
        if len(close) < 35:
            return {
                "return_entropy_score": 50.0,
                "volume_entropy_score": 50.0,
                "mutual_info_score": 35.0,
                "transfer_entropy_score": 35.0,
                "information_edge_score": 45.0,
                "entropy_penalty": 12.0,
            }
        rets = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna().tail(160).values * 100.0
        vol_chg = pd.Series(quote_vol).pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).tail(len(rets)).values
        return_entropy = _discrete_entropy(rets, bins=7)
        volume_entropy = _discrete_entropy(vol_chg, bins=7)
        mi = _mutual_information_discrete(vol_chg[:-1], rets[1:], bins=5) if len(rets) > 24 else 0.0
        # A compact transfer-entropy proxy: how much previous signed-volume bins explain next return bins.
        signed_flow = np.sign(rets[-len(vol_chg):]) * np.log1p(np.abs(vol_chg[-len(rets):])) if len(vol_chg) else rets
        te = _mutual_information_discrete(signed_flow[:-1], rets[1:], bins=5) if len(rets) > 24 else 0.0
        entropy_penalty = clamp(max(0.0, return_entropy - 72.0) * 0.55 + max(0.0, volume_entropy - 76.0) * 0.35 + max(0.0, 24.0 - mi) * 0.35, 0, 55)
        edge = clamp(0.46 * mi + 0.34 * te + 0.20 * (100.0 - entropy_penalty), 0, 100)
        return {
            "return_entropy_score": round(return_entropy, 2),
            "volume_entropy_score": round(volume_entropy, 2),
            "mutual_info_score": round(mi, 2),
            "transfer_entropy_score": round(te, 2),
            "information_edge_score": round(edge, 2),
            "entropy_penalty": round(entropy_penalty, 2),
        }

    @staticmethod
    def from_orderbook_levels(bids: Sequence[Tuple[float, float]], asks: Sequence[Tuple[float, float]], mid: float) -> Dict[str, Any]:
        bid_q = [p * a for p, a in list(bids)[:40] if p > 0 and a > 0]
        ask_q = [p * a for p, a in list(asks)[:40] if p > 0 and a > 0]
        depth_entropy = _normalized_entropy(bid_q + ask_q)
        n = min(len(bid_q), len(ask_q), 40)
        if n > 1:
            imb_levels = [(bid_q[i] - ask_q[i]) / max(bid_q[i] + ask_q[i], 1e-9) for i in range(n)]
            entropy_imb = _discrete_entropy(imb_levels, bins=6)
        else:
            entropy_imb = 50.0
        concentration = 100.0 - depth_entropy
        orderflow_entropy = clamp(0.62 * depth_entropy + 0.38 * entropy_imb, 0, 100)
        info_edge = clamp(44.0 + 0.22 * concentration + 0.16 * max(0.0, 62.0 - orderflow_entropy), 0, 100)
        return {
            "depth_entropy_score": round(depth_entropy, 2),
            "entropy_imbalance": round(entropy_imb, 2),
            "orderflow_entropy_score": round(orderflow_entropy, 2),
            "information_edge_score": round(info_edge, 2),
            "entropy_penalty": round(clamp(max(0.0, orderflow_entropy - 74.0) * 0.55 + max(0.0, 28.0 - info_edge) * 0.65, 0, 55), 2),
        }


class OrderFlowNetworkFeatures:
    """Graph/spectral order-book features without heavy GNN dependencies."""

    @staticmethod
    def from_orderbook_levels(bids: Sequence[Tuple[float, float]], asks: Sequence[Tuple[float, float]], mid: float) -> Dict[str, Any]:
        levels: List[Tuple[float, float, int]] = []
        for p, a in list(bids)[:25]:
            if p > 0 and a > 0:
                levels.append((p, p * a, 1))
        for p, a in list(asks)[:25]:
            if p > 0 and a > 0:
                levels.append((p, p * a, -1))
        levels.sort(key=lambda x: x[0])
        if len(levels) < 4 or mid <= 0:
            return {
                "graph_liquidity_score": 45.0,
                "graph_spoofing_risk": 30.0,
                "hidden_liquidity_score": 40.0,
                "order_flow_network_score": 45.0,
                "spectral_cluster_count": 1.0,
                "graph_pressure_score": 0.0,
            }
        quotes = np.array([q for _, q, _ in levels], dtype=float)
        sides = np.array([side for _, _, side in levels], dtype=float)
        prices = np.array([p for p, _, _ in levels], dtype=float)
        norm_q = quotes / max(float(np.sum(quotes)), 1e-12)
        near_mask = np.abs(prices / max(mid, 1e-12) - 1.0) <= 0.006
        far_mask = np.abs(prices / max(mid, 1e-12) - 1.0) <= 0.018
        near_depth = float(quotes[near_mask].sum())
        far_depth = float(quotes[far_mask].sum())
        # Spectral clustering proxy: count large liquidity islands vs background.
        mean_q = float(np.mean(quotes))
        std_q = float(np.std(quotes))
        islands = int(np.sum(quotes > mean_q + 1.25 * std_q)) if std_q > 0 else 1
        spectral_clusters = float(clamp(islands, 1, 8))
        wall_ratio = float(np.max(quotes) / max(float(np.median(quotes)), 1e-9))
        side_pressure = float(np.sum(norm_q * sides)) * 100.0
        hidden_liq = clamp(30.0 + 35.0 * sigmoid((far_depth - near_depth) / max(near_depth, 1.0)) + 20.0 * sigmoid((near_depth - 2500.0) / 5000.0) + 15.0 * sigmoid((spectral_clusters - 1.5) / 1.4), 0, 100)
        spoof = clamp(18.0 + 20.0 * sigmoid((wall_ratio - 8.0) / 2.5) + 18.0 * sigmoid((abs(side_pressure) - 42.0) / 14.0) + 18.0 * sigmoid((spectral_clusters - 4.0) / 1.6) - 15.0 * sigmoid((hidden_liq - 58.0) / 12.0), 0, 100)
        graph_liq = clamp(0.55 * hidden_liq + 0.25 * (100.0 - spoof) + 0.20 * sigmoid((far_depth - 5000.0) / 9000.0) * 100.0, 0, 100)
        network_score = clamp(0.45 * graph_liq + 0.28 * (100.0 - spoof) + 0.17 * (50.0 + side_pressure / 2.0) + 0.10 * (100.0 - abs(side_pressure)), 0, 100)
        return {
            "graph_liquidity_score": round(graph_liq, 2),
            "graph_spoofing_risk": round(spoof, 2),
            "hidden_liquidity_score": round(hidden_liq, 2),
            "order_flow_network_score": round(network_score, 2),
            "spectral_cluster_count": round(spectral_clusters, 2),
            "graph_pressure_score": round(clamp(side_pressure, -100, 100), 2),
        }


class StochasticControlStrategy:
    """Avellaneda-Stoikov/Almgren-Chriss inspired HJB control proxy.

    The class solves a small finite-difference inventory value grid and combines
    it with the standard reservation-price / optimal-spread approximation. It is
    designed for quote/risk guidance in a public-data Colab notebook, not for
    autonomous execution.
    """

    def __init__(self, inventory_grid: int = 21, time_steps: int = 28):
        self.inventory_grid = max(9, int(inventory_grid) | 1)
        self.time_steps = max(8, int(time_steps))

    def _finite_difference_gradient(self, sigma_bps: float, gamma: float, kappa: float, inventory_pct: float) -> float:
        q = np.linspace(-1.0, 1.0, self.inventory_grid)
        v = -gamma * (q ** 2) * (1.0 + sigma_bps / 520.0)
        dt = 1.0 / float(self.time_steps)
        for _ in range(self.time_steps):
            grad = np.gradient(v, q)
            buy_intensity = np.exp(-kappa * np.maximum(0.0, 0.5 + grad))
            sell_intensity = np.exp(-kappa * np.maximum(0.0, 0.5 - grad))
            curvature = np.gradient(np.gradient(v, q), q)
            v = v + dt * (0.02 * (buy_intensity + sell_intensity) + 0.015 * curvature - gamma * 0.08 * q ** 2)
            v = np.nan_to_num(v, nan=-1.0, posinf=1.0, neginf=-1.0)
        idx = int(np.argmin(np.abs(q - clamp(inventory_pct / 100.0, -1.0, 1.0))))
        grad = np.gradient(v, q)
        return float(grad[idx])

    def evaluate(self, row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
        last = safe_float(row.get("last_price"), 0.0)
        spread = safe_float(row.get("spread_bps"), safe_float(row.get("spread_proxy_bps"), 18.0)) or 18.0
        liquidity = safe_float(row.get("liquidity_score"), 50.0)
        atr = safe_float(row.get("atr_pct"), 2.4)
        book_imb = clamp(safe_float(row.get("book_imbalance"), 0.0), -100, 100)
        entropy_penalty = safe_float(row.get("entropy_penalty"), 12.0)
        graph_spoof = safe_float(row.get("graph_spoofing_risk"), 25.0)
        risk_mult = {"conservative": 1.28, "balanced": 1.0, "aggressive": 0.78}.get(str(settings.get("key") or "balanced"), 1.0)
        regime_mult = 1.25 if regime.get("mode") in {"risk_off", "defensive", "volatile"} else 0.92 if regime.get("mode") == "risk_on" else 1.0
        gamma = clamp(0.06 * risk_mult * regime_mult + 0.0015 * max(0.0, entropy_penalty - 10.0), 0.025, 0.22)
        sigma_bps = clamp(max(atr * 100.0, 8.0), 8.0, 1200.0)
        depth_1 = safe_float(row.get("depth_bid_1pct_usdt"), 0.0) + safe_float(row.get("depth_ask_1pct_usdt"), 0.0)
        kappa = clamp(0.45 + liquidity / 62.0 + math.log10(depth_1 + 100.0) / 7.5 - spread / 220.0, 0.18, 3.2)
        inventory_pct = clamp(-book_imb * 0.42 + safe_float(row.get("ret_12_pct"), 0.0) * 1.8, -100.0, 100.0)
        grad = self._finite_difference_gradient(sigma_bps, gamma, kappa, inventory_pct)
        reservation_shift = clamp(-inventory_pct * gamma * sigma_bps / 130.0 + grad * 3.0, -240.0, 240.0)
        half_spread = clamp(max(spread / 2.0, 1.0) + 0.055 * sigma_bps * gamma * 10.0 + 6.0 * math.log(1.0 + gamma / max(kappa, 1e-6)) / max(gamma, 1e-6), 2.0, 520.0)
        bid_distance = clamp(half_spread - reservation_shift, 1.0, 750.0)
        ask_distance = clamp(half_spread + reservation_shift, 1.0, 750.0)
        inventory_risk = clamp(18.0 + abs(inventory_pct) * 0.34 + sigma_bps * 0.018 + spread * 0.11 + entropy_penalty * 0.48 + graph_spoof * 0.20 - liquidity * 0.16, 0, 100)
        control = clamp(100.0 - inventory_risk + 0.16 * liquidity + 0.10 * safe_float(row.get("information_edge_score"), 45.0), 0, 100)
        execution = clamp(0.34 * liquidity + 0.23 * control + 0.18 * (100.0 - clamp(spread, 0, 120)) + 0.15 * (100.0 - entropy_penalty) + 0.10 * safe_float(row.get("order_flow_network_score"), 50.0), 0, 100)
        no_trade = clamp(inventory_risk * 0.54 + entropy_penalty * 0.44 + graph_spoof * 0.24 + max(0.0, spread - 65.0) * 0.42 - execution * 0.16, 0, 100)
        position_mult = clamp((100.0 - inventory_risk) / 82.0 * (liquidity / 64.0) * ((100.0 - entropy_penalty) / 90.0), 0.05, 1.18)
        return {
            "hjb_optimal_bid_distance_bps": round(bid_distance, 2),
            "hjb_optimal_ask_distance_bps": round(ask_distance, 2),
            "hjb_half_spread_bps": round(half_spread, 2),
            "hjb_reservation_shift_bps": round(reservation_shift, 2),
            "hjb_grid_value_gradient": round(grad, 4),
            "stochastic_inventory_pct": round(inventory_pct, 2),
            "inventory_risk_score": round(inventory_risk, 2),
            "inventory_control_score": round(control, 2),
            "optimal_execution_score": round(execution, 2),
            "stochastic_no_trade_score": round(no_trade, 2),
            "stochastic_position_multiplier": round(position_mult, 3),
        }


class QuantumInspiredPortfolioOptimizer:
    """Classical QUBO/simulated-annealing selector for candidate lists."""

    def __init__(self, max_assets: int = 18, risk_aversion: float = 0.72, correlation_penalty: float = 0.24, seed: int = 42):
        self.max_assets = max(3, int(max_assets))
        self.risk_aversion = float(risk_aversion)
        self.correlation_penalty = float(correlation_penalty)
        self.seed = int(seed)

    @staticmethod
    def _feature_vector(c: Dict[str, Any]) -> np.ndarray:
        m = c.get("metrics") or {}
        return np.array([
            safe_float(m.get("trend_quality"), 50.0) / 100.0,
            safe_float(m.get("momentum_score"), 50.0) / 100.0,
            safe_float(m.get("hazard_score"), 50.0) / 100.0,
            safe_float(m.get("atr_pct"), 2.0) / 20.0,
            safe_float(m.get("information_edge_score"), 45.0) / 100.0,
            safe_float(m.get("graph_pressure_score"), 0.0) / 100.0,
        ], dtype=float)

    def optimize(self, candidates: List[Dict[str, Any]], settings: Dict[str, Any]) -> Dict[str, Any]:
        pool = [c for c in candidates if c.get("status") in {"AL ADAYI", "SHORT ADAYI", "TEYİT BEKLE", "İZLE"}]
        pool = sorted(pool, key=lambda c: -safe_float(c.get("final_score"), 0.0))[: min(len(pool), max(8, self.max_assets * 3))]
        n = len(pool)
        if n == 0:
            return {"ok": False, "selected_pairs": [], "weights": {}, "recommended_portal_limit": self.max_assets, "note": "Optimizer için aday yok"}
        mu = np.array([
            0.46 * safe_float(c.get("final_score"), 0.0) / 100.0
            + 0.22 * safe_float((c.get("confidence") or {}).get("posterior_pct"), 0.0) / 100.0
            + 0.18 * max(-0.5, min(1.8, safe_float((c.get("expectancy") or {}).get("expectancy_r"), 0.0))) / 1.8
            + 0.14 * safe_float((c.get("metrics") or {}).get("information_edge_score"), 45.0) / 100.0
            for c in pool
        ], dtype=float)
        risk = np.array([
            0.40 * safe_float((c.get("metrics") or {}).get("hazard_score"), 50.0) / 100.0
            + 0.28 * safe_float((c.get("metrics") or {}).get("inventory_risk_score"), 50.0) / 100.0
            + 0.20 * safe_float((c.get("metrics") or {}).get("entropy_penalty"), 15.0) / 55.0
            + 0.12 * safe_float((c.get("metrics") or {}).get("graph_spoofing_risk"), 25.0) / 100.0
            for c in pool
        ], dtype=float)
        feats = np.vstack([self._feature_vector(c) for c in pool])
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
        corr = (feats / norms) @ (feats / norms).T
        np.fill_diagonal(corr, 0.0)
        target = int(clamp(self.max_assets * (0.55 if settings.get("key") == "conservative" else 0.90 if settings.get("key") == "aggressive" else 0.72), 3, min(n, self.max_assets)))

        def objective(x: np.ndarray) -> float:
            count = int(x.sum())
            corr_pen = float(x @ corr @ x) / max(count * max(count - 1, 1), 1) if count > 1 else 0.0
            size_pen = 0.04 * abs(count - target)
            return float(mu @ x - self.risk_aversion * (risk @ x) - self.correlation_penalty * corr_pen - size_pen)

        rng = np.random.default_rng(self.seed)
        x = np.zeros(n, dtype=float)
        order = np.argsort(-(mu - self.risk_aversion * risk))[:target]
        x[order] = 1.0
        best_x = x.copy()
        best_obj = objective(x)
        temp = 0.18
        for step in range(420):
            j = int(rng.integers(0, n))
            x_new = x.copy()
            x_new[j] = 1.0 - x_new[j]
            if x_new.sum() < 1 or x_new.sum() > self.max_assets:
                continue
            obj = objective(x_new)
            if obj > best_obj or rng.random() < math.exp((obj - objective(x)) / max(temp, 1e-4)):
                x = x_new
            if obj > best_obj:
                best_obj, best_x = obj, x_new.copy()
            temp *= 0.995
        selected = [pool[i] for i in range(n) if best_x[i] > 0.5]
        raw_w = np.array([max(0.01, mu[i] / max(risk[i], 0.08)) for i in range(n) if best_x[i] > 0.5], dtype=float)
        raw_w = raw_w / max(float(raw_w.sum()), 1e-9)
        weights = {str(c.get("pair")): round(float(w) * 100.0, 2) for c, w in zip(selected, raw_w)}
        selected_pairs = [str(c.get("pair")) for c in selected]
        avg_corr = 0.0
        idx = [i for i in range(n) if best_x[i] > 0.5]
        if len(idx) > 1:
            sub = corr[np.ix_(idx, idx)]
            avg_corr = float(sub.sum() / max(len(idx) * (len(idx) - 1), 1))
        return {
            "ok": True,
            "method": "classical QUBO simulated annealing",
            "objective_score": round(best_obj, 4),
            "selected_pairs": selected_pairs,
            "weights": weights,
            "candidate_pool": n,
            "target_assets": target,
            "recommended_portal_limit": int(clamp(max(self.max_assets, len(selected) + 4), 8, 42)),
            "avg_pair_correlation_proxy": round(avg_corr, 3),
            "constraints": ["mean-variance", "liquidity", "inventory risk", "entropy", "correlation"],
        }


class BayesianMeanFieldOrderFlowModel:
    """Cross-sectional GP/mean-field proxy over order-flow network features."""

    @staticmethod
    def apply(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not candidates:
            return {"ok": False, "market_pressure": 0.0, "gp_edge_avg": 50.0, "note": "Aday yok"}
        pressures = []
        gp_edges = []
        for c in candidates:
            m = c.get("metrics") or {}
            pressure = safe_float(m.get("graph_pressure_score"), 0.0)
            info = safe_float(m.get("information_edge_score"), 45.0)
            spoof = safe_float(m.get("graph_spoofing_risk"), 25.0)
            inv = safe_float(m.get("inventory_risk_score"), 50.0)
            latent = safe_float(m.get("latent_regime_score"), 50.0)
            gp = clamp(0.30 * info + 0.25 * latent + 0.20 * (100.0 - spoof) + 0.15 * (100.0 - inv) + 0.10 * (50.0 + pressure / 2.0), 0, 100)
            m["gp_edge_score"] = round(gp, 2)
            m["mean_field_pressure_score"] = round(clamp(50.0 + pressure / 2.0 - spoof * 0.18 + info * 0.12, 0, 100), 2)
            pressures.append(pressure)
            gp_edges.append(gp)
        return {
            "ok": True,
            "market_pressure": round(float(np.mean(pressures)), 2) if pressures else 0.0,
            "gp_edge_avg": round(float(np.mean(gp_edges)), 2) if gp_edges else 50.0,
            "note": "GP/mean-field proxy: order-flow graph, entropy, hidden regime ve inventory risk birleşimi",
        }


def enrich_advanced_quant_fields(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    defaults = default_advanced_quant_features()
    # Candle-free rows receive stable proxies from existing scanner metrics.
    trend = safe_float(out.get("trend_quality"), 50.0)
    signal = safe_float(out.get("signal_score"), 50.0)
    squeeze = safe_float(out.get("squeeze_score"), safe_float(out.get("consolidation_score"), 50.0))
    hazard = safe_float(out.get("hazard_score"), 50.0)
    liquidity = safe_float(out.get("liquidity_score"), infer_liquidity_from_volume(out) if "infer_liquidity_from_volume" in globals() else 50.0)
    if "particle_squeeze_prob" not in out:
        out["particle_squeeze_prob"] = round(clamp(0.72 * squeeze + 0.28 * (100.0 - hazard), 0, 100), 2)
    if "particle_momentum_prob" not in out:
        out["particle_momentum_prob"] = round(clamp(0.50 * trend + 0.30 * signal + 0.20 * (100.0 - hazard), 0, 100), 2)
    if "particle_mean_reversion_prob" not in out:
        out["particle_mean_reversion_prob"] = round(clamp(0.55 * safe_float(out.get("bottom_score"), 45.0) + 0.25 * (100.0 - trend) + 0.20 * (100.0 - hazard), 0, 100), 2)
    if "particle_momentum_crash_prob" not in out:
        out["particle_momentum_crash_prob"] = round(clamp(0.62 * hazard + 0.18 * max(0.0, 48.0 - trend) + 0.20 * safe_float(out.get("pump_risk"), hazard), 0, 100), 2)
    if "kalman_trend_score" not in out:
        out["kalman_trend_score"] = round(clamp(0.62 * trend + 0.38 * signal, 0, 100), 2)
    if "latent_regime_score" not in out:
        out["latent_regime_score"] = round(clamp(0.35 * out["particle_momentum_prob"] + 0.22 * out["particle_squeeze_prob"] + 0.22 * out["particle_mean_reversion_prob"] + 0.21 * (100.0 - out["particle_momentum_crash_prob"]), 0, 100), 2)
    if "hidden_regime_label" not in out:
        probs = {"latent-squeeze": safe_float(out.get("particle_squeeze_prob")), "latent-momentum": safe_float(out.get("particle_momentum_prob")), "latent-mean-reversion": safe_float(out.get("particle_mean_reversion_prob")), "latent-crash-risk": safe_float(out.get("particle_momentum_crash_prob"))}
        out["hidden_regime_label"] = max(probs.items(), key=lambda kv: kv[1])[0]
        out["hidden_regime_confidence"] = round(max(probs.values()), 2)
    if "information_edge_score" not in out:
        out["information_edge_score"] = round(clamp(42.0 + 0.20 * (signal - 50.0) + 0.16 * (liquidity - 50.0) - 0.18 * max(0.0, hazard - 60.0), 0, 100), 2)
    if "entropy_penalty" not in out:
        out["entropy_penalty"] = round(clamp(max(0.0, hazard - 62.0) * 0.25 + max(0.0, 38.0 - safe_float(out.get("information_edge_score"), 45.0)) * 0.40, 0, 55), 2)
    for key, value in defaults.items():
        if key not in out or out.get(key) in (None, ""):
            out[key] = value
    # Combine candle and book information edge when both are present.
    candle_edge = safe_float(out.get("information_edge_score"), defaults["information_edge_score"])
    book_edge = safe_float(out.get("book_information_edge_score"), candle_edge)
    out["information_edge_score"] = round(clamp(0.62 * candle_edge + 0.38 * book_edge, 0, 100), 2)
    candle_pen = safe_float(out.get("entropy_penalty"), defaults["entropy_penalty"])
    book_pen = safe_float(out.get("book_entropy_penalty"), candle_pen)
    out["entropy_penalty"] = round(clamp(max(candle_pen, book_pen, 0.45 * safe_float(out.get("orderflow_entropy_score"), 50.0) - 22.0), 0, 55), 2)
    control = StochasticControlStrategy().evaluate(out, regime, settings)
    out.update(control)
    out["gp_edge_score"] = round(clamp(0.28 * safe_float(out.get("information_edge_score"), 45.0) + 0.25 * safe_float(out.get("latent_regime_score"), 50.0) + 0.20 * safe_float(out.get("order_flow_network_score"), 50.0) + 0.17 * safe_float(out.get("inventory_control_score"), 50.0) + 0.10 * (100.0 - safe_float(out.get("entropy_penalty"), 12.0)), 0, 100), 2)
    out["mean_field_pressure_score"] = round(clamp(50.0 + safe_float(out.get("graph_pressure_score"), 0.0) / 2.0 - safe_float(out.get("graph_spoofing_risk"), 25.0) * 0.12 + safe_float(out.get("information_edge_score"), 45.0) * 0.08, 0, 100), 2)
    out["advanced_quant_ready"] = bool(out.get("advanced_quant_ready")) or any(k in row for k in ("kalman_trend_score", "depth_entropy_score", "graph_liquidity_score"))
    return out


@dataclass
class GateApiBudget:
    market_rps: float = 6.0
    candle_rps: float = 6.0
    book_rps: float = 3.0

    def __post_init__(self) -> None:
        self._locks = {"market": threading.Lock(), "candle": threading.Lock(), "book": threading.Lock()}
        self._last = {"market": 0.0, "candle": 0.0, "book": 0.0}

    def acquire(self, bucket: str) -> None:
        bucket = bucket if bucket in self._locks else "market"
        rate = max(0.2, {"market": self.market_rps, "candle": self.candle_rps, "book": self.book_rps}.get(bucket, self.market_rps))
        with self._locks[bucket]:
            now = time.monotonic()
            min_gap = 1.0 / rate
            wait = max(0.0, self._last[bucket] + min_gap - now)
            if wait > 0:
                time.sleep(min(wait, 1.2))
            self._last[bucket] = time.monotonic()


class GatePublicClient:
    """Public REST client for optional direct scans. It never uses private keys."""

    def __init__(self, bases: Optional[Sequence[str]] = None, timeout: int = 15, budget: Optional[GateApiBudget] = None):
        self.bases = [str(x).rstrip("/") for x in (bases or DEFAULT_API_BASES) if str(x or "").strip()]
        self.timeout = int(timeout)
        self.budget = budget or GateApiBudget()
        self.session = requests.Session()
        self.session.trust_env = True
        retry = Retry(
            total=2,
            connect=2,
            read=2,
            status=2,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
            backoff_factor=0.4,
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self.session.headers.update(HEADERS)
        self.active_base = self._discover_base()
        self.probe_results: List[Dict[str, Any]] = []

    def _discover_base(self) -> str:
        last_error = ""
        for base in self.bases:
            try:
                self.budget.acquire("market")
                r = self.session.get(base + "/spot/time", timeout=self.timeout)
                if 200 <= r.status_code < 300:
                    return base
                last_error = f"{base}: HTTP {r.status_code}"
            except Exception as exc:
                last_error = f"{base}: {exc}"
        raise RuntimeError(f"Gate API public base bulunamadı: {last_error}")

    def get(self, path: str, params: Optional[Dict[str, Any]] = None, bucket: str = "market") -> Any:
        bases = [self.active_base] + [b for b in self.bases if b != self.active_base]
        last_error = ""
        for base in bases:
            try:
                self.budget.acquire(bucket)
                r = self.session.get(base + path, params=params or {}, timeout=self.timeout)
                if r.status_code == 429:
                    retry_after = safe_float(r.headers.get("Retry-After"), 0.5)
                    time.sleep(clamp(retry_after, 0.5, 4.0))
                    r = self.session.get(base + path, params=params or {}, timeout=self.timeout)
                if 200 <= r.status_code < 300:
                    self.active_base = base
                    return r.json()
                last_error = f"{base}{path}: HTTP {r.status_code} {r.text[:120]}"
            except Exception as exc:
                last_error = f"{base}{path}: {exc}"
        raise RuntimeError(last_error)

    exchange_id = "gateio"

    def fetch_tickers(self) -> List[Dict[str, Any]]:
        payload = self.get("/spot/tickers", bucket="market")
        return payload if isinstance(payload, list) else []

    def fetch_ticker_for_pair(self, pair: str) -> Dict[str, Any]:
        payload = self.get("/spot/tickers", params={"currency_pair": pair}, bucket="market")
        if isinstance(payload, list) and payload:
            return payload[0] if isinstance(payload[0], dict) else {}
        return payload if isinstance(payload, dict) else {}

    def fetch_currency_pairs(self) -> List[Dict[str, Any]]:
        payload = self.get("/spot/currency_pairs", bucket="market")
        return payload if isinstance(payload, list) else []

    def fetch_lowcap_tokens(self) -> List[str]:
        # Endpoint availability can vary by region/account. Failure is non-fatal.
        for path in ("/wallet/getLowCapExchangeList", "/wallet/get_low_cap_exchange_list"):
            try:
                payload = self.get(path, bucket="market")
                if isinstance(payload, list):
                    out = []
                    for item in payload:
                        if isinstance(item, dict):
                            token = str(item.get("currency") or item.get("base") or item.get("symbol") or "").upper()
                        else:
                            token = str(item).upper()
                        if token:
                            out.append(token)
                    return sorted(set(out))
            except Exception:
                continue
        return []

    def fetch_candles(self, pair: str, interval: str = "1h", limit: int = 180) -> pd.DataFrame:
        payload = self.get(
            "/spot/candlesticks",
            params={"currency_pair": pair, "interval": interval, "limit": int(limit)},
            bucket="candle",
        )
        return parse_gate_candles(payload)

    def fetch_order_book(self, pair: str, limit: int = 50) -> Dict[str, Any]:
        payload = self.get(
            "/spot/order_book",
            params={"currency_pair": pair, "interval": "0", "limit": int(limit)},
            bucket="book",
        )
        return payload if isinstance(payload, dict) else {}


class BinanceTRPublicClient:
    """API-key gerektirmeyen Binance TR public REST client.

    Binance TR sembol listesini www.binance.tr üzerinden, piyasa mum/orderbook
    verisini ise resmi dokümanda belirtilen api.binance.me uçlarından çeker.
    Çıktıları Gate benzeri alan adlarına dönüştürür; böylece mevcut v6.4
    analiz motoru değişmeden çalışır.
    """

    exchange_id = "binance_tr"

    def __init__(
        self,
        site_base: str = BINANCE_TR_SITE_BASE,
        data_bases: Optional[Sequence[str]] = None,
        timeout: int = 15,
        budget: Optional[GateApiBudget] = None,
    ):
        self.site_base = str(site_base or BINANCE_TR_SITE_BASE).rstrip("/")
        self.data_bases = [str(x).rstrip("/") for x in (data_bases or BINANCE_TR_DATA_BASES) if str(x or "").strip()]
        self.cloud_base = BINANCE_TR_CLOUD_BASE.rstrip("/")
        self.timeout = int(timeout)
        self.budget = budget or GateApiBudget(market_rps=4.0, candle_rps=4.0, book_rps=2.0)
        self.session = requests.Session()
        self.session.trust_env = True
        retry = Retry(
            total=1,
            connect=1,
            read=1,
            status=1,
            status_forcelist=(418, 429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
            backoff_factor=0.35,
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self.session.headers.update({**HEADERS, "User-Agent": "astrogate-binance-tr-public-scan/1.0"})
        self.active_base = self.data_bases[0] if self.data_bases else self.site_base
        self.active_site_base = self.site_base
        self._symbols_cache: Optional[List[Dict[str, Any]]] = None
        self._pair_meta: Dict[str, Dict[str, Any]] = {}
        self._compact_pair_map: Dict[str, str] = {}
        self._pair_type: Dict[str, int] = {}

    def _request(self, bases: Sequence[str], path: str, params: Optional[Dict[str, Any]] = None, bucket: str = "market", set_active: str = "data") -> Any:
        last_error = ""
        for base in bases:
            base = str(base or "").rstrip("/")
            if not base:
                continue
            try:
                self.budget.acquire(bucket)
                r = self.session.get(base + path, params=params or {}, timeout=self.timeout)
                if r.status_code in (418, 429):
                    retry_after = safe_float(r.headers.get("Retry-After"), 0.8)
                    time.sleep(clamp(retry_after, 0.8, 5.0))
                    r = self.session.get(base + path, params=params or {}, timeout=self.timeout)
                if 200 <= r.status_code < 300:
                    payload = r.json()
                    if isinstance(payload, dict) and "code" in payload and safe_int(payload.get("code"), 0) != 0:
                        last_error = f"{base}{path}: code={payload.get('code')} msg={payload.get('msg')}"
                        continue
                    if set_active == "site":
                        self.active_site_base = base
                    else:
                        self.active_base = base
                    return payload
                last_error = f"{base}{path}: HTTP {r.status_code} {r.text[:120]}"
            except Exception as exc:
                last_error = f"{base}{path}: {exc}"
        raise RuntimeError(f"Binance TR public endpoint erişilemedi: {last_error}")

    def get_site(self, path: str, params: Optional[Dict[str, Any]] = None, bucket: str = "market") -> Any:
        return self._request([self.site_base], path, params=params, bucket=bucket, set_active="site")

    def get_data(self, path: str, params: Optional[Dict[str, Any]] = None, bucket: str = "market", bases: Optional[Sequence[str]] = None) -> Any:
        return self._request(bases or self.data_bases, path, params=params, bucket=bucket, set_active="data")

    def _register_symbol_meta(self, items: Sequence[Dict[str, Any]]) -> None:
        self._pair_meta = {}
        self._compact_pair_map = {}
        self._pair_type = {}
        for item in items or []:
            base = str(item.get("baseAsset") or item.get("base") or "").upper()
            quote = str(item.get("quoteAsset") or item.get("quote") or "").upper()
            raw_pair = str(item.get("symbol") or item.get("id") or item.get("currency_pair") or "").upper().replace("-", "_").replace("/", "_")
            pair = raw_pair if "_" in raw_pair else (f"{base}_{quote}" if base and quote else normalize_pair_symbol(raw_pair, exchange="binance_tr"))
            if not pair or "_" not in pair:
                continue
            symbol_type = safe_int(item.get("symbol_type") if item.get("symbol_type") is not None else item.get("type"), 1)
            annotated = dict(item)
            annotated["exchange"] = "binance_tr"
            annotated["currency_pair"] = pair
            annotated["id"] = pair
            annotated["base"] = base or pair.split("_")[0]
            annotated["quote"] = quote or pair.rsplit("_", 1)[-1]
            annotated["symbol_type"] = symbol_type
            annotated.setdefault("trade_url", default_trade_url(pair, "binance_tr"))
            self._pair_meta[pair] = annotated
            self._compact_pair_map[pair_to_compact_symbol(pair)] = pair
            self._pair_type[pair] = symbol_type

    def fetch_currency_pairs(self) -> List[Dict[str, Any]]:
        if self._symbols_cache is not None:
            return copy.deepcopy(self._symbols_cache)
        out: List[Dict[str, Any]] = []
        try:
            payload = self.get_site("/open/v1/common/symbols", bucket="market")
            data = unwrap_exchange_data(payload)
            items = data.get("list") if isinstance(data, dict) else data
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        out.append(dict(item))
        except Exception as exc:
            self.last_symbol_error = str(exc)[:500]
            out = []
        if not out:
            out = make_binance_tr_fallback_symbols(("TRY", "USDT"))
            self.last_symbol_fallback = True
        else:
            self.last_symbol_fallback = False
        self._register_symbol_meta(out)
        self._symbols_cache = copy.deepcopy(out)
        return out

    def fetch_lowcap_tokens(self) -> List[str]:
        return []

    def _pair_from_compact(self, compact: str) -> str:
        compact = pair_to_compact_symbol(compact)
        if not self._compact_pair_map:
            try:
                self.fetch_currency_pairs()
            except Exception:
                pass
        if compact in self._compact_pair_map:
            return self._compact_pair_map[compact]
        return normalize_pair_symbol(compact, default_quote="TRY", exchange="binance_tr")

    def _symbol_for_api(self, pair: str) -> str:
        return pair_to_compact_symbol(pair)

    def _symbol_type_for_pair(self, pair: str) -> int:
        pair = normalize_pair_symbol(pair, default_quote="TRY", exchange="binance_tr")
        if not self._pair_meta:
            try:
                self.fetch_currency_pairs()
            except Exception:
                pass
        return safe_int(self._pair_type.get(pair), 1)

    def _symbols_for_api(self, pair: str) -> List[str]:
        pair = normalize_pair_symbol(pair, default_quote="TRY", exchange="binance_tr")
        compact = pair_to_compact_symbol(pair)
        # Docs say MAIN/type-1 market-data symbols remove the underscore, while
        # some clients/examples still use BTC_TRY. Try both forms so a harmless
        # endpoint shape difference never kills the whole scan.
        preferred = [pair, compact] if self._symbol_type_for_pair(pair) == 3 else [compact, pair]
        out: List[str] = []
        for item in preferred:
            if item and item not in out:
                out.append(item)
        return out

    def _market_data_bases_for_pair(self, pair: str) -> List[str]:
        if not self._pair_meta:
            try:
                self.fetch_currency_pairs()
            except Exception:
                pass
        if safe_int(self._pair_type.get(normalize_pair_symbol(pair, exchange="binance_tr")), 1) == 3:
            return [self.cloud_base]
        return self.data_bases

    def _transform_24h_ticker(self, item: Dict[str, Any]) -> Dict[str, Any]:
        compact = str(item.get("symbol") or item.get("s") or "").upper()
        pair = self._pair_from_compact(compact)
        if not pair:
            return {}
        last = safe_float(item.get("lastPrice") or item.get("c") or item.get("last"), 0.0)
        high = safe_float(item.get("highPrice") or item.get("h") or item.get("high"), last)
        low = safe_float(item.get("lowPrice") or item.get("l") or item.get("low"), last)
        quote_volume = safe_float(item.get("quoteVolume") or item.get("q") or item.get("quote_volume"), 0.0)
        change_pct = safe_float(item.get("priceChangePercent") or item.get("P") or item.get("change_percentage"), 0.0)
        return {
            "exchange": "binance_tr",
            "currency_pair": pair,
            "symbol": compact,
            "last": last,
            "quote_volume": quote_volume,
            "change_percentage": change_pct,
            "high_24h": high,
            "low_24h": low,
            "highest_bid": safe_float(item.get("bidPrice") or item.get("b"), 0.0),
            "lowest_ask": safe_float(item.get("askPrice") or item.get("a"), 0.0),
            "trade_url": default_trade_url(pair, "binance_tr"),
        }

    def _market_data_probe_ok(self, quote_assets: Optional[Sequence[str]] = None) -> bool:
        cached = getattr(self, "_market_data_probe_cache", None)
        if cached is not None:
            return bool(cached)
        quotes = normalize_quote_assets(quote_assets, "binance_tr")
        probes: List[str] = []
        for quote in quotes or ("TRY", "USDT"):
            quote = str(quote).upper()
            for base in ("BTC", "ETH", "BNB", "SOL"):
                if base != quote:
                    probes.append(f"{base}_{quote}")
                    break
        if not probes:
            probes = ["BTC_TRY"]
        last_error = ""
        timeout = max(2, min(int(self.timeout), 5))
        # Do a tiny single-candle probe. If the Colab runtime cannot reach
        # Binance TR market-data hosts at all, this prevents dozens of slow
        # fallback requests and lets the API return a clean diagnostic payload.
        for pair in probes[:2]:
            for symbol in [pair_to_compact_symbol(pair), pair]:
                for base in (self.data_bases[:1] or [BINANCE_TR_DATA_BASES[0]]):
                    try:
                        self.budget.acquire("market")
                        r = self.session.get(str(base).rstrip("/") + "/api/v1/klines", params={"symbol": symbol, "interval": "1h", "limit": 2}, timeout=timeout)
                        if 200 <= r.status_code < 300:
                            payload = r.json()
                            data = unwrap_exchange_data(payload)
                            if isinstance(data, list) and data:
                                self._market_data_probe_cache = True
                                return True
                        last_error = f"HTTP {r.status_code}"
                    except Exception as exc:
                        last_error = str(exc)
                        continue
        self._market_data_probe_cache = False
        self.last_market_data_error = last_error[:500]
        return False

    def _fetch_ticker_24hr_bulk(self) -> List[Dict[str, Any]]:
        for path in ("/api/v3/ticker/24hr", "/api/v1/ticker/24hr"):
            try:
                payload = self.get_data(path, bucket="market")
                data = unwrap_exchange_data(payload)
                if isinstance(data, list):
                    rows = [self._transform_24h_ticker(x) for x in data if isinstance(x, dict)]
                    rows = [x for x in rows if x.get("currency_pair") and safe_float(x.get("last"), 0.0) > 0]
                    if rows:
                        return rows
            except Exception:
                continue
        return []

    def fetch_tickers(
        self,
        quote_assets: Optional[Sequence[str]] = None,
        max_symbols: int = 240,
        workers: int = 6,
    ) -> List[Dict[str, Any]]:
        quote_set = set(normalize_quote_assets(quote_assets, "binance_tr"))
        symbols = self.fetch_currency_pairs()
        if getattr(self, "last_symbol_fallback", False) and not self._market_data_probe_ok(tuple(quote_set)):
            return []
        bulk = self._fetch_ticker_24hr_bulk()
        if bulk:
            return [x for x in bulk if str(x.get("currency_pair") or "").rsplit("_", 1)[-1] in quote_set]
        # Fallback: derive last price, 24h volume and change from public 1h klines.
        self._register_symbol_meta(symbols)
        eligible = []
        for pair, meta in self._pair_meta.items():
            quote = str(meta.get("quote") or pair.rsplit("_", 1)[-1]).upper()
            base = str(meta.get("base") or pair.split("_")[0]).upper()
            if quote not in quote_set or base in STABLE_BASES or LEVERAGED_PAIR_RE.search(base):
                continue
            if safe_int(meta.get("spotTradingEnable"), 1) == 0:
                continue
            eligible.append(pair)
        probe_cap = max(1, int(max_symbols))
        if getattr(self, "last_symbol_fallback", False):
            probe_cap = min(probe_cap, 90)
        eligible = eligible[:probe_cap]

        def from_klines(pair: str) -> Dict[str, Any]:
            try:
                df = self.fetch_candles(pair, interval="1h", limit=26)
                if df.empty or len(df) < 2:
                    return {}
                tail = df.tail(24)
                last = safe_float(tail["close"].iloc[-1], 0.0)
                first = safe_float(tail["open"].iloc[0], last)
                quote_volume = float(pd.to_numeric(tail.get("quote_volume"), errors="coerce").fillna(0.0).sum())
                return {
                    "exchange": "binance_tr",
                    "currency_pair": pair,
                    "symbol": self._symbol_for_api(pair),
                    "last": last,
                    "quote_volume": quote_volume,
                    "change_percentage": (last / max(first, 1e-12) - 1.0) * 100.0 if first > 0 else 0.0,
                    "high_24h": safe_float(pd.to_numeric(tail["high"], errors="coerce").max(), last),
                    "low_24h": safe_float(pd.to_numeric(tail["low"], errors="coerce").min(), last),
                    "highest_bid": 0.0,
                    "lowest_ask": 0.0,
                    "trade_url": default_trade_url(pair, "binance_tr"),
                }
            except Exception:
                return {}

        rows: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futures = {ex.submit(from_klines, pair): pair for pair in eligible}
            for fut in as_completed(futures):
                row = fut.result()
                if row:
                    rows.append(row)
        return rows

    def fetch_ticker_for_pair(self, pair: str) -> Dict[str, Any]:
        pair = normalize_pair_symbol(pair, default_quote="TRY", exchange="binance_tr")
        compact = self._symbol_for_api(pair)
        for path in ("/api/v3/ticker/24hr", "/api/v1/ticker/24hr"):
            for symbol in self._symbols_for_api(pair):
                try:
                    payload = self.get_data(path, params={"symbol": symbol}, bucket="market")
                    data = unwrap_exchange_data(payload)
                    if isinstance(data, dict):
                        row = self._transform_24h_ticker(data)
                        if row:
                            return row
                except Exception:
                    continue
        df = self.fetch_candles(pair, interval="1h", limit=26)
        if df.empty:
            return {"exchange": "binance_tr", "currency_pair": pair, "last": 0.0, "quote_volume": 0.0, "trade_url": default_trade_url(pair, "binance_tr")}
        tail = df.tail(24)
        last = safe_float(tail["close"].iloc[-1], 0.0)
        first = safe_float(tail["open"].iloc[0], last)
        return {
            "exchange": "binance_tr",
            "currency_pair": pair,
            "symbol": compact,
            "last": last,
            "quote_volume": float(pd.to_numeric(tail.get("quote_volume"), errors="coerce").fillna(0.0).sum()),
            "change_percentage": (last / max(first, 1e-12) - 1.0) * 100.0 if first > 0 else 0.0,
            "high_24h": safe_float(pd.to_numeric(tail["high"], errors="coerce").max(), last),
            "low_24h": safe_float(pd.to_numeric(tail["low"], errors="coerce").min(), last),
            "highest_bid": 0.0,
            "lowest_ask": 0.0,
            "trade_url": default_trade_url(pair, "binance_tr"),
        }

    def fetch_symbol_meta(self, pair: str) -> Dict[str, Any]:
        pair = normalize_pair_symbol(pair, default_quote="TRY", exchange="binance_tr")
        if not self._pair_meta:
            self.fetch_currency_pairs()
        return dict(self._pair_meta.get(pair, {"exchange": "binance_tr", "currency_pair": pair, "trade_url": default_trade_url(pair, "binance_tr")}))

    def fetch_candles(self, pair: str, interval: str = "1h", limit: int = 180) -> pd.DataFrame:
        pair = normalize_pair_symbol(pair, default_quote="TRY", exchange="binance_tr")
        last_error = ""
        paths = ("/api/v1/klines", "/api/v3/klines")
        for symbol in self._symbols_for_api(pair):
            params = {"symbol": symbol, "interval": interval, "limit": int(limit)}
            for path in paths:
                try:
                    payload = self.get_data(path, params=params, bucket="candle", bases=self._market_data_bases_for_pair(pair))
                    data = unwrap_exchange_data(payload)
                    df = parse_binance_tr_candles(data)
                    if not df.empty:
                        return df
                    last_error = f"{pair} {interval}: boş kline yanıtı"
                except Exception as exc:
                    last_error = str(exc)
                    continue
        raise RuntimeError(last_error or f"Binance TR klines alınamadı: {pair}")

    def fetch_order_book(self, pair: str, limit: int = 50) -> Dict[str, Any]:
        pair = normalize_pair_symbol(pair, default_quote="TRY", exchange="binance_tr")
        last_error = ""
        paths = ("/api/v1/depth", "/api/v3/depth") if self._symbol_type_for_pair(pair) == 3 else ("/api/v3/depth", "/api/v1/depth")
        for symbol in self._symbols_for_api(pair):
            params = {"symbol": symbol, "limit": int(limit)}
            for path in paths:
                try:
                    payload = self.get_data(path, params=params, bucket="book", bases=self._market_data_bases_for_pair(pair))
                    data = unwrap_exchange_data(payload)
                    if isinstance(data, dict):
                        return data
                except Exception as exc:
                    last_error = str(exc)
                    continue
        raise RuntimeError(last_error or f"Binance TR order book alınamadı: {pair}")


def make_public_client(exchange: Any = "gateio", timeout: int = 15) -> Any:
    exchange_id = normalize_direct_exchange(exchange)
    if exchange_id == "binance_tr":
        return BinanceTRPublicClient(timeout=timeout)
    return GatePublicClient(timeout=timeout)


def normalize_pair_meta(items: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for item in items or []:
        raw_pair = str(item.get("id") or item.get("currency_pair") or item.get("symbol") or "").upper().strip().replace("-", "_").replace("/", "_")
        base = str(item.get("base") or item.get("baseAsset") or "").upper().strip()
        quote = str(item.get("quote") or item.get("quoteAsset") or "").upper().strip()
        pair = raw_pair
        if pair and "_" not in pair and base and quote:
            pair = f"{base}_{quote}"
        if not pair and base and quote:
            pair = f"{base}_{quote}"
        if not pair:
            continue
        if "_" in pair and (not base or not quote):
            base, quote = pair.rsplit("_", 1)
        spot_enabled = item.get("spotTradingEnable")
        if spot_enabled is None:
            spot_enabled = item.get("spot_trading_enable")
        if spot_enabled is None:
            trade_status = str(item.get("trade_status") or "tradable").lower()
        else:
            trade_status = "tradable" if bool(safe_int(spot_enabled, 0)) else "disabled"
        exchange = normalize_direct_exchange(item.get("exchange") or ("binance_tr" if ("baseAsset" in item or "spotTradingEnable" in item) else "gateio"))
        item_type = item.get("type", "normal")
        symbol_type = safe_int(item.get("symbol_type") if item.get("symbol_type") is not None else (item_type if str(item_type).isdigit() else 1), 1)
        out[pair] = {
            "exchange": exchange,
            "base": base,
            "quote": quote,
            "base_name": str(item.get("base_name") or item.get("baseAssetName") or base or ""),
            "trade_status": trade_status,
            "type": str(item_type if item_type is not None else "normal").lower(),
            "symbol_type": symbol_type,
            "st_tag": safe_int(item.get("st_tag"), 0),
            "delisting_time": safe_int(item.get("delisting_time"), 0),
            "trade_url": str(item.get("trade_url") or default_trade_url(pair, exchange)),
            "min_quote_amount": safe_float(item.get("min_quote_amount") or item.get("minNotional"), 0.0),
            "min_base_amount": safe_float(item.get("min_base_amount") or item.get("minQty"), 0.0),
        }
    return out

def parse_gate_candles(payload: Any) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if not isinstance(payload, list):
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "base_volume", "quote_volume"])
    for item in payload:
        try:
            if isinstance(item, dict):
                ts = item.get("t") or item.get("timestamp") or item.get("time")
                close = item.get("c") or item.get("close")
                high = item.get("h") or item.get("high")
                low = item.get("l") or item.get("low")
                open_ = item.get("o") or item.get("open")
                base_vol = item.get("v") or item.get("volume") or item.get("base_volume")
                quote_vol = item.get("sum") or item.get("quote_volume") or item.get("amount")
            else:
                # Gate spot candles commonly use [timestamp, quote_volume, close, high, low, open, base_amount].
                vals = list(item)
                ts = vals[0] if len(vals) > 0 else None
                quote_vol = vals[1] if len(vals) > 1 else 0
                close = vals[2] if len(vals) > 2 else None
                high = vals[3] if len(vals) > 3 else None
                low = vals[4] if len(vals) > 4 else None
                open_ = vals[5] if len(vals) > 5 else None
                base_vol = vals[6] if len(vals) > 6 else 0
            rows.append({
                "timestamp": safe_int(ts, 0),
                "open": safe_float(open_),
                "high": safe_float(high),
                "low": safe_float(low),
                "close": safe_float(close),
                "base_volume": safe_float(base_vol),
                "quote_volume": safe_float(quote_vol),
            })
        except Exception:
            continue
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "base_volume", "quote_volume"])
    df = df.dropna().replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["close"] > 0]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


def parse_binance_tr_candles(payload: Any) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    data = unwrap_exchange_data(payload)
    if isinstance(data, dict) and "list" in data:
        data = data.get("list")
    if not isinstance(data, list):
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "base_volume", "quote_volume"])
    for item in data:
        try:
            if isinstance(item, dict):
                ts = item.get("t") or item.get("openTime") or item.get("open_time") or item.get("time")
                open_ = item.get("o") or item.get("open")
                high = item.get("h") or item.get("high")
                low = item.get("l") or item.get("low")
                close = item.get("c") or item.get("close")
                base_vol = item.get("v") or item.get("volume") or item.get("baseVolume") or item.get("base_volume")
                quote_vol = item.get("q") or item.get("quoteVolume") or item.get("quote_volume")
            else:
                vals = list(item)
                # Binance-style klines: [open_time, open, high, low, close, volume, close_time, quote_volume, ...]
                ts = vals[0] if len(vals) > 0 else None
                open_ = vals[1] if len(vals) > 1 else None
                high = vals[2] if len(vals) > 2 else None
                low = vals[3] if len(vals) > 3 else None
                close = vals[4] if len(vals) > 4 else None
                base_vol = vals[5] if len(vals) > 5 else 0
                quote_vol = vals[7] if len(vals) > 7 else 0
            rows.append({
                "timestamp": safe_int(ts, 0),
                "open": safe_float(open_),
                "high": safe_float(high),
                "low": safe_float(low),
                "close": safe_float(close),
                "base_volume": safe_float(base_vol),
                "quote_volume": safe_float(quote_vol),
            })
        except Exception:
            continue
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "base_volume", "quote_volume"])
    df = df.dropna().replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["close"] > 0]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


def build_universe(
    tickers: Sequence[Dict[str, Any]],
    meta: Optional[Dict[str, Dict[str, Any]]] = None,
    lowcap_tokens: Optional[Sequence[str]] = None,
    min_quote_volume: float = 150_000.0,
    limit: int = 120,
    quote_assets: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    meta = meta or {}
    quote_whitelist = {str(x).upper() for x in (quote_assets or ("USDT",)) if str(x or "").strip()}
    lowcap = {str(x).upper() for x in (lowcap_tokens or [])}
    rows: List[Dict[str, Any]] = []
    for t in tickers or []:
        pair = str(t.get("currency_pair") or t.get("symbol") or "").upper().strip().replace("-", "_").replace("/", "_")
        if "_" not in pair:
            base_hint = str(t.get("base") or t.get("baseAsset") or "").upper()
            quote_hint = str(t.get("quote") or t.get("quoteAsset") or "").upper()
            if base_hint and quote_hint:
                pair = f"{base_hint}_{quote_hint}"
            else:
                # Use the known metadata map when a Binance-style compact symbol arrives.
                compact = pair_to_compact_symbol(pair)
                found = next((p for p in meta if pair_to_compact_symbol(p) == compact), "")
                pair = found or normalize_pair_symbol(pair, default_quote=next(iter(quote_whitelist or {"USDT"})), exchange=t.get("exchange") or "gateio")
        if "_" not in pair:
            continue
        base, quote = pair.rsplit("_", 1)
        if quote_whitelist and quote not in quote_whitelist:
            continue
        m = meta.get(pair, {})
        exchange = normalize_direct_exchange(t.get("exchange") or m.get("exchange") or "gateio")
        if base in STABLE_BASES:
            continue
        if LEVERAGED_PAIR_RE.search(base):
            continue
        if str(m.get("type") or "normal").lower() not in {"", "normal", "1", "2", "3", "main", "next"}:
            if any(x in str(m.get("type") or "").lower() for x in ("lever", "etf", "bull", "bear")):
                continue
        if str(m.get("trade_status") or "tradable").lower() not in {"tradable", "trading", "enabled"}:
            continue
        if safe_int(m.get("st_tag"), 0) == 1 or safe_int(m.get("delisting_time"), 0) > 0:
            continue
        quote_vol = safe_float(t.get("quote_volume") or t.get("quoteVolume") or t.get("quote_volume_24h"), 0.0)
        if quote_vol < min_quote_volume:
            continue
        last = safe_float(t.get("last") or t.get("lastPrice") or t.get("close"), 0.0)
        if last <= 0:
            continue
        chg = safe_float(t.get("change_percentage") or t.get("priceChangePercent") or t.get("change_pct_24h"), 0.0)
        high24 = safe_float(t.get("high_24h") or t.get("highPrice"), last)
        low24 = safe_float(t.get("low_24h") or t.get("lowPrice"), last)
        spread_proxy = 0.0
        highest_bid = safe_float(t.get("highest_bid") or t.get("bidPrice"), 0.0)
        lowest_ask = safe_float(t.get("lowest_ask") or t.get("askPrice"), 0.0)
        if highest_bid > 0 and lowest_ask > 0:
            spread_proxy = (lowest_ask - highest_bid) / ((lowest_ask + highest_bid) / 2.0) * 10_000.0
        rows.append({
            "exchange": exchange,
            "pair": pair,
            "quote_asset": quote,
            "base": base,
            "base_name": m.get("base_name") or base,
            "last_price": last,
            "quote_volume_24h": quote_vol,
            "change_pct_24h": chg,
            "high_24h": high24,
            "low_24h": low24,
            "spread_proxy_bps": round(max(0.0, spread_proxy), 3),
            "lowcap_flag": base in lowcap,
            "trade_url": t.get("trade_url") or m.get("trade_url") or default_trade_url(pair, exchange),
        })
    rows.sort(key=lambda r: (-safe_float(r["quote_volume_24h"]), -abs(safe_float(r["change_pct_24h"]))))
    return rows[:max(1, int(limit))]

def data_quality_report(df: pd.DataFrame, min_rows: int = 80) -> Dict[str, Any]:
    flags = []
    flags.append(_quality_flag("candle_count", len(df) >= min_rows, f"{len(df)} mum"))
    if len(df) >= 3:
        ts = pd.to_numeric(df.get("timestamp"), errors="coerce").dropna()
        gaps_ok = True
        if len(ts) > 4:
            diffs = ts.diff().dropna()
            med = float(diffs.median()) if len(diffs) else 0
            if med > 0:
                gaps_ok = float((diffs > med * 2.5).mean()) < 0.08
        flags.append(_quality_flag("timestamp_gaps", gaps_ok, "zaman boşlukları kontrol edildi"))
    else:
        flags.append(_quality_flag("timestamp_gaps", False, "yetersiz veri"))
    prices_ok = bool((pd.to_numeric(df.get("close", pd.Series(dtype=float)), errors="coerce") > 0).all()) if len(df) else False
    flags.append(_quality_flag("positive_prices", prices_ok, "fiyatlar pozitif" if prices_ok else "geçersiz fiyat"))
    outlier_ok = True
    if len(df) >= 30:
        ret = pd.to_numeric(df["close"], errors="coerce").pct_change().abs().dropna()
        outlier_ok = bool((ret.tail(80) < 0.45).all())
    flags.append(_quality_flag("outlier_guard", outlier_ok, "anormal mum kontrolü"))
    ok_count = sum(1 for f in flags if f["ok"])
    return {"score": round(100.0 * ok_count / max(1, len(flags)), 2), "flags": flags, "ok": ok_count == len(flags)}



WYCKOFF_STRATEGY_KEYS = {
    "accumulation_spring",
    "wyckoff_reaccumulation",
    "wyckoff_distribution",
    "wyckoff_accumulation",
}
WYCKOFF_NUMERIC_KEYS = [
    "spring_strength", "selling_climax_score", "sos_strength", "volume_dry_up", "higher_low_formation",
    "range_width_score", "reacc_strength", "spring_confirmation", "utad_strength", "feeble_rally_score",
    "negative_divergence", "volume_profile_poc_distance", "volume_profile_poc_distance_pct",
    "order_block_resistance", "sow_strength", "accumulation_spring_score", "wyckoff_accumulation_score",
    "wyckoff_distribution_score", "wyckoff_phase_score", "wyckoff_strength_score", "wyckoff_range_high",
    "wyckoff_range_low", "wyckoff_range_mid", "wyckoff_range_width_pct", "wyckoff_spring_low",
    "wyckoff_utad_high", "wyckoff_major_support", "wyckoff_fib_1618_long", "wyckoff_fib_1618_short",
]


def default_wyckoff_features() -> Dict[str, Any]:
    return {
        "current_wyckoff_phase": "Phase Unknown / Veri bekleniyor",
        "spring_strength": 0.0,
        "selling_climax_score": 0.0,
        "sos_strength": 0.0,
        "volume_dry_up": 0.0,
        "higher_low_formation": 0.0,
        "range_width_score": 0.0,
        "reacc_strength": 0.0,
        "spring_confirmation": 0.0,
        "utad_strength": 0.0,
        "feeble_rally_score": 0.0,
        "negative_divergence": 0.0,
        "volume_profile_poc_distance": 0.0,
        "volume_profile_poc_distance_pct": 0.0,
        "order_block_resistance": 0.0,
        "sow_strength": 0.0,
        "accumulation_spring_score": 0.0,
        "wyckoff_accumulation_score": 0.0,
        "wyckoff_distribution_score": 0.0,
        "wyckoff_phase_score": 0.0,
        "wyckoff_strength_score": 0.0,
        "wyckoff_range_high": 0.0,
        "wyckoff_range_low": 0.0,
        "wyckoff_range_mid": 0.0,
        "wyckoff_range_width_pct": 0.0,
        "wyckoff_spring_low": 0.0,
        "wyckoff_utad_high": 0.0,
        "wyckoff_major_support": 0.0,
        "wyckoff_fib_1618_long": 0.0,
        "wyckoff_fib_1618_short": 0.0,
        "spring_detected": False,
        "sos_detected": False,
        "utad_detected": False,
        "sow_detected": False,
        "wyckoff_events": [],
    }


def compute_wyckoff_features(df: pd.DataFrame) -> Dict[str, Any]:
    """Approximate Wyckoff phase/event detection from OHLCV.

    The model is deliberately deterministic and explainable: it looks for a
    trading range, volume signatures, false breaks (Spring/UTAD), SOS/SOW and
    higher-low/LPS behavior. It does not claim certainty; outputs are strength
    scores used by the playbook engine and dashboard.
    """
    out = default_wyckoff_features()
    if len(df) < 45:
        return out
    close = pd.to_numeric(df["close"], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    high = pd.to_numeric(df["high"], errors="coerce").astype(float).reindex(close.index).ffill().bfill()
    low = pd.to_numeric(df["low"], errors="coerce").astype(float).reindex(close.index).ffill().bfill()
    open_ = pd.to_numeric(df.get("open", close), errors="coerce").astype(float).reindex(close.index).ffill().bfill()
    vol_src = df.get("quote_volume", df.get("base_volume", pd.Series([0.0] * len(df))))
    volume = pd.to_numeric(vol_src, errors="coerce").astype(float).reindex(close.index).fillna(0.0)
    if len(close) < 45:
        return out
    last = safe_float(close.iloc[-1])
    if last <= 0:
        return out
    lookback = int(min(len(close), 120))
    core = slice(max(0, len(close) - lookback), max(1, len(close) - 1))
    range_high = safe_float(high.iloc[core].max(), safe_float(high.tail(lookback).max(), last))
    range_low = safe_float(low.iloc[core].min(), safe_float(low.tail(lookback).min(), last))
    range_mid = (range_high + range_low) / 2.0 if range_high > 0 and range_low > 0 else last
    range_width_pct = (range_high - range_low) / max(range_mid, 1e-9) * 100.0 if range_high > range_low else 0.0
    range_width_score = clamp(100.0 - abs(range_width_pct - 11.0) * 4.2, 18.0, 100.0)
    close_pos = clamp((last - range_low) / max(range_high - range_low, 1e-9), 0.0, 1.0)
    vol_med_30 = safe_float(volume.tail(30).median(), 0.0)
    latest_vol_ratio = safe_float(volume.iloc[-1], 0.0) / max(vol_med_30, 1e-9) if vol_med_30 > 0 else 1.0
    recent_vol = safe_float(volume.tail(8).median(), 0.0)
    prior_slice = volume.iloc[max(0, len(volume) - 72): max(1, len(volume) - 12)]
    prior_vol = safe_float(prior_slice.median(), vol_med_30 if vol_med_30 > 0 else 1.0)
    volume_dry_up = clamp(42.0 + 46.0 * (1.0 - recent_vol / max(prior_vol, 1e-9)) + 9.0 * sigmoid((range_width_score - 58.0) / 10.0), 0, 100)

    prev_low_window = low.iloc[max(0, len(low) - lookback): max(1, len(low) - 8)]
    prev_high_window = high.iloc[max(0, len(high) - lookback): max(1, len(high) - 8)]
    prev_range_low = safe_float(prev_low_window.min(), range_low)
    prev_range_high = safe_float(prev_high_window.max(), range_high)
    spring_low = safe_float(low.tail(12).min(), range_low)
    utad_high = safe_float(high.tail(12).max(), range_high)
    spring_breach_pct = max(0.0, (prev_range_low - spring_low) / max(prev_range_low, 1e-9) * 100.0)
    spring_recovery_pct = max(0.0, (last / max(spring_low, 1e-9) - 1.0) * 100.0)
    spring_closed_back = last > prev_range_low * 1.001
    spring_strength = clamp(
        14.0
        + 27.0 * sigmoid((spring_breach_pct - 0.25) / 0.30)
        + 24.0 * sigmoid((spring_recovery_pct - 1.25) / 1.10)
        + 14.0 * (1.0 if spring_closed_back else 0.0)
        + 10.0 * sigmoid((latest_vol_ratio - 1.05) / 0.55)
        + 8.0 * sigmoid((volume_dry_up - 58.0) / 12.0)
        + 3.0 * sigmoid((range_width_score - 58.0) / 10.0),
        0,
        100,
    )

    body_pct = (close / open_.replace(0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0
    candle_range_pct = ((high - low) / close.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0
    vol_roll = volume.rolling(30, min_periods=5).median().replace(0, np.nan)
    vol_surprise = (volume / vol_roll).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    lower_half = close <= (range_low + (range_high - range_low) * 0.42)
    sc_raw = safe_float((vol_surprise * candle_range_pct * (1.0 + (-body_pct).clip(lower=0) / 6.0)).where(lower_half, 0.0).tail(lookback).max(), 0.0)
    drawdown_lookback = (safe_float(high.tail(lookback).max(), last) / max(last, 1e-9) - 1.0) * 100.0
    selling_climax_score = clamp(
        22.0
        + 20.0 * sigmoid((math.log1p(sc_raw) - 1.25) / 0.45)
        + 20.0 * sigmoid((drawdown_lookback - 8.0) / 4.5)
        + 16.0 * sigmoid((range_width_pct - 5.0) / 3.5)
        + 12.0 * sigmoid((volume.tail(lookback).max() / max(vol_med_30, 1e-9) - 1.5) / 0.8),
        0,
        100,
    )

    breakout_above_range_pct = (last / max(prev_range_high, 1e-9) - 1.0) * 100.0
    slope12 = linreg_slope_pct(close, 12)
    sos_strength = clamp(
        18.0
        + 24.0 * sigmoid((close_pos - 0.72) / 0.10)
        + 22.0 * sigmoid((breakout_above_range_pct + 0.10) / 0.55)
        + 18.0 * sigmoid((latest_vol_ratio - 1.20) / 0.50)
        + 12.0 * sigmoid((slope12 - 0.65) / 1.35),
        0,
        100,
    )

    recent_swing_low = safe_float(low.tail(9).min(), spring_low)
    prior_swing_low = safe_float(low.iloc[max(0, len(low) - 28): max(1, len(low) - 9)].min(), spring_low)
    higher_low_formation = clamp(
        33.0
        + 34.0 * sigmoid(((recent_swing_low / max(prior_swing_low, 1e-9) - 1.0) * 100.0 - 0.25) / 0.65)
        + 20.0 * sigmoid((last / max(recent_swing_low, 1e-9) - 1.0) * 100.0 / 1.3)
        + 10.0 * sigmoid((close_pos - 0.45) / 0.12),
        0,
        100,
    )
    spring_confirmation = clamp(0.48 * spring_strength + 0.28 * sos_strength + 0.24 * higher_low_formation, 0, 100)

    trend_pre_window = close.iloc[max(0, len(close) - lookback): max(5, len(close) - 32)]
    trend_pre = clamp(50.0 + linreg_slope_pct(trend_pre_window, min(50, len(trend_pre_window))) * 5.0, 0, 100) if len(trend_pre_window) >= 20 else 50.0
    reacc_strength = clamp(
        0.22 * trend_pre
        + 0.20 * sos_strength
        + 0.18 * spring_confirmation
        + 0.15 * higher_low_formation
        + 0.15 * volume_dry_up
        + 0.10 * range_width_score,
        0,
        100,
    )

    utad_poke_pct = max(0.0, (utad_high / max(prev_range_high, 1e-9) - 1.0) * 100.0)
    rejection_from_utad_pct = max(0.0, (utad_high / max(last, 1e-9) - 1.0) * 100.0)
    close_back_under = last < prev_range_high * 0.997
    utad_strength = clamp(
        15.0
        + 28.0 * sigmoid((utad_poke_pct - 0.25) / 0.30)
        + 23.0 * sigmoid((rejection_from_utad_pct - 1.1) / 1.0)
        + 17.0 * sigmoid((latest_vol_ratio - 1.08) / 0.55)
        + 10.0 * (1.0 if close_back_under else 0.0)
        + 7.0 * sigmoid((close_pos - 0.55) / 0.18),
        0,
        100,
    )

    recent_ret = (last / max(safe_float(close.iloc[-10], last), 1e-9) - 1.0) * 100.0 if len(close) > 12 else 0.0
    feeble_rally_score = clamp(
        24.0
        + 27.0 * sigmoid((volume_dry_up - 58.0) / 11.0)
        + 18.0 * sigmoid((0.85 - latest_vol_ratio) / 0.35)
        + 17.0 * sigmoid((close_pos - 0.66) / 0.13)
        + 10.0 * sigmoid((2.0 - recent_ret) / 1.8),
        0,
        100,
    )

    try:
        rsi14 = rsi(close, 14)
        left_high_idx = high.iloc[max(0, len(high) - 70): max(1, len(high) - 25)].idxmax()
        right_high_idx = high.iloc[max(0, len(high) - 25):].idxmax()
        price_div = (safe_float(high.loc[right_high_idx]) / max(safe_float(high.loc[left_high_idx]), 1e-9) - 1.0) * 100.0
        rsi_div = safe_float(rsi14.loc[left_high_idx]) - safe_float(rsi14.loc[right_high_idx])
    except Exception:
        price_div, rsi_div = 0.0, 0.0
    negative_divergence = clamp(25.0 + 34.0 * sigmoid((price_div + 0.15) / 0.45) + 32.0 * sigmoid((rsi_div - 3.0) / 2.6), 0, 100)

    try:
        bins = np.linspace(range_low, range_high, 24)
        if len(bins) > 2 and range_high > range_low:
            idx = np.digitize(close.tail(lookback).values, bins) - 1
            bucket_vol = np.zeros(len(bins) - 1, dtype=float)
            vols = volume.tail(lookback).values.astype(float)
            for i, v in zip(idx, vols):
                if 0 <= i < len(bucket_vol):
                    bucket_vol[i] += max(0.0, v)
            poc_i = int(np.argmax(bucket_vol)) if len(bucket_vol) else 0
            poc_price = float((bins[poc_i] + bins[min(poc_i + 1, len(bins) - 1)]) / 2.0)
        else:
            poc_price = range_mid
    except Exception:
        poc_price = range_mid
    poc_distance_pct = (last / max(poc_price, 1e-9) - 1.0) * 100.0
    poc_distance_score = clamp(34.0 + 34.0 * sigmoid((abs(poc_distance_pct) - max(1.5, range_width_pct * 0.18)) / max(0.6, range_width_pct * 0.09)) + 12.0 * sigmoid((close_pos - 0.62) / 0.12), 0, 100)
    order_block_resistance = clamp(
        25.0
        + 30.0 * sigmoid((close_pos - 0.70) / 0.10)
        + 20.0 * sigmoid(((range_high / max(last, 1e-9) - 1.0) * 100.0 - 0.15) / 0.90)
        + 15.0 * sigmoid((negative_divergence - 55.0) / 10.0)
        + 10.0 * sigmoid((feeble_rally_score - 55.0) / 10.0),
        0,
        100,
    )
    breakdown_pct = max(0.0, (prev_range_low / max(last, 1e-9) - 1.0) * 100.0)
    sow_strength = clamp(
        18.0
        + 28.0 * sigmoid((breakdown_pct - 0.20) / 0.35)
        + 20.0 * sigmoid((0.35 - close_pos) / 0.10)
        + 18.0 * sigmoid((latest_vol_ratio - 1.15) / 0.55)
        + 12.0 * sigmoid((-recent_ret - 1.0) / 1.2),
        0,
        100,
    )

    accumulation_spring_score = clamp(
        0.24 * spring_strength
        + 0.18 * selling_climax_score
        + 0.20 * sos_strength
        + 0.14 * volume_dry_up
        + 0.14 * higher_low_formation
        + 0.10 * range_width_score,
        0,
        100,
    )
    phase_coverage = 100.0 * sum([
        selling_climax_score >= 58,
        range_width_score >= 55,
        volume_dry_up >= 52,
        spring_strength >= 55,
        sos_strength >= 55,
        higher_low_formation >= 55,
    ]) / 6.0
    wyckoff_accumulation_score = clamp(
        0.16 * selling_climax_score
        + 0.12 * range_width_score
        + 0.20 * spring_strength
        + 0.20 * sos_strength
        + 0.14 * volume_dry_up
        + 0.12 * higher_low_formation
        + 0.06 * phase_coverage,
        0,
        100,
    )
    wyckoff_distribution_score = clamp(
        0.26 * utad_strength
        + 0.16 * feeble_rally_score
        + 0.17 * negative_divergence
        + 0.12 * poc_distance_score
        + 0.15 * order_block_resistance
        + 0.14 * sow_strength,
        0,
        100,
    )
    wyckoff_strength_score = max(accumulation_spring_score, wyckoff_accumulation_score, reacc_strength, wyckoff_distribution_score)

    if wyckoff_distribution_score >= 70 and utad_strength >= sow_strength:
        phase = "Distribution Phase C - UT/UTAD"
    elif wyckoff_distribution_score >= 68 and sow_strength >= 58:
        phase = "Distribution Phase D/E - SOW/LPSY"
    elif spring_strength >= 72 and sos_strength < 63:
        phase = "Accumulation Phase C - Spring"
    elif sos_strength >= 68 and spring_strength >= 55:
        phase = "Accumulation Phase D - SOS/LPS"
    elif reacc_strength >= 68 and trend_pre >= 58:
        phase = "Reaccumulation Phase D - SOS"
    elif selling_climax_score >= 64 and range_width_score >= 55:
        phase = "Accumulation Phase A/B - SC/AR/ST"
    elif volume_dry_up >= 66 and range_width_score >= 55:
        phase = "Phase B - Cause Building / Volume Dry-up"
    else:
        phase = "Wyckoff Neutral / Watch"

    events = []
    if selling_climax_score >= 62:
        events.append("SC/AR")
    if spring_strength >= 66:
        events.append("Spring")
    if sos_strength >= 66:
        events.append("SOS/LPS")
    if utad_strength >= 66:
        events.append("UT/UTAD")
    if sow_strength >= 62:
        events.append("SOW/LPSY")
    fib_long = range_high + (range_high - range_low) * 0.618 if range_high > range_low else 0.0
    fib_short = range_low - (range_high - range_low) * 0.618 if range_high > range_low else 0.0
    out.update({
        "current_wyckoff_phase": phase,
        "spring_strength": round(spring_strength, 2),
        "selling_climax_score": round(selling_climax_score, 2),
        "sos_strength": round(sos_strength, 2),
        "volume_dry_up": round(volume_dry_up, 2),
        "higher_low_formation": round(higher_low_formation, 2),
        "range_width_score": round(range_width_score, 2),
        "reacc_strength": round(reacc_strength, 2),
        "spring_confirmation": round(spring_confirmation, 2),
        "utad_strength": round(utad_strength, 2),
        "feeble_rally_score": round(feeble_rally_score, 2),
        "negative_divergence": round(negative_divergence, 2),
        "volume_profile_poc_distance": round(poc_distance_score, 2),
        "volume_profile_poc_distance_pct": round(poc_distance_pct, 3),
        "order_block_resistance": round(order_block_resistance, 2),
        "sow_strength": round(sow_strength, 2),
        "accumulation_spring_score": round(accumulation_spring_score, 2),
        "wyckoff_accumulation_score": round(wyckoff_accumulation_score, 2),
        "wyckoff_distribution_score": round(wyckoff_distribution_score, 2),
        "wyckoff_phase_score": round(phase_coverage, 2),
        "wyckoff_strength_score": round(wyckoff_strength_score, 2),
        "wyckoff_range_high": round(range_high, 12),
        "wyckoff_range_low": round(range_low, 12),
        "wyckoff_range_mid": round(range_mid, 12),
        "wyckoff_range_width_pct": round(range_width_pct, 3),
        "wyckoff_spring_low": round(spring_low, 12),
        "wyckoff_utad_high": round(utad_high, 12),
        "wyckoff_major_support": round(prev_range_low, 12),
        "wyckoff_fib_1618_long": round(fib_long, 12),
        "wyckoff_fib_1618_short": round(max(0.0, fib_short), 12),
        "spring_detected": bool(spring_strength >= 66),
        "sos_detected": bool(sos_strength >= 66),
        "utad_detected": bool(utad_strength >= 66),
        "sow_detected": bool(sow_strength >= 62),
        "wyckoff_events": events,
    })
    return out

def compute_candle_features(df: pd.DataFrame) -> Dict[str, Any]:
    if len(df) < 35:
        out = default_wyckoff_features()
        out.update(default_advanced_quant_features())
        out.update({
            "ok": False,
            "reason": "Yetersiz mum verisi",
            "trend_quality": 0.0,
            "signal_score": 0.0,
            "breakout_score": 0.0,
            "bottom_score": 0.0,
            "hazard_score": 100.0,
            "q_prob": 50.0,
            "resilience_score": 40.0,
            "stability_score": 30.0,
            "opportunity_score": 0.0,
        })
        return out
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    high = pd.to_numeric(df["high"], errors="coerce").astype(float)
    low = pd.to_numeric(df["low"], errors="coerce").astype(float)
    quote_vol = pd.to_numeric(df.get("quote_volume", pd.Series([0] * len(df))), errors="coerce").fillna(0.0)
    ema8 = _ema(close, 8)
    ema21 = _ema(close, 21)
    ema55 = _ema(close, 55)
    rsi14 = rsi(close, 14)
    atr_series = atr_pct(df, 14)
    adx14 = adx(df, 14)
    bb_width = bollinger_width_pct(close, 20)
    slope20 = linreg_slope_pct(close, 20)
    slope50 = linreg_slope_pct(close, 50)
    ret1 = safe_float(close.pct_change(1).iloc[-1]) * 100.0
    ret4 = safe_float(close.pct_change(4).iloc[-1]) * 100.0
    ret12 = safe_float(close.pct_change(12).iloc[-1]) * 100.0
    ret24 = safe_float(close.pct_change(24).iloc[-1]) * 100.0
    vol_ratio = 1.0
    if len(quote_vol) >= 35:
        med_vol = safe_float(quote_vol.rolling(30).median().iloc[-1], 0.0)
        vol_ratio = safe_float(quote_vol.iloc[-1], 0.0) / max(med_vol, 1e-9)
    last = safe_float(close.iloc[-1])
    prev_high_20 = safe_float(high.iloc[-21:-1].max(), safe_float(high.tail(20).max()))
    prev_low_20 = safe_float(low.iloc[-21:-1].min(), safe_float(low.tail(20).min()))
    recent_high_60 = safe_float(high.tail(60).max(), last)
    recent_low_60 = safe_float(low.tail(60).min(), last)
    close_position = 0.5
    if safe_float(high.iloc[-1]) > safe_float(low.iloc[-1]):
        close_position = (last - safe_float(low.iloc[-1])) / max(1e-9, safe_float(high.iloc[-1]) - safe_float(low.iloc[-1]))
    ema_stack = float(last > safe_float(ema8.iloc[-1]) > safe_float(ema21.iloc[-1]) > safe_float(ema55.iloc[-1]))
    above_ema21 = (last - safe_float(ema21.iloc[-1])) / max(last, 1e-9) * 100.0
    atr_now = safe_float(atr_series.iloc[-1], 0.0)
    bb_now = safe_float(bb_width.iloc[-1], 0.0)
    vol_regime = 100.0 * rank_percentile(atr_series.tail(120), atr_now)
    consolidation = 100.0 * (1.0 - rank_percentile(bb_width.tail(120), bb_now))
    rsi_now = safe_float(rsi14.iloc[-1], 50.0)
    adx_now = safe_float(adx14.iloc[-1], 18.0)
    drawdown_high = (recent_high_60 / max(last, 1e-9) - 1.0) * 100.0
    dist_low = (last / max(recent_low_60, 1e-9) - 1.0) * 100.0
    breakout_distance = (last / max(prev_high_20, 1e-9) - 1.0) * 100.0
    support_gap = (last / max(prev_low_20, 1e-9) - 1.0) * 100.0

    trend_quality = clamp(
        50.0
        + 9.0 * math.tanh(slope20 / 3.5)
        + 7.0 * math.tanh(slope50 / 6.0)
        + 10.0 * ema_stack
        + 8.0 * math.tanh((rsi_now - 52.0) / 8.0)
        + 7.0 * math.tanh((adx_now - 20.0) / 10.0)
        + 5.0 * math.tanh(above_ema21 / 2.5)
        + 3.0 * math.tanh(ret12 / 4.0),
        0,
        100,
    )
    momentum_score = clamp(
        50.0
        + 12.0 * math.tanh(ret4 / 3.0)
        + 10.0 * math.tanh(ret12 / 5.0)
        + 8.0 * math.tanh((rsi_now - 50.0) / 9.0)
        + 5.0 * math.tanh((vol_ratio - 1.0) / 1.2),
        0,
        100,
    )
    breakout_score = clamp(
        42.0
        + 17.0 * sigmoid((breakout_distance + 0.3) / 0.9)
        + 11.0 * sigmoid((vol_ratio - 1.20) / 0.6)
        + 10.0 * sigmoid((close_position - 0.62) / 0.08)
        + 9.0 * sigmoid((adx_now - 20.0) / 6.0)
        + 8.0 * sigmoid((trend_quality - 55.0) / 8.0),
        0,
        100,
    )
    bottom_score = clamp(
        36.0
        + 15.0 * sigmoid((drawdown_high - 12.0) / 6.0)
        + 14.0 * sigmoid((16.0 - dist_low) / 5.0)
        + 12.0 * sigmoid((rsi_now - 39.0) / 6.0)
        + 10.0 * sigmoid((ret4 - 0.5) / 1.2)
        + 8.0 * sigmoid((support_gap - 2.0) / 3.5),
        0,
        100,
    )
    squeeze_score = clamp(
        30.0
        + 22.0 * sigmoid((consolidation - 58.0) / 8.0)
        + 12.0 * sigmoid((adx_now - 16.0) / 7.0)
        + 10.0 * sigmoid((vol_ratio - 0.65) / 0.7)
        + 8.0 * sigmoid((abs(ret12) - 1.2) / 2.4),
        0,
        100,
    )
    pump_risk = clamp(
        15.0
        + 18.0 * sigmoid((ret4 - 4.0) / 1.4)
        + 16.0 * sigmoid((ret12 - 8.0) / 2.2)
        + 14.0 * sigmoid((rsi_now - 76.0) / 4.0)
        + 14.0 * sigmoid((vol_ratio - 2.2) / 0.8)
        + 10.0 * sigmoid((vol_regime - 75.0) / 7.0)
        + 8.0 * sigmoid((above_ema21 - 4.0) / 1.8),
        0,
        100,
    )
    downtrend_risk = clamp(
        12.0
        + 20.0 * sigmoid((-slope20 - 2.0) / 2.0)
        + 18.0 * sigmoid((48.0 - rsi_now) / 7.0)
        + 12.0 * sigmoid((-ret12 - 4.0) / 2.5)
        + 9.0 * sigmoid((drawdown_high - 18.0) / 6.0),
        0,
        100,
    )
    hazard_score = clamp(0.58 * pump_risk + 0.42 * downtrend_risk, 0, 100)
    stability_score = clamp(100.0 - 0.55 * hazard_score - 0.28 * vol_regime + 0.13 * trend_quality, 0, 100)
    resilience_score = clamp(45.0 + 0.25 * trend_quality + 0.16 * stability_score - 0.16 * hazard_score + 0.06 * support_gap, 0, 100)
    q_prob = clamp(50.0 + 0.20 * (trend_quality - 50.0) + 0.18 * (momentum_score - 50.0) + 0.12 * (resilience_score - 50.0) - 0.16 * (hazard_score - 50.0), 0, 100)
    signal_score = clamp(0.28 * trend_quality + 0.22 * momentum_score + 0.17 * breakout_score + 0.13 * bottom_score + 0.10 * squeeze_score + 0.10 * resilience_score - 0.20 * max(0.0, hazard_score - 60.0), 0, 100)
    opportunity_score = clamp(0.30 * signal_score + 0.22 * trend_quality + 0.16 * breakout_score + 0.13 * bottom_score + 0.10 * q_prob + 0.09 * stability_score, 0, 100)
    wyckoff = compute_wyckoff_features(df)
    hidden = RegimeKalmanFilter().features(df)
    info = InformationTheoryFeatures.from_candles(df)
    bt = quick_expectancy_backtest(df)
    quality = data_quality_report(df)
    return {
        "ok": bool(quality.get("ok", False)),
        "last_price": round(last, 12),
        "trend_quality": round(trend_quality, 2),
        "momentum_score": round(momentum_score, 2),
        "signal_score": round(signal_score, 2),
        "breakout_score": round(breakout_score, 2),
        "bottom_score": round(bottom_score, 2),
        "squeeze_score": round(squeeze_score, 2),
        "hazard_score": round(hazard_score, 2),
        "pump_risk": round(pump_risk, 2),
        "downtrend_risk": round(downtrend_risk, 2),
        "stability_score": round(stability_score, 2),
        "resilience_score": round(resilience_score, 2),
        "q_prob": round(q_prob, 2),
        "opportunity_score": round(opportunity_score, 2),
        "atr_pct": round(atr_now, 3),
        "bb_width_pct": round(bb_now, 3),
        "volatility_regime": round(vol_regime, 2),
        "consolidation_score": round(consolidation, 2),
        "rsi": round(rsi_now, 2),
        "adx": round(adx_now, 2),
        "ret_1_pct": round(ret1, 3),
        "ret_4_pct": round(ret4, 3),
        "ret_12_pct": round(ret12, 3),
        "ret_24_pct": round(ret24, 3),
        "volume_ratio": round(vol_ratio, 3),
        **wyckoff,
        **hidden,
        **info,
        "backtest": bt,
        "data_quality": quality,
    }


def quick_expectancy_backtest(df: pd.DataFrame, horizon: int = 6, fee_bps: float = 10.0, slippage_bps: float = 20.0) -> Dict[str, Any]:
    if len(df) < 80:
        return {"trades": 0, "win_rate": 0.0, "avg_return_pct": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0, "max_adverse_pct": 0.0, "max_favorable_pct": 0.0, "note": "Yetersiz veri"}
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    high = pd.to_numeric(df["high"], errors="coerce").astype(float)
    low = pd.to_numeric(df["low"], errors="coerce").astype(float)
    ema21 = _ema(close, 21)
    rsi14 = rsi(close, 14)
    atr_series = atr_pct(df, 14)
    cost_pct = (fee_bps + slippage_bps) / 100.0
    rets: List[float] = []
    mae: List[float] = []
    mfe: List[float] = []
    for i in range(55, len(df) - horizon):
        price = safe_float(close.iloc[i])
        if price <= 0:
            continue
        trend_ok = close.iloc[i] > ema21.iloc[i] and rsi14.iloc[i] > 52
        pullback_ok = close.iloc[i] >= ema21.iloc[i] * 0.985 and rsi14.iloc[i] < 72
        vol_ok = safe_float(atr_series.iloc[i]) < 9.5
        if trend_ok and pullback_ok and vol_ok:
            exit_price = safe_float(close.iloc[i + horizon])
            ret = (exit_price / price - 1.0) * 100.0 - cost_pct
            low_path = safe_float(low.iloc[i + 1:i + horizon + 1].min(), price)
            high_path = safe_float(high.iloc[i + 1:i + horizon + 1].max(), price)
            rets.append(ret)
            mae.append((low_path / price - 1.0) * 100.0)
            mfe.append((high_path / price - 1.0) * 100.0)
    if not rets:
        return {"trades": 0, "win_rate": 0.0, "avg_return_pct": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0, "max_adverse_pct": 0.0, "max_favorable_pct": 0.0, "note": "Benzer setup yok"}
    arr = np.array(rets, dtype=float)
    wins = arr[arr > 0]
    losses = -arr[arr <= 0]
    win_rate = float((arr > 0).mean() * 100.0)
    avg_ret = float(arr.mean())
    profit_factor = float(wins.sum() / max(losses.sum(), 1e-9)) if len(losses) else float(wins.sum())
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 1.0
    expectancy_r = (win_rate / 100.0) * (avg_win / max(avg_loss, 1e-9)) - (1.0 - win_rate / 100.0)
    return {
        "trades": int(len(arr)),
        "win_rate": round(win_rate, 2),
        "avg_return_pct": round(avg_ret, 3),
        "profit_factor": round(profit_factor, 3),
        "expectancy_r": round(expectancy_r, 3),
        "max_adverse_pct": round(float(np.mean(mae)), 3) if mae else 0.0,
        "max_favorable_pct": round(float(np.mean(mfe)), 3) if mfe else 0.0,
        "note": "Fee+slippage dahil hızlı walk-forward benzeri simülasyon",
    }


def parse_orderbook_metrics(book: Dict[str, Any], last_price: float, quote_size_usdt: float = 100.0) -> Dict[str, Any]:
    bids_raw = book.get("bids") or []
    asks_raw = book.get("asks") or []
    def parse_side(side: Sequence[Any]) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        for item in side or []:
            try:
                if isinstance(item, dict):
                    price = safe_float(item.get("p") or item.get("price"))
                    amount = safe_float(item.get("s") or item.get("amount") or item.get("size"))
                else:
                    vals = list(item)
                    price = safe_float(vals[0]) if len(vals) > 0 else 0.0
                    amount = safe_float(vals[1]) if len(vals) > 1 else 0.0
                if price > 0 and amount > 0:
                    out.append((price, amount))
            except Exception:
                continue
        return out
    bids = sorted(parse_side(bids_raw), key=lambda x: -x[0])
    asks = sorted(parse_side(asks_raw), key=lambda x: x[0])
    if last_price <= 0:
        if bids and asks:
            last_price = (bids[0][0] + asks[0][0]) / 2.0
        else:
            last_price = 0.0
    best_bid = bids[0][0] if bids else 0.0
    best_ask = asks[0][0] if asks else 0.0
    mid = (best_bid + best_ask) / 2.0 if best_bid and best_ask else last_price
    spread_bps = (best_ask - best_bid) / max(mid, 1e-9) * 10000.0 if best_bid and best_ask else 9999.0
    def depth_within(side: List[Tuple[float, float]], pct: float, bid_side: bool) -> float:
        if mid <= 0:
            return 0.0
        if bid_side:
            eligible = [(p, a) for p, a in side if p >= mid * (1.0 - pct)]
        else:
            eligible = [(p, a) for p, a in side if p <= mid * (1.0 + pct)]
        return float(sum(p * a for p, a in eligible))
    bid_05 = depth_within(bids, 0.005, True)
    ask_05 = depth_within(asks, 0.005, False)
    bid_1 = depth_within(bids, 0.01, True)
    ask_1 = depth_within(asks, 0.01, False)
    bid_2 = depth_within(bids, 0.02, True)
    ask_2 = depth_within(asks, 0.02, False)
    total_1 = bid_1 + ask_1
    imbalance = (bid_1 - ask_1) / max(total_1, 1e-9)
    slippage_bps = estimate_side_slippage_bps(asks, quote_size_usdt, mid)
    liquidity_score = clamp(
        25.0
        + 24.0 * sigmoid((total_1 - 12_000.0) / 8_000.0)
        + 18.0 * sigmoid((total_2 := bid_2 + ask_2) / 25_000.0)
        + 18.0 * sigmoid((35.0 - spread_bps) / 12.0)
        + 10.0 * sigmoid((80.0 - slippage_bps) / 28.0)
        + 5.0 * sigmoid((abs(imbalance) - 0.08) / 0.15),
        0,
        100,
    )
    wall_side = "none"
    wall_ratio = 0.0
    if bid_05 + ask_05 > 0:
        wall_ratio = max(bid_05, ask_05) / max(min(bid_05, ask_05), 1.0)
        wall_side = "bid" if bid_05 > ask_05 else "ask"
    book_info = InformationTheoryFeatures.from_orderbook_levels(bids, asks, mid)
    graph_info = OrderFlowNetworkFeatures.from_orderbook_levels(bids, asks, mid)
    # Preserve candle-level information_edge/entropy names by storing raw book variants too.
    book_info = {**book_info, "book_information_edge_score": book_info.get("information_edge_score", 45.0), "book_entropy_penalty": book_info.get("entropy_penalty", 12.0)}
    return {
        "spread_bps": round(max(0.0, spread_bps), 3),
        "depth_bid_0_5pct_usdt": round(bid_05, 2),
        "depth_ask_0_5pct_usdt": round(ask_05, 2),
        "depth_bid_1pct_usdt": round(bid_1, 2),
        "depth_ask_1pct_usdt": round(ask_1, 2),
        "depth_bid_2pct_usdt": round(bid_2, 2),
        "depth_ask_2pct_usdt": round(ask_2, 2),
        "book_imbalance": round(imbalance * 100.0, 2),
        "expected_slippage_bps_100usdt": round(slippage_bps, 2),
        "liquidity_score": round(liquidity_score, 2),
        "wall_side": wall_side,
        "wall_ratio": round(wall_ratio, 2),
        "book_ok": bool(spread_bps < 80.0 and total_1 > 2500.0),
        **book_info,
        **graph_info,
    }


def estimate_side_slippage_bps(side: List[Tuple[float, float]], quote_size: float, mid: float) -> float:
    if not side or quote_size <= 0 or mid <= 0:
        return 9999.0
    remaining = quote_size
    cost = 0.0
    qty = 0.0
    for price, amount in side:
        level_quote = price * amount
        take_quote = min(remaining, level_quote)
        take_qty = take_quote / max(price, 1e-12)
        cost += take_quote
        qty += take_qty
        remaining -= take_quote
        if remaining <= 1e-9:
            break
    if remaining > 1e-9 or qty <= 0:
        return 9999.0
    avg_price = cost / qty
    return max(0.0, (avg_price / mid - 1.0) * 10000.0)


def market_regime_from_context(summary: Optional[Dict[str, Any]] = None, health: Optional[Dict[str, Any]] = None, *_unused: Any, **_unused_kw: Any) -> Dict[str, Any]:
    summary = summary or {}
    health = health or {}
    regime = summary.get("market_regime") or {}
    dashboard = summary.get("dashboard") or {}
    overview = dashboard.get("overview") or {}
    bullish_pct = safe_float(regime.get("bullish_pct"), safe_float(overview.get("bullish_pct"), 0.0))
    bearish_pct = safe_float(regime.get("bearish_pct"), safe_float(overview.get("bearish_pct"), 0.0))
    avg_opp = safe_float(overview.get("avg_opportunity"), safe_float(regime.get("avg_opportunity"), 50.0))
    avg_def = safe_float(overview.get("avg_defensive"), safe_float(regime.get("avg_defensive"), 50.0))
    avg_stability = safe_float(overview.get("avg_stability"), safe_float(regime.get("avg_stability"), 50.0))
    data_age = safe_float(health.get("data_age_sec"), 0.0)
    stale_penalty = 8.0 if data_age > 900 else 0.0
    risk_score = clamp(50.0 + 0.34 * bearish_pct + 0.26 * (avg_def - avg_opp) - 0.18 * (avg_stability - 50.0) + stale_penalty, 0, 100)
    bias_score = clamp(50.0 + 0.42 * (bullish_pct - bearish_pct) + 0.28 * (avg_opp - avg_def) + 0.10 * (avg_stability - 50.0), 0, 100)
    volatility_pressure = clamp(50.0 + 0.30 * risk_score - 0.20 * avg_stability, 0, 100)
    if risk_score >= 72:
        mode = "risk_off"
        label = "Risk-off / savunmacı"
    elif volatility_pressure >= 72:
        mode = "volatile"
        label = "Yüksek volatilite / küçük pozisyon"
    elif bias_score >= 62 and risk_score <= 62:
        mode = "risk_on"
        label = "Risk-on / trend fırsatları"
    elif bias_score <= 43:
        mode = "defensive"
        label = "Zayıf momentum / teyit bekle"
    else:
        mode = "neutral"
        label = "Nötr / seçici tarama"
    weights = strategy_weights_for_mode(mode)
    return {
        "mode": mode,
        "label": label,
        "bias_score": round(bias_score, 2),
        "risk_score": round(risk_score, 2),
        "volatility_pressure": round(volatility_pressure, 2),
        "bullish_pct": round(bullish_pct, 2),
        "bearish_pct": round(bearish_pct, 2),
        "avg_opportunity": round(avg_opp, 2),
        "avg_defensive": round(avg_def, 2),
        "avg_stability": round(avg_stability, 2),
        "weights": weights,
    }


def strategy_weights_for_mode(mode: str) -> Dict[str, float]:
    if mode == "risk_on":
        return {"trend": 0.18, "momentum": 0.17, "liquidity": 0.13, "microstructure": 0.11, "regime": 0.12, "expectancy": 0.12, "relative": 0.07, "context": 0.05, "fit": 0.05}
    if mode in {"risk_off", "defensive"}:
        return {"trend": 0.13, "momentum": 0.09, "liquidity": 0.19, "microstructure": 0.15, "regime": 0.14, "expectancy": 0.14, "relative": 0.04, "context": 0.04, "fit": 0.08}
    if mode == "volatile":
        return {"trend": 0.14, "momentum": 0.12, "liquidity": 0.18, "microstructure": 0.15, "regime": 0.11, "expectancy": 0.13, "relative": 0.05, "context": 0.04, "fit": 0.08}
    return {"trend": 0.16, "momentum": 0.13, "liquidity": 0.15, "microstructure": 0.12, "regime": 0.12, "expectancy": 0.13, "relative": 0.06, "context": 0.05, "fit": 0.08}


def profile_settings(profile: str = "balanced", min_score: Optional[float] = None, max_hazard: Optional[float] = None, min_liquidity: Optional[float] = None) -> Dict[str, Any]:
    presets = {
        "conservative": {"key": "conservative", "label": "Koruyucu", "min_score": 74.0, "max_hazard": 56.0, "min_liquidity": 52.0, "risk_per_trade_pct": 0.35, "unit_ceiling_pct": 12.0, "daily_loss_limit_pct": 1.2},
        "balanced": {"key": "balanced", "label": "Dengeli", "min_score": 67.0, "max_hazard": 68.0, "min_liquidity": 40.0, "risk_per_trade_pct": 0.55, "unit_ceiling_pct": 22.0, "daily_loss_limit_pct": 1.8},
        "aggressive": {"key": "aggressive", "label": "Agresif", "min_score": 61.0, "max_hazard": 75.0, "min_liquidity": 32.0, "risk_per_trade_pct": 0.80, "unit_ceiling_pct": 34.0, "daily_loss_limit_pct": 2.6},
    }
    key = str(profile or "balanced").lower().strip()
    out = dict(presets.get(key, presets["balanced"]))
    if min_score is not None:
        out["min_score"] = clamp(safe_float(min_score), 40, 95)
    if max_hazard is not None:
        out["max_hazard"] = clamp(safe_float(max_hazard), 20, 95)
    if min_liquidity is not None:
        out["min_liquidity"] = clamp(safe_float(min_liquidity), 0, 100)
    return out


def extract_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = list(summary.get("consensus") or summary.get("consensus_top") or [])
    out = []
    for i, row in enumerate(rows):
        r = dict(row)
        r.setdefault("rank", i + 1)
        r.setdefault("score", safe_float(r.get("research_score"), safe_float(r.get("consensus_score"), 0.0)))
        out.append(r)
    return out



def wyckoff_proxy_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Fallback Wyckoff proxy for rows coming from the original scanner summary.

    Direct Gate scans receive candle-derived Wyckoff metrics. Original scanner
    rows may not have OHLCV phase features, so this proxy translates existing
    trend/bottom/breakout/hazard/consolidation metrics into comparable scores.
    """
    trend = clamp(safe_float(row.get("trend_quality"), 50.0), 0, 100)
    momentum = clamp(safe_float(row.get("momentum_score"), safe_float(row.get("signal_score"), 50.0)), 0, 100)
    signal = clamp(safe_float(row.get("signal_score"), 50.0), 0, 100)
    breakout = clamp(safe_float(row.get("breakout_score"), 50.0), 0, 100)
    bottom = clamp(safe_float(row.get("bottom_score"), 45.0), 0, 100)
    squeeze = clamp(safe_float(row.get("squeeze_score"), safe_float(row.get("consolidation_score"), 50.0)), 0, 100)
    hazard = clamp(safe_float(row.get("hazard_score"), 50.0), 0, 100)
    stability = clamp(safe_float(row.get("stability_score"), 50.0), 0, 100)
    resilience = clamp(safe_float(row.get("resilience_score"), 50.0), 0, 100)
    vol_ratio = safe_float(row.get("volume_ratio"), 1.0)
    range_width_score = clamp(0.62 * squeeze + 0.38 * stability, 0, 100)
    volume_dry_up = clamp(44.0 + 0.38 * (range_width_score - 50.0) + 18.0 * sigmoid((0.95 - vol_ratio) / 0.35), 0, 100)
    selling_climax_score = clamp(0.52 * bottom + 0.24 * hazard + 0.16 * resilience + 0.08 * range_width_score, 0, 100)
    spring_strength = clamp(0.44 * bottom + 0.22 * resilience + 0.16 * volume_dry_up + 0.10 * momentum + 0.08 * range_width_score, 0, 100)
    sos_strength = clamp(0.42 * breakout + 0.24 * trend + 0.18 * signal + 0.16 * momentum, 0, 100)
    higher_low_formation = clamp(0.45 * resilience + 0.25 * trend + 0.18 * stability + 0.12 * momentum, 0, 100)
    spring_confirmation = clamp(0.48 * spring_strength + 0.28 * sos_strength + 0.24 * higher_low_formation, 0, 100)
    reacc_strength = clamp(0.28 * trend + 0.20 * sos_strength + 0.18 * spring_confirmation + 0.14 * volume_dry_up + 0.12 * range_width_score + 0.08 * momentum, 0, 100)
    utad_strength = clamp(0.38 * hazard + 0.23 * max(0.0, momentum - 48.0) + 0.20 * breakout + 0.19 * (100.0 - stability), 0, 100)
    feeble_rally_score = clamp(0.36 * hazard + 0.26 * volume_dry_up + 0.20 * max(0.0, breakout - trend + 50.0) + 0.18 * (100.0 - resilience), 0, 100)
    negative_divergence = clamp(0.42 * hazard + 0.28 * max(0.0, breakout - momentum + 50.0) + 0.30 * (100.0 - stability), 0, 100)
    volume_profile_poc_distance = clamp(0.50 * range_width_score + 0.25 * abs(momentum - 50.0) + 0.25 * hazard, 0, 100)
    order_block_resistance = clamp(0.44 * breakout + 0.26 * hazard + 0.18 * negative_divergence + 0.12 * (100.0 - stability), 0, 100)
    sow_strength = clamp(0.46 * hazard + 0.24 * max(0.0, 55.0 - trend) + 0.18 * (100.0 - resilience) + 0.12 * max(0.0, 52.0 - signal), 0, 100)
    accumulation_spring_score = clamp(0.24 * spring_strength + 0.18 * selling_climax_score + 0.20 * sos_strength + 0.14 * volume_dry_up + 0.14 * higher_low_formation + 0.10 * range_width_score, 0, 100)
    wyckoff_accumulation_score = clamp(0.16 * selling_climax_score + 0.12 * range_width_score + 0.20 * spring_strength + 0.20 * sos_strength + 0.14 * volume_dry_up + 0.12 * higher_low_formation + 0.06 * min(100.0, bottom + squeeze) / 2.0, 0, 100)
    wyckoff_distribution_score = clamp(0.26 * utad_strength + 0.16 * feeble_rally_score + 0.17 * negative_divergence + 0.12 * volume_profile_poc_distance + 0.15 * order_block_resistance + 0.14 * sow_strength, 0, 100)
    phase = "Wyckoff Neutral / Proxy"
    if wyckoff_distribution_score >= max(wyckoff_accumulation_score, accumulation_spring_score, reacc_strength) and wyckoff_distribution_score >= 62:
        phase = "Distribution Proxy - UTAD/SOW risk"
    elif accumulation_spring_score >= 62:
        phase = "Accumulation Proxy - Spring/SOS watch"
    elif reacc_strength >= 62:
        phase = "Reaccumulation Proxy - SOS watch"
    return {
        "current_wyckoff_phase": phase,
        "spring_strength": round(spring_strength, 2),
        "selling_climax_score": round(selling_climax_score, 2),
        "sos_strength": round(sos_strength, 2),
        "volume_dry_up": round(volume_dry_up, 2),
        "higher_low_formation": round(higher_low_formation, 2),
        "range_width_score": round(range_width_score, 2),
        "reacc_strength": round(reacc_strength, 2),
        "spring_confirmation": round(spring_confirmation, 2),
        "utad_strength": round(utad_strength, 2),
        "feeble_rally_score": round(feeble_rally_score, 2),
        "negative_divergence": round(negative_divergence, 2),
        "volume_profile_poc_distance": round(volume_profile_poc_distance, 2),
        "volume_profile_poc_distance_pct": 0.0,
        "order_block_resistance": round(order_block_resistance, 2),
        "sow_strength": round(sow_strength, 2),
        "accumulation_spring_score": round(accumulation_spring_score, 2),
        "wyckoff_accumulation_score": round(wyckoff_accumulation_score, 2),
        "wyckoff_distribution_score": round(wyckoff_distribution_score, 2),
        "wyckoff_phase_score": round(max(accumulation_spring_score, wyckoff_accumulation_score, reacc_strength, wyckoff_distribution_score), 2),
        "wyckoff_strength_score": round(max(accumulation_spring_score, wyckoff_accumulation_score, reacc_strength, wyckoff_distribution_score), 2),
        "spring_detected": bool(spring_strength >= 66),
        "sos_detected": bool(sos_strength >= 66),
        "utad_detected": bool(utad_strength >= 66),
        "sow_detected": bool(sow_strength >= 62),
        "wyckoff_events": [x for x, ok in [("Spring", spring_strength >= 66), ("SOS/LPS", sos_strength >= 66), ("UT/UTAD", utad_strength >= 66), ("SOW/LPSY", sow_strength >= 62)] if ok],
    }


def enrich_wyckoff_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    proxy = wyckoff_proxy_from_row(out)
    for key, value in proxy.items():
        if key not in out or out.get(key) in (None, ""):
            out[key] = value
    for key in WYCKOFF_NUMERIC_KEYS:
        if key not in out:
            out[key] = 0.0
    out.setdefault("current_wyckoff_phase", proxy.get("current_wyckoff_phase", "Wyckoff Neutral / Watch"))
    out["wyckoff_strength_score"] = round(max(
        safe_float(out.get("accumulation_spring_score"), 0.0),
        safe_float(out.get("wyckoff_accumulation_score"), 0.0),
        safe_float(out.get("reacc_strength"), 0.0),
        safe_float(out.get("wyckoff_distribution_score"), 0.0),
        safe_float(out.get("wyckoff_strength_score"), 0.0),
    ), 2)
    out["spring_detected"] = bool(out.get("spring_detected")) or safe_float(out.get("spring_strength"), 0.0) >= 66.0
    out["sos_detected"] = bool(out.get("sos_detected")) or safe_float(out.get("sos_strength"), 0.0) >= 66.0
    out["utad_detected"] = bool(out.get("utad_detected")) or safe_float(out.get("utad_strength"), 0.0) >= 66.0
    out["sow_detected"] = bool(out.get("sow_detected")) or safe_float(out.get("sow_strength"), 0.0) >= 62.0
    events = list(out.get("wyckoff_events") or proxy.get("wyckoff_events", []) or [])
    for name, ok in [("Spring", out["spring_detected"]), ("SOS/LPS", out["sos_detected"]), ("UT/UTAD", out["utad_detected"]), ("SOW/LPSY", out["sow_detected"])]:
        if ok and name not in events:
            events.append(name)
    out["wyckoff_events"] = events[:6]
    return out

def infer_playbook(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    label = str(row.get("consensus_label") or row.get("category") or row.get("anchor_category") or "").upper()
    trend = safe_float(row.get("trend_quality"), 50.0)
    momentum = safe_float(row.get("momentum_score"), safe_float(row.get("signal_score"), 50.0))
    signal = safe_float(row.get("signal_score"), 50.0)
    breakout = safe_float(row.get("breakout_score"), 0.0)
    bottom = safe_float(row.get("bottom_score"), 0.0)
    squeeze = safe_float(row.get("squeeze_score"), 0.0)
    hazard = safe_float(row.get("hazard_score"), 50.0)
    liquidity = safe_float(row.get("liquidity_score"), 50.0)
    q_prob = safe_float(row.get("q_prob"), 50.0)
    stability = safe_float(row.get("stability_score"), 50.0)
    resilience = safe_float(row.get("resilience_score"), 50.0)
    acc_spring = safe_float(row.get("accumulation_spring_score"), 0.0)
    full_acc = safe_float(row.get("wyckoff_accumulation_score"), 0.0)
    reacc = safe_float(row.get("reacc_strength"), 0.0)
    distribution = safe_float(row.get("wyckoff_distribution_score"), 0.0)
    spring = safe_float(row.get("spring_strength"), 0.0)
    sc = safe_float(row.get("selling_climax_score"), 0.0)
    sos = safe_float(row.get("sos_strength"), 0.0)
    dry = safe_float(row.get("volume_dry_up"), 0.0)
    hl = safe_float(row.get("higher_low_formation"), 0.0)
    utad = safe_float(row.get("utad_strength"), 0.0)
    sow = safe_float(row.get("sow_strength"), 0.0)
    range_score = safe_float(row.get("range_width_score"), 0.0)
    entropy_penalty = safe_float(row.get("entropy_penalty"), 0.0)
    info_edge = safe_float(row.get("information_edge_score"), 45.0)
    stoch_no_trade = safe_float(row.get("stochastic_no_trade_score"), 0.0)
    graph_spoofing = safe_float(row.get("graph_spoofing_risk"), 0.0)
    inventory_risk = safe_float(row.get("inventory_risk_score"), 50.0)
    squeeze_prob = safe_float(row.get("particle_squeeze_prob"), 33.0)
    mean_rev_prob = safe_float(row.get("particle_mean_reversion_prob"), 33.0)
    momentum_prob = safe_float(row.get("particle_momentum_prob"), 33.0)
    crash_prob = safe_float(row.get("particle_momentum_crash_prob"), 18.0)
    hidden_regime = str(row.get("hidden_regime_label") or "")
    hard_liquidity_fail = liquidity < settings["min_liquidity"]
    if hard_liquidity_fail:
        return {"key": "no_trade", "name": "No Trade / Uzak Dur", "side": "flat", "fit_score": clamp(100.0 - max(liquidity, 0.0) + hazard * 0.30 + entropy_penalty * 0.25, 0, 100), "priority": 99}
    if stoch_no_trade >= 84.0 or entropy_penalty >= 48.0 or graph_spoofing >= 86.0:
        return {"key": "no_trade", "name": "No Trade / Stochastic-Entropy Guard", "side": "flat", "fit_score": clamp(0.36 * stoch_no_trade + 0.28 * entropy_penalty + 0.22 * graph_spoofing + 0.14 * inventory_risk, 0, 100), "priority": 98}
    if distribution >= 67.0 and distribution >= max(acc_spring, full_acc, reacc) - 4.0 and (crash_prob >= 34.0 or hidden_regime == "latent-crash-risk" or sow >= 54.0):
        return {
            "key": "wyckoff_distribution",
            "name": "Wyckoff Distribution / UTAD Short Bias",
            "side": "short_watch",
            "fit_score": clamp(0.22 * distribution + 0.18 * utad + 0.17 * sow + 0.12 * safe_float(row.get("negative_divergence"), 50.0) + 0.11 * safe_float(row.get("order_block_resistance"), 50.0) + 0.10 * liquidity + 0.06 * crash_prob + 0.04 * info_edge, 0, 100),
            "priority": 0,
        }
    label_avoid = "UZAK" in label or "AVOID" in label
    if label_avoid or hazard >= max(settings["max_hazard"] + 12.0, 82.0):
        return {"key": "no_trade", "name": "No Trade / Uzak Dur", "side": "flat", "fit_score": clamp(100.0 - max(liquidity, 0.0) + hazard * 0.30, 0, 100), "priority": 99}
    if full_acc >= 67.0 and spring >= 58.0 and sos >= 55.0 and hazard <= settings["max_hazard"] + 10.0:
        return {
            "key": "wyckoff_accumulation",
            "name": "Wyckoff Accumulation / 5 Phase",
            "side": "long_watch",
            "fit_score": clamp(0.26 * full_acc + 0.16 * sc + 0.18 * spring + 0.18 * sos + 0.10 * dry + 0.07 * hl + 0.05 * liquidity, 0, 100),
            "priority": 1,
        }
    if acc_spring >= 66.0 and spring >= 60.0 and hazard <= settings["max_hazard"] + 10.0:
        return {
            "key": "accumulation_spring",
            "name": "Wyckoff Accumulation Spring",
            "side": "long_watch",
            "fit_score": clamp(0.28 * acc_spring + 0.20 * spring + 0.15 * sc + 0.15 * sos + 0.10 * dry + 0.07 * hl + 0.05 * liquidity, 0, 100),
            "priority": 2,
        }
    if reacc >= 66.0 and trend >= 55.0 and sos >= 54.0 and hazard <= settings["max_hazard"] + 9.0:
        return {
            "key": "wyckoff_reaccumulation",
            "name": "Wyckoff Reaccumulation / Markup Continuation",
            "side": "long_watch",
            "fit_score": clamp(0.30 * reacc + 0.18 * sos + 0.16 * trend + 0.13 * dry + 0.11 * hl + 0.07 * range_score + 0.05 * liquidity, 0, 100),
            "priority": 3,
        }
    if breakout >= max(62.0, bottom + 5.0) and trend >= 52 and signal >= 54:
        return {"key": "breakout_retest", "name": "Breakout + Retest", "side": "long_watch", "fit_score": clamp(0.36 * breakout + 0.22 * trend + 0.18 * momentum + 0.14 * liquidity + 0.10 * q_prob, 0, 100), "priority": 4}
    if trend >= 62 and resilience >= 52 and hazard <= settings["max_hazard"] + 4.0:
        return {"key": "trend_pullback", "name": "Trend Pullback", "side": "long_watch", "fit_score": clamp(0.32 * trend + 0.20 * resilience + 0.18 * liquidity + 0.16 * q_prob + 0.14 * stability, 0, 100), "priority": 5}
    if squeeze >= 56 and squeeze_prob >= 48 and hazard <= settings["max_hazard"] + 6.0 and crash_prob < 62.0:
        return {"key": "squeeze_breakout", "name": "Squeeze Breakout", "side": "directional_watch", "fit_score": clamp(0.30 * squeeze + 0.18 * squeeze_prob + 0.16 * liquidity + 0.13 * trend + 0.11 * signal + 0.07 * stability + 0.05 * info_edge, 0, 100), "priority": 6}
    if bottom >= max(58.0, breakout - 5.0) and q_prob >= 46 and mean_rev_prob >= 44 and hazard <= settings["max_hazard"] + 8.0:
        return {"key": "mean_reversion", "name": "Dipten Dönüş / Mean Reversion", "side": "long_watch", "fit_score": clamp(0.28 * bottom + 0.18 * mean_rev_prob + 0.16 * q_prob + 0.15 * liquidity + 0.10 * stability + 0.08 * signal + 0.05 * info_edge, 0, 100), "priority": 7}
    if momentum >= 58 and trend >= 52 and q_prob >= 52 and momentum_prob >= 48 and crash_prob < 58.0:
        return {"key": "momentum_continuation", "name": "Momentum Devamı", "side": "long_watch", "fit_score": clamp(0.27 * momentum + 0.19 * trend + 0.16 * momentum_prob + 0.14 * q_prob + 0.12 * liquidity + 0.08 * signal + 0.04 * info_edge, 0, 100), "priority": 8}
    return {"key": "watch_only", "name": "Teyit Bekle / Watch", "side": "watch", "fit_score": clamp(0.28 * trend + 0.22 * signal + 0.18 * q_prob + 0.16 * liquidity + 0.16 * stability, 0, 100), "priority": 12}

def expectancy_from_row(row: Dict[str, Any], playbook: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:
    bt = row.get("backtest") or {}
    if isinstance(bt, dict) and safe_int(bt.get("trades"), 0) > 0:
        base_exp = safe_float(bt.get("expectancy_r"), 0.0)
        win_rate = safe_float(bt.get("win_rate"), 0.0) / 100.0
        profit_factor = safe_float(bt.get("profit_factor"), 0.0)
        source = "walk_forward_quick"
        trades = safe_int(bt.get("trades"), 0)
    else:
        q_prob = clamp(safe_float(row.get("q_prob"), 50.0), 5, 95) / 100.0
        hazard = safe_float(row.get("hazard_score"), 50.0)
        liquidity = safe_float(row.get("liquidity_score"), 50.0)
        fit = safe_float(playbook.get("fit_score"), 50.0)
        regime_adj = 0.04 if regime.get("mode") == "risk_on" else -0.04 if regime.get("mode") in {"risk_off", "defensive"} else 0.0
        win_rate = clamp(0.34 + 0.26 * q_prob + 0.14 * (fit / 100.0) + 0.07 * (liquidity / 100.0) - 0.12 * max(0.0, hazard - 62.0) / 100.0 + regime_adj, 0.22, 0.72)
        avg_win_r = 1.18 + 0.44 * (fit / 100.0) + 0.18 * max(0.0, safe_float(row.get("breakout_score"), 0.0) - 55.0) / 45.0
        avg_loss_r = 1.00 + 0.12 * max(0.0, hazard - 62.0) / 38.0
        cost_r = 0.035 + 0.04 * max(0.0, 45.0 - liquidity) / 45.0
        base_exp = win_rate * avg_win_r - (1.0 - win_rate) * avg_loss_r - cost_r
        profit_factor = (win_rate * avg_win_r) / max((1.0 - win_rate) * avg_loss_r, 1e-9)
        source = "bayesian_proxy"
        trades = 0
    exp_score = clamp(50.0 + base_exp * 38.0 + (profit_factor - 1.0) * 14.0, 0, 100)
    return {
        "expectancy_r": round(base_exp, 3),
        "expectancy_score": round(exp_score, 2),
        "win_probability": round(win_rate * 100.0, 2),
        "profit_factor": round(profit_factor, 3),
        "trades": trades,
        "source": source,
    }


def bayesian_confidence(row: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:
    priors = {
        "breakout_retest": 0.46,
        "trend_pullback": 0.48,
        "squeeze_breakout": 0.42,
        "mean_reversion": 0.43,
        "momentum_continuation": 0.45,
        "accumulation_spring": 0.49,
        "wyckoff_reaccumulation": 0.48,
        "wyckoff_distribution": 0.51,
        "wyckoff_accumulation": 0.47,
        "watch_only": 0.38,
        "no_trade": 0.18,
    }
    key = str(playbook.get("key"))
    p = priors.get(key, 0.40)
    logit = math.log(p / max(1.0 - p, 1e-9))
    if key == "wyckoff_distribution":
        wy_score = safe_float(row.get("wyckoff_distribution_score"), safe_float(playbook.get("fit_score"), 50.0))
        signal_e = ((safe_float(row.get("utad_strength"), 50.0) + safe_float(row.get("sow_strength"), 50.0)) / 2.0 - 50.0) / 100.0
        hazard_e = (safe_float(row.get("hazard_score"), 50.0) - 50.0) / 100.0
        regime_e = 0.10 if regime.get("mode") in {"risk_off", "defensive", "volatile"} else -0.08 if regime.get("mode") == "risk_on" else 0.0
    else:
        if key == "accumulation_spring":
            wy_score = safe_float(row.get("accumulation_spring_score"), safe_float(playbook.get("fit_score"), 50.0))
        elif key == "wyckoff_reaccumulation":
            wy_score = safe_float(row.get("reacc_strength"), safe_float(playbook.get("fit_score"), 50.0))
        elif key == "wyckoff_accumulation":
            wy_score = safe_float(row.get("wyckoff_accumulation_score"), safe_float(playbook.get("fit_score"), 50.0))
        else:
            wy_score = safe_float(playbook.get("fit_score"), 50.0)
        signal_e = (safe_float(row.get("signal_score"), 50.0) - 50.0) / 100.0
        hazard_e = -(safe_float(row.get("hazard_score"), 50.0) - 50.0) / 100.0
        regime_e = 0.12 if regime.get("mode") == "risk_on" else -0.12 if regime.get("mode") in {"risk_off", "defensive"} else 0.0
    info_e = (safe_float(row.get("information_edge_score"), 45.0) - 50.0) / 100.0 - safe_float(row.get("entropy_penalty"), 12.0) / 130.0
    hidden_e = (safe_float(row.get("latent_regime_score"), 50.0) - 50.0) / 100.0
    inv_e = (safe_float(row.get("inventory_control_score"), 50.0) - 50.0) / 100.0
    graph_e = (safe_float(row.get("order_flow_network_score"), 50.0) - 50.0) / 100.0 - safe_float(row.get("graph_spoofing_risk"), 25.0) / 160.0
    if key == "wyckoff_distribution":
        hidden_e += safe_float(row.get("particle_momentum_crash_prob"), 18.0) / 220.0
    else:
        hidden_e -= safe_float(row.get("particle_momentum_crash_prob"), 18.0) / 260.0
    evidence = {
        "trend": (safe_float(row.get("trend_quality"), 50.0) - 50.0) / 100.0,
        "liquidity": (safe_float(row.get("liquidity_score"), 50.0) - 50.0) / 100.0,
        "signal": signal_e,
        "wyckoff": (wy_score - 50.0) / 100.0,
        "expectancy": safe_float(expectancy.get("expectancy_r"), 0.0),
        "hazard": hazard_e,
        "regime": regime_e,
        "information": info_e,
        "hidden_regime": hidden_e,
        "inventory_control": inv_e,
        "order_flow_graph": graph_e,
    }
    logit += 1.05 * evidence["trend"] + 1.08 * evidence["liquidity"] + 1.05 * evidence["signal"] + 1.18 * evidence["wyckoff"] + 0.90 * evidence["expectancy"] + 1.05 * evidence["hazard"] + 0.65 * evidence["regime"] + 0.78 * evidence["information"] + 0.58 * evidence["hidden_regime"] + 0.55 * evidence["inventory_control"] + 0.42 * evidence["order_flow_graph"]
    posterior = sigmoid(logit)
    coverage = safe_float(row.get("coverage_pct"), safe_float(row.get("timeframes_count"), 3) * 20.0)
    trades = safe_int(expectancy.get("trades"), 0)
    wy_bonus = clamp(max(0.0, wy_score - 55.0) / 3.5, 0.0, 12.0) if key in WYCKOFF_STRATEGY_KEYS else 0.0
    info_bonus = clamp(max(0.0, safe_float(row.get("information_edge_score"), 45.0) - 50.0) / 5.0 + max(0.0, safe_float(row.get("inventory_control_score"), 50.0) - 50.0) / 8.0, 0.0, 10.0)
    n_eff = clamp(10.0 + coverage / 8.0 + min(trades, 80) / 4.0 + wy_bonus + info_bonus, 10.0, 64.0)
    std = math.sqrt(max(posterior * (1.0 - posterior), 1e-9) / (n_eff + 2.0))
    lo = clamp((posterior - 1.64 * std) * 100.0, 0, 100)
    hi = clamp((posterior + 1.64 * std) * 100.0, 0, 100)
    return {
        "posterior_pct": round(posterior * 100.0, 2),
        "interval_low_pct": round(lo, 2),
        "interval_high_pct": round(hi, 2),
        "model_uncertainty": "düşük" if hi - lo < 18 else "orta" if hi - lo < 30 else "yüksek",
        "evidence": {k: round(v, 3) for k, v in evidence.items()},
        "prior": priors.get(key, 0.40),
    }

def liquidity_gate(row: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    raw_liquidity = safe_float(row.get("liquidity_score"), 50.0)
    entropy_penalty = safe_float(row.get("entropy_penalty"), 0.0)
    graph_spoofing = safe_float(row.get("graph_spoofing_risk"), 0.0)
    hidden_liquidity = safe_float(row.get("hidden_liquidity_score"), 45.0)
    info_edge = safe_float(row.get("information_edge_score"), 45.0)
    inventory_risk = safe_float(row.get("inventory_risk_score"), 50.0)
    liquidity = clamp(raw_liquidity - 0.22 * entropy_penalty - 0.10 * graph_spoofing - 0.08 * max(0.0, inventory_risk - 68.0) + 0.06 * max(0.0, hidden_liquidity - 50.0) + 0.04 * max(0.0, info_edge - 50.0), 0, 100)
    spread = safe_float(row.get("spread_bps"), safe_float(row.get("spread_proxy_bps"), 0.0))
    slippage = safe_float(row.get("expected_slippage_bps_100usdt"), 0.0)
    depth_1 = safe_float(row.get("depth_bid_1pct_usdt"), 0.0) + safe_float(row.get("depth_ask_1pct_usdt"), 0.0)
    reasons = []
    ok = True
    if liquidity < settings["min_liquidity"]:
        ok = False
        reasons.append(f"Likidite skoru {liquidity:.1f} < eşik {settings['min_liquidity']:.1f}")
    if spread and spread > 80:
        ok = False
        reasons.append(f"Spread {spread:.1f} bps çok geniş")
    if slippage and slippage > 120:
        ok = False
        reasons.append(f"100 USDT tahmini slippage {slippage:.1f} bps")
    if depth_1 and depth_1 < 2500:
        ok = False
        reasons.append("1% order book derinliği zayıf")
    if entropy_penalty >= 38:
        ok = False
        reasons.append(f"Order-flow entropy penalty yüksek: {entropy_penalty:.1f}")
    if info_edge < 24:
        ok = False
        reasons.append(f"Mutual-information edge zayıf: {info_edge:.1f}")
    if graph_spoofing >= 78:
        ok = False
        reasons.append(f"Graph spoofing/wall riski yüksek: {graph_spoofing:.1f}")
    if inventory_risk >= 86:
        ok = False
        reasons.append(f"HJB inventory risk yüksek: {inventory_risk:.1f}")
    if not reasons:
        reasons.append("Likidite + entropy + graph + HJB kapısı geçildi")
    return {
        "passed": bool(ok),
        "raw_liquidity_score": round(raw_liquidity, 2),
        "liquidity_score": round(liquidity, 2),
        "spread_bps": round(spread, 2),
        "expected_slippage_bps_100usdt": round(slippage, 2),
        "depth_1pct_usdt": round(depth_1, 2),
        "entropy_penalty": round(entropy_penalty, 2),
        "information_edge_score": round(info_edge, 2),
        "graph_spoofing_risk": round(graph_spoofing, 2),
        "inventory_risk_score": round(inventory_risk, 2),
        "reasons": reasons[:6],
    }


def final_score(row: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any], gate: Dict[str, Any]) -> Dict[str, Any]:
    weights = regime.get("weights") or strategy_weights_for_mode(str(regime.get("mode") or "neutral"))
    key = str(playbook.get("key") or "")
    side = str(playbook.get("side") or "")
    trend = clamp(safe_float(row.get("trend_quality"), 50.0), 0, 100)
    momentum = clamp(safe_float(row.get("momentum_score"), safe_float(row.get("signal_score"), 50.0)), 0, 100)
    liquidity = clamp(safe_float(gate.get("liquidity_score"), safe_float(row.get("liquidity_score"), 50.0)), 0, 100)
    book_imbalance = safe_float(row.get("book_imbalance"), 0.0)
    if side == "short_watch":
        micro = clamp(50.0 - 0.22 * book_imbalance - 0.18 * max(0.0, safe_float(row.get("spread_bps"), 0.0) - 25.0) - 0.08 * safe_float(row.get("expected_slippage_bps_100usdt"), 0.0), 0, 100)
        regime_score = clamp(58.0 + safe_float(regime.get("risk_score"), 50.0) * 0.30 - safe_float(regime.get("bias_score"), 50.0) * 0.18, 0, 100)
    else:
        micro = clamp(50.0 + 0.22 * book_imbalance - 0.18 * max(0.0, safe_float(row.get("spread_bps"), 0.0) - 25.0) - 0.08 * safe_float(row.get("expected_slippage_bps_100usdt"), 0.0), 0, 100)
        regime_score = clamp(100.0 - safe_float(regime.get("risk_score"), 50.0) * 0.45 + safe_float(regime.get("bias_score"), 50.0) * 0.45, 0, 100)
    exp = clamp(safe_float(expectancy.get("expectancy_score"), 50.0), 0, 100)
    relative = clamp(safe_float(row.get("q_prob"), 50.0), 0, 100)
    context = 50.0
    fit = clamp(safe_float(playbook.get("fit_score"), 50.0), 0, 100)
    hazard = clamp(safe_float(row.get("hazard_score"), 50.0), 0, 100)
    wy_score = clamp(max(
        safe_float(row.get("accumulation_spring_score"), 0.0),
        safe_float(row.get("wyckoff_accumulation_score"), 0.0),
        safe_float(row.get("reacc_strength"), 0.0),
        safe_float(row.get("wyckoff_distribution_score"), 0.0),
    ), 0, 100)
    info_edge = clamp(safe_float(row.get("information_edge_score"), 45.0), 0, 100)
    entropy_penalty = clamp(safe_float(row.get("entropy_penalty"), 0.0), 0, 60)
    inventory_control = clamp(safe_float(row.get("inventory_control_score"), 50.0), 0, 100)
    inv_risk = clamp(safe_float(row.get("inventory_risk_score"), 50.0), 0, 100)
    graph_score = clamp(safe_float(row.get("order_flow_network_score"), 50.0), 0, 100)
    graph_spoof = clamp(safe_float(row.get("graph_spoofing_risk"), 25.0), 0, 100)
    latent_score = clamp(safe_float(row.get("latent_regime_score"), 50.0), 0, 100)
    gp_edge = clamp(safe_float(row.get("gp_edge_score"), 50.0), 0, 100)
    advanced_score = clamp(0.23 * info_edge + 0.21 * inventory_control + 0.20 * graph_score + 0.18 * latent_score + 0.18 * gp_edge, 0, 100)
    base_score = (
        weights.get("trend", 0.16) * trend
        + weights.get("momentum", 0.13) * momentum
        + weights.get("liquidity", 0.15) * liquidity
        + weights.get("microstructure", 0.12) * micro
        + weights.get("regime", 0.12) * regime_score
        + weights.get("expectancy", 0.13) * exp
        + weights.get("relative", 0.06) * relative
        + weights.get("context", 0.05) * context
        + weights.get("fit", 0.08) * fit
    )
    wy_boost = 0.0
    if key in WYCKOFF_STRATEGY_KEYS:
        wy_boost = clamp((wy_score - 58.0) * 0.10, 0.0, 4.5)
    advanced_boost = clamp((advanced_score - 50.0) * 0.075, -3.5, 4.2)
    advanced_penalty = 0.045 * entropy_penalty + 0.035 * max(0.0, inv_risk - 62.0) + 0.040 * max(0.0, graph_spoof - 54.0)
    if key == "wyckoff_distribution":
        risk_penalty = 0.08 * max(0.0, hazard - 84.0) + advanced_penalty * 0.75 + (10.0 if not gate.get("passed") else 0.0)
    else:
        risk_penalty = 0.22 * max(0.0, hazard - 58.0) + advanced_penalty + (10.0 if not gate.get("passed") else 0.0) + (8.0 if playbook.get("key") == "no_trade" else 0.0)
    score = clamp(base_score + wy_boost + advanced_boost - risk_penalty, 0, 100)
    components = {
        "trend": round(trend * weights.get("trend", 0.16), 2),
        "momentum": round(momentum * weights.get("momentum", 0.13), 2),
        "liquidity": round(liquidity * weights.get("liquidity", 0.15), 2),
        "microstructure": round(micro * weights.get("microstructure", 0.12), 2),
        "regime": round(regime_score * weights.get("regime", 0.12), 2),
        "expectancy": round(exp * weights.get("expectancy", 0.13), 2),
        "relative_strength": round(relative * weights.get("relative", 0.06), 2),
        "strategy_fit": round(fit * weights.get("fit", 0.08), 2),
        "wyckoff_boost": round(wy_boost, 2),
        "advanced_quant": round(advanced_boost, 2),
        "information_edge": round(info_edge * 0.04, 2),
        "inventory_control": round(inventory_control * 0.04, 2),
        "graph_network": round(graph_score * 0.04, 2),
        "risk_penalty": round(-risk_penalty, 2),
    }
    return {"score": round(score, 2), "components": components, "risk_penalty": round(risk_penalty, 2)}

def _pct_from_prices(entry: float, target: float, side: str = "long") -> float:
    if entry <= 0 or target <= 0:
        return 0.0
    if side == "short":
        return (entry / target - 1.0) * 100.0 if target < entry else -(target / entry - 1.0) * 100.0
    return (target / entry - 1.0) * 100.0


def build_trade_plan(row: Dict[str, Any], score: Dict[str, Any], confidence: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any]) -> Dict[str, Any]:
    hazard = safe_float(row.get("hazard_score"), 50.0)
    liquidity = safe_float(row.get("liquidity_score"), 50.0)
    atr = safe_float(row.get("atr_pct"), 0.0)
    final = safe_float(score.get("score"), 0.0)
    conf = safe_float(confidence.get("posterior_pct"), 0.0)
    key = str(playbook.get("key") or "")
    last = safe_float(row.get("last_price"), 0.0)
    range_high = safe_float(row.get("wyckoff_range_high"), 0.0)
    range_low = safe_float(row.get("wyckoff_range_low"), 0.0)
    spring_low = safe_float(row.get("wyckoff_spring_low"), range_low)
    utad_high = safe_float(row.get("wyckoff_utad_high"), range_high)
    fib_long = safe_float(row.get("wyckoff_fib_1618_long"), 0.0)
    fib_short = safe_float(row.get("wyckoff_fib_1618_short"), 0.0)
    major_support = safe_float(row.get("wyckoff_major_support"), range_low)
    range_width_pct = safe_float(row.get("wyckoff_range_width_pct"), 0.0)
    stop_pct = clamp(2.2 + 0.045 * hazard + 0.35 * atr + (0.8 if regime.get("mode") == "volatile" else 0.0), 2.0, 12.0)
    entry_low_pct = -clamp(0.35 + hazard / 160.0, 0.25, 1.1)
    entry_high_pct = clamp(0.45 + max(0.0, final - 65.0) / 90.0, 0.35, 1.5)
    entry_note = "Strateji eşiği ve likidite teyidi bekle"
    tp1_pct = 0.0
    tp2_pct = 0.0
    tp3_pct = 0.0
    stop_price = None
    tp1 = None
    tp2 = None
    tp3 = None
    wyckoff_plan: Dict[str, Any] = {}
    side_calc = "short" if key == "wyckoff_distribution" else "long"
    if key in {"accumulation_spring", "wyckoff_accumulation"} and last > 0:
        entry_note = "Phase C Spring sonrası Phase D SOS/LPS onayı; düşük hacimli LPS korunmalı"
        entry_low_pct = -0.35
        entry_high_pct = 0.95
        stop_price = round((spring_low if spring_low > 0 else last * 0.96) * 0.992, 12)
        stop_pct = clamp((last / max(stop_price, 1e-9) - 1.0) * 100.0, 0.8, 12.0)
        width = max(0.0, range_high - range_low)
        tp1_raw = last + width * (0.82 if key == "wyckoff_accumulation" else 0.78)
        tp2_raw = range_high if range_high > last else last * (1.0 + max(range_width_pct, 6.0) / 100.0)
        tp3_raw = fib_long if fib_long > max(tp2_raw, last) else last * (1.0 + max(range_width_pct * 1.618, 12.0) / 100.0)
        tp1, tp2, tp3 = round(tp1_raw, 12), round(tp2_raw, 12), round(tp3_raw, 12)
        tp1_pct = clamp((tp1_raw / last - 1.0) * 100.0, 2.0, 45.0)
        tp2_pct = clamp((tp2_raw / last - 1.0) * 100.0, tp1_pct, 65.0)
        tp3_pct = clamp((tp3_raw / last - 1.0) * 100.0, tp2_pct, 95.0)
        wyckoff_plan = {"phase_a": "SC/AR", "phase_b": "ST + TR", "phase_c": "Spring", "phase_d": "SOS/LPS", "phase_e": "Markup başlangıcı", "stop_rule": "Spring low'un %0.8 altı"}
    elif key == "wyckoff_reaccumulation" and last > 0:
        entry_note = "Markup sonrası re-accumulation range üst bandı + SOS onayı"
        entry_low_pct = -0.20
        entry_high_pct = 1.15
        stop_price = round((range_low if range_low > 0 else last * 0.94) * 0.9925, 12)
        stop_pct = clamp((last / max(stop_price, 1e-9) - 1.0) * 100.0, 1.2, 12.0)
        strength = safe_float(row.get("reacc_strength"), 65.0)
        tp1_pct = clamp(11.0 + (strength - 65.0) * 0.10, 11.0, 16.0)
        tp2_pct = clamp(22.0 + (strength - 65.0) * 0.20, 22.0, 30.0)
        tp3_raw = fib_long if fib_long > last else last * (1.0 + max(range_width_pct * 1.618, 32.0) / 100.0)
        tp1 = round(last * (1.0 + tp1_pct / 100.0), 12)
        tp2 = round(last * (1.0 + tp2_pct / 100.0), 12)
        tp3 = round(tp3_raw, 12)
        tp3_pct = clamp((tp3_raw / last - 1.0) * 100.0, tp2_pct, 95.0)
        wyckoff_plan = {"range_rule": "Üst bant + SOS", "reaction": "Düşük hacimli reaction", "stop_rule": "Range alt bandının %0.75 altı", "markup_targets": "TP1 %11-16, TP2 %22-30, TP3 Fib 1.618"}
    elif key == "wyckoff_distribution" and last > 0:
        entry_note = "UTAD re-test + SOW/LPSY onayı; short bias / spotta riskten kaç"
        entry_low_pct = -0.55
        entry_high_pct = 0.70
        stop_price = round((utad_high if utad_high > 0 else last * 1.035) * 1.0065, 12)
        stop_pct = clamp((stop_price / max(last, 1e-9) - 1.0) * 100.0, 0.65, 14.0)
        strength = safe_float(row.get("wyckoff_distribution_score"), 70.0)
        down1_pct = clamp(9.0 + (strength - 70.0) * 0.10, 9.0, 14.0)
        down2_pct = clamp(22.0 + (strength - 70.0) * 0.15, 22.0, 28.0)
        tp1_raw = last * (1.0 - down1_pct / 100.0)
        tp2_raw = last * (1.0 - down2_pct / 100.0)
        tp3_raw = major_support if 0 < major_support < last else (fib_short if 0 < fib_short < last else last * (1.0 - max(range_width_pct * 1.3, 32.0) / 100.0))
        tp1, tp2, tp3 = round(max(tp1_raw, 0.0), 12), round(max(tp2_raw, 0.0), 12), round(max(tp3_raw, 0.0), 12)
        tp1_pct, tp2_pct, tp3_pct = -down1_pct, -down2_pct, -clamp((last / max(tp3_raw, 1e-9) - 1.0) * 100.0, down2_pct, 95.0)
        wyckoff_plan = {"phase_a_b": "Uptrend tepesi + trading range + feeble rallies", "phase_c": "UT/UTAD", "phase_d": "SOW + LPSY", "phase_e": "Markdown başlangıcı", "stop_rule": "UT high'un %0.65 üstü"}
    else:
        if key == "mean_reversion":
            stop_pct = clamp(stop_pct * 0.88, 1.8, 9.0)
            entry_note = "Daha yüksek dip ve panik hacminin sönmesi"
            entry_low_pct = -0.65
            entry_high_pct = 0.45
        elif key == "squeeze_breakout":
            stop_pct = clamp(stop_pct * 1.05, 2.4, 12.0)
            entry_note = "Dar banttan yön kırılımı ve hacim genişlemesi"
            entry_low_pct = -0.25
            entry_high_pct = 1.10
        elif key == "breakout_retest":
            entry_note = "Kırılım üstünde kalıcılık + retest hacim teyidi"
            entry_low_pct = -0.45
            entry_high_pct = 0.85
        elif key == "trend_pullback":
            entry_note = "EMA bandı/pullback bölgesinde alıcı teyidi"
            entry_low_pct = -0.85
            entry_high_pct = 0.35
        rr_base = 1.35 + max(0.0, final - settings["min_score"]) / 55.0 + max(0.0, safe_float(expectancy.get("expectancy_r"), 0.0)) * 0.32
        tp1_pct = clamp(stop_pct * rr_base, 2.2, 24.0)
        tp2_pct = clamp(tp1_pct * (1.55 + max(0.0, safe_float(row.get("breakout_score"), 0.0) - 55.0) / 180.0), tp1_pct + 0.8, 44.0)
        tp3_pct = clamp(tp2_pct * 1.38, tp2_pct + 1.2, 65.0)
        stop_price = round(last * (1.0 - stop_pct / 100.0), 12) if last > 0 else None
        tp1 = round(last * (1.0 + tp1_pct / 100.0), 12) if last > 0 else None
        tp2 = round(last * (1.0 + tp2_pct / 100.0), 12) if last > 0 else None
        tp3 = round(last * (1.0 + tp3_pct / 100.0), 12) if last > 0 else None
    entry_low = round(last * (1.0 + entry_low_pct / 100.0), 12) if last > 0 else None
    entry_high = round(last * (1.0 + entry_high_pct / 100.0), 12) if last > 0 else None
    base_unit = safe_float(settings.get("unit_ceiling_pct"), 22.0)
    unit_pct = base_unit * clamp(final / 100.0, 0.15, 1.0) * clamp(conf / 85.0, 0.20, 1.0) * clamp((100.0 - hazard) / 70.0, 0.10, 1.0) * clamp(liquidity / 70.0, 0.20, 1.15)
    if key == "wyckoff_distribution":
        unit_pct = base_unit * clamp(final / 100.0, 0.15, 1.0) * clamp(conf / 85.0, 0.20, 1.0) * clamp(liquidity / 72.0, 0.20, 1.05) * clamp((100.0 - min(hazard, 82.0)) / 65.0, 0.15, 0.95)
    elif key in WYCKOFF_STRATEGY_KEYS:
        unit_pct *= 1.05
    stochastic_mult = clamp(safe_float(row.get("stochastic_position_multiplier"), 0.72), 0.05, 1.18)
    # v6.3 uses stochastic inventory/control risk as the final position-sizing governor.
    unit_pct *= stochastic_mult
    if regime.get("mode") in {"risk_off", "defensive"} and key != "wyckoff_distribution":
        unit_pct *= 0.45
    elif regime.get("mode") == "volatile":
        unit_pct *= 0.62
    rr1 = abs(tp1_pct) / max(stop_pct, 0.01)
    rr2 = abs(tp2_pct) / max(stop_pct, 0.01)
    rr3 = abs(tp3_pct) / max(stop_pct, 0.01)
    return {
        "side": playbook.get("side", "watch"),
        "entry_note": entry_note,
        "entry_window_low_pct": round(entry_low_pct, 2),
        "entry_window_high_pct": round(entry_high_pct, 2),
        "entry_price_low": entry_low,
        "entry_price_high": entry_high,
        "stop_pct": round(stop_pct, 2),
        "stop_price": stop_price,
        "target_1_pct": round(tp1_pct, 2),
        "target_1_price": tp1,
        "target_2_pct": round(tp2_pct, 2),
        "target_2_price": tp2,
        "target_3_pct": round(tp3_pct, 2),
        "target_3_price": tp3,
        "risk_reward_1": round(rr1, 2),
        "risk_reward_2": round(rr2, 2),
        "risk_reward_3": round(rr3, 2),
        "unit_pct": round(clamp(unit_pct, 0.0, base_unit), 2),
        "risk_per_trade_pct": round(safe_float(settings.get("risk_per_trade_pct"), 0.55), 3),
        "position_formula": "equity * risk_per_trade / stop_distance; final governor = HJB inventory risk, entropy, graph spoofing ve liquidity multiplier",
        "stochastic_control": {
            "optimal_bid_distance_bps": round(safe_float(row.get("hjb_optimal_bid_distance_bps"), 0.0), 2),
            "optimal_ask_distance_bps": round(safe_float(row.get("hjb_optimal_ask_distance_bps"), 0.0), 2),
            "reservation_shift_bps": round(safe_float(row.get("hjb_reservation_shift_bps"), 0.0), 2),
            "inventory_risk_score": round(safe_float(row.get("inventory_risk_score"), 50.0), 2),
            "position_multiplier": round(stochastic_mult, 3),
        },
        "wyckoff_plan": wyckoff_plan,
        "invalidation": invalidation_text(row, playbook, settings, stop_pct),
        "confirmations": confirmation_texts(row, playbook),
    }


def invalidation_text(row: Dict[str, Any], playbook: Dict[str, Any], settings: Dict[str, Any], stop_pct: float) -> str:
    key = playbook.get("key")
    if key == "accumulation_spring":
        return "Wyckoff Phase C Spring low altında kapanış, SOS başarısızlığı veya LPS'in range altına sarkması setup'ı iptal eder."
    if key == "wyckoff_accumulation":
        return "5 fazlı accumulation senaryosu; Phase C Spring low kırılır, Phase D SOS geri alınır veya Phase E markup başlamazsa iptal."
    if key == "wyckoff_reaccumulation":
        return "Re-accumulation range alt bandı altında kapanış, SOS sonrası LPS kaybı veya volume dry-up yerine dağıtım hacmi gelirse iptal."
    if key == "wyckoff_distribution":
        return "UT/UTAD high üstünde kapanış, SOW başarısızlığı veya LPSY yerine güçlü SOS oluşursa short bias iptal."
    if key == "breakout_retest":
        return f"Kırılım seviyesi altında 1h kapanış, hazard {settings['max_hazard']:.1f}+ veya yaklaşık %{stop_pct:.1f} stop alanı."
    if key == "trend_pullback":
        return f"EMA/pullback yapısı bozulur, daha düşük dip oluşur veya hazard {settings['max_hazard']:.1f}+ olur."
    if key == "mean_reversion":
        return f"Son dip altı kapanış, toparlanma hacmi sönmesi veya %{stop_pct:.1f} stop alanı."
    if key == "squeeze_breakout":
        return "Bant kırılımı ters yöne döner veya hacim teyidi gelmeden fitil kalırsa kurulum iptal."
    return "Likidite eşiği, strateji skoru veya piyasa rejimi bozulursa işlem açılmaz."


def confirmation_texts(row: Dict[str, Any], playbook: Dict[str, Any]) -> List[str]:
    out = []
    key = playbook.get("key")
    if key == "accumulation_spring":
        out += ["Phase A SC/AR sonrası range tanımlı olmalı", "Phase C Spring false breakdown sonrası range içine geri dönmeli", "Phase D SOS + LPS hacim teyidi gelmeli", "Volume dry-up LPS bölgesinde korunmalı"]
    elif key == "wyckoff_accumulation":
        out += ["Phase A SC/AR ve Phase B ST/TR yapısı tamamlanmalı", "Phase C Spring güçlü toparlanmalı", "Phase D SOS sonrası LPS daha yüksek dip bırakmalı", "Phase E markup için range üstü kalıcılık beklenmeli"]
    elif key == "wyckoff_reaccumulation":
        out += ["Markup sonrası reaction düşük hacimli kalmalı", "Minor Spring veya higher-low range içinde korunmalı", "SOS range üst bandını hacimle test etmeli", "Volume dry-up sonrası ani surge doğrulanmalı"]
    elif key == "wyckoff_distribution":
        out += ["UT/UTAD üst fitil sonrası range içine geri dönüş olmalı", "Feeble rally ve negatif divergence korunmalı", "SOW + LPSY aşağı yönlü teyit vermeli", "Order block resistance üzerinde kapanış olmamalı"]
    elif key == "breakout_retest":
        out += ["Kırılım sonrası retest korunmalı", "Hacim ortalama üstünde kalmalı", "Spread/order book desteklemeli"]
    elif key == "trend_pullback":
        out += ["4h/1h trend uyumu korunmalı", "Pullback panik satışa dönmemeli", "RSI yeniden 50 üstüne dönmeli"]
    elif key == "mean_reversion":
        out += ["Daha yüksek dip oluşmalı", "Satış hacmi normalleşmeli", "BTC/ETH ani zayıflamamalı"]
    elif key == "squeeze_breakout":
        out += ["Bant dışı kapanış beklenmeli", "Hacim genişlemesi gelmeli", "Fake kırılım fitili izlenmeli"]
    else:
        out += ["Strateji skoru eşiği aşmalı", "Likidite kapısı geçilmeli", "Piyasa rejimi izin vermeli"]
    if safe_float(row.get("liquidity_score"), 0.0) >= 55:
        out.append("Likidite skoru 55+ korunuyor")
    return out[:5]


def explainability(row: Dict[str, Any], score: Dict[str, Any], playbook: Dict[str, Any], gate: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:
    positives = []
    negatives = []
    def add_pos(label: str, value: float, threshold: float, note: str) -> None:
        if value >= threshold:
            positives.append({"label": label, "value": round(value, 2), "note": note})
    def add_neg(label: str, value: float, threshold: float, note: str) -> None:
        if value >= threshold:
            negatives.append({"label": label, "value": round(value, 2), "note": note})
    add_pos("Trend", safe_float(row.get("trend_quality"), 0), 58, "trend kalitesi destekli")
    add_pos("Likidite", safe_float(gate.get("liquidity_score"), 0), 55, "işlem kalitesi yeterli")
    add_pos("Expectancy", safe_float(expectancy.get("expectancy_score"), 0), 58, "geçmiş/proxy beklenti pozitif")
    add_pos("Strateji fit", safe_float(playbook.get("fit_score"), 0), 60, playbook.get("name", "playbook"))
    add_pos("Q-prob", safe_float(row.get("q_prob"), 0), 56, "model olasılığı pozitif")
    add_pos("Info edge", safe_float(row.get("information_edge_score"), 0), 52, "entropy/MI sinyali edge destekli")
    add_pos("HJB control", safe_float(row.get("inventory_control_score"), 0), 58, "stochastic inventory riski yönetilebilir")
    add_pos("Hidden regime", safe_float(row.get("latent_regime_score"), 0), 58, str(row.get("hidden_regime_label") or "latent regime"))
    add_pos("Graph flow", safe_float(row.get("order_flow_network_score"), 0), 58, "order-flow network sağlıklı")
    key = str(playbook.get("key") or "")
    if key == "wyckoff_distribution":
        add_pos("UTAD", safe_float(row.get("utad_strength"), 0), 60, "UT/UTAD short bias kanıtı")
        add_pos("SOW", safe_float(row.get("sow_strength"), 0), 58, "Sign of Weakness / LPSY teyidi")
        add_pos("Order Block", safe_float(row.get("order_block_resistance"), 0), 58, "direnç/supply bölgesi baskısı")
    elif key in WYCKOFF_STRATEGY_KEYS:
        add_pos("Spring", safe_float(row.get("spring_strength"), 0), 58, "Phase C Spring kanıtı")
        add_pos("SOS", safe_float(row.get("sos_strength"), 0), 56, "Sign of Strength / LPS teyidi")
        add_pos("Dry-up", safe_float(row.get("volume_dry_up"), 0), 56, "range içinde hacim kuruması")
    add_neg("Hazard", safe_float(row.get("hazard_score"), 0), 66, "pump/downtrend riski")
    add_neg("Spread", safe_float(gate.get("spread_bps"), 0), 80, "emir kalitesi bozulabilir")
    add_neg("Slippage", safe_float(gate.get("expected_slippage_bps_100usdt"), 0), 120, "fiyat kayması yüksek")
    add_neg("Rejim riski", safe_float(regime.get("risk_score"), 0), 72, "market rejimi savunmacı")
    add_neg("Entropy", safe_float(row.get("entropy_penalty"), 0), 32, "bilgi akışı gürültülü / no-edge riski")
    add_neg("Inventory", safe_float(row.get("inventory_risk_score"), 0), 72, "HJB inventory riski yüksek")
    add_neg("Graph spoof", safe_float(row.get("graph_spoofing_risk"), 0), 68, "order book wall/spoofing riski")
    add_neg("Crash posterior", safe_float(row.get("particle_momentum_crash_prob"), 0), 64, "particle regime crash riski")
    if not gate.get("passed"):
        negatives.append({"label": "Liquidity gate", "value": safe_float(gate.get("liquidity_score"), 0), "note": "; ".join(gate.get("reasons", [])[:2])})
    comps = score.get("components") or {}
    return {
        "positive": positives[:8],
        "negative": negatives[:8],
        "score_components": comps,
        "summary": f"{playbook.get('name')} skoru; trend, likidite, HJB inventory control, entropy/MI, graph order-flow, expectancy, Wyckoff kanıtları ve rejim ağırlıklarıyla hesaplandı.",
    }


def decide_status(row: Dict[str, Any], score: Dict[str, Any], confidence: Dict[str, Any], gate: Dict[str, Any], settings: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any]) -> str:
    final = safe_float(score.get("score"), 0.0)
    conf = safe_float(confidence.get("posterior_pct"), 0.0)
    hazard = safe_float(row.get("hazard_score"), 50.0)
    key = str(playbook.get("key") or "")
    if playbook.get("key") == "no_trade" or not gate.get("passed"):
        return "UZAK DUR"
    if safe_float(row.get("stochastic_no_trade_score"), 0.0) >= 78.0 or safe_float(row.get("entropy_penalty"), 0.0) >= 43.0:
        return "UZAK DUR"
    if key != "wyckoff_distribution" and hazard > settings["max_hazard"] + 12.0:
        return "RİSK AZALT"
    ready_label = "SHORT ADAYI" if key == "wyckoff_distribution" else "AL ADAYI"
    if final >= settings["min_score"] + 7.0 and conf >= 58.0 and safe_float(expectancy.get("expectancy_r"), 0.0) > -0.05:
        return ready_label
    if final >= settings["min_score"] - 4.0 and conf >= 48.0:
        return "TEYİT BEKLE"
    if final >= 50.0:
        return "İZLE"
    return "NÖTR"

def build_candidate(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    r = dict(row)
    if "liquidity_score" not in r or safe_float(r.get("liquidity_score"), -1.0) < 0:
        r["liquidity_score"] = infer_liquidity_from_volume(r)
    r = enrich_wyckoff_fields(r)
    r = enrich_advanced_quant_fields(r, regime, settings)
    playbook = infer_playbook(r, regime, settings)
    exp = expectancy_from_row(r, playbook, regime)
    gate = liquidity_gate(r, settings)
    score = final_score(r, playbook, exp, regime, gate)
    conf = bayesian_confidence(r, playbook, exp, regime)
    plan = build_trade_plan(r, score, conf, regime, settings, playbook, exp)
    status = decide_status(r, score, conf, gate, settings, playbook, exp)
    explain = explainability(r, score, playbook, gate, exp, regime)
    alerts = alert_levels(r, status, score, conf, gate, playbook, regime)
    pair = str(r.get("pair") or r.get("currency_pair") or "")
    out = {
        "pair": pair,
        "exchange": normalize_direct_exchange(r.get("exchange") or ("binance_tr" if "binance.tr" in str(r.get("trade_url") or "") else "gateio")),
        "quote_asset": r.get("quote_asset") or (pair.rsplit("_", 1)[-1] if "_" in pair else ""),
        "base": r.get("base") or pair.split("_")[0],
        "base_name": r.get("base_name") or r.get("base") or pair.split("_")[0],
        "trade_url": r.get("trade_url") or default_trade_url(pair, r.get("exchange") or "gateio"),
        "last_price": r.get("last_price"),
        "source_label": r.get("consensus_label") or r.get("category") or r.get("anchor_category") or "",
        "status": status,
        "final_score": score["score"],
        "grade": score_grade(score["score"]),
        "playbook": playbook,
        "trade_plan": plan,
        "confidence": conf,
        "expectancy": exp,
        "liquidity_gate": gate,
        "explainability": explain,
        "alerts": alerts,
        "metrics": {
            "trend_quality": round(safe_float(r.get("trend_quality"), 0), 2),
            "momentum_score": round(safe_float(r.get("momentum_score"), safe_float(r.get("signal_score"), 0)), 2),
            "signal_score": round(safe_float(r.get("signal_score"), 0), 2),
            "breakout_score": round(safe_float(r.get("breakout_score"), 0), 2),
            "bottom_score": round(safe_float(r.get("bottom_score"), 0), 2),
            "squeeze_score": round(safe_float(r.get("squeeze_score"), 0), 2),
            "hazard_score": round(safe_float(r.get("hazard_score"), 0), 2),
            "q_prob": round(safe_float(r.get("q_prob"), 0), 2),
            "resilience_score": round(safe_float(r.get("resilience_score"), 0), 2),
            "stability_score": round(safe_float(r.get("stability_score"), 0), 2),
            "opportunity_score": round(safe_float(r.get("opportunity_score"), safe_float(r.get("research_score"), 0)), 2),
            "liquidity_score": round(safe_float(gate.get("liquidity_score"), 0), 2),
            "atr_pct": round(safe_float(r.get("atr_pct"), 0), 3),
            "hidden_regime_label": r.get("hidden_regime_label"),
            "kalman_eff_price_gap_pct": round(safe_float(r.get("kalman_eff_price_gap_pct"), 0), 3),
            "kalman_trend_score": round(safe_float(r.get("kalman_trend_score"), 0), 2),
            "latent_regime_score": round(safe_float(r.get("latent_regime_score"), 0), 2),
            "hidden_regime_confidence": round(safe_float(r.get("hidden_regime_confidence"), 0), 2),
            "particle_squeeze_prob": round(safe_float(r.get("particle_squeeze_prob"), 0), 2),
            "particle_momentum_crash_prob": round(safe_float(r.get("particle_momentum_crash_prob"), 0), 2),
            "particle_mean_reversion_prob": round(safe_float(r.get("particle_mean_reversion_prob"), 0), 2),
            "particle_momentum_prob": round(safe_float(r.get("particle_momentum_prob"), 0), 2),
            "information_edge_score": round(safe_float(r.get("information_edge_score"), 0), 2),
            "entropy_penalty": round(safe_float(r.get("entropy_penalty"), 0), 2),
            "mutual_info_score": round(safe_float(r.get("mutual_info_score"), 0), 2),
            "transfer_entropy_score": round(safe_float(r.get("transfer_entropy_score"), 0), 2),
            "return_entropy_score": round(safe_float(r.get("return_entropy_score"), 0), 2),
            "orderflow_entropy_score": round(safe_float(r.get("orderflow_entropy_score"), 0), 2),
            "inventory_risk_score": round(safe_float(r.get("inventory_risk_score"), 0), 2),
            "inventory_control_score": round(safe_float(r.get("inventory_control_score"), 0), 2),
            "optimal_execution_score": round(safe_float(r.get("optimal_execution_score"), 0), 2),
            "stochastic_no_trade_score": round(safe_float(r.get("stochastic_no_trade_score"), 0), 2),
            "stochastic_position_multiplier": round(safe_float(r.get("stochastic_position_multiplier"), 0), 3),
            "hjb_optimal_bid_distance_bps": round(safe_float(r.get("hjb_optimal_bid_distance_bps"), 0), 2),
            "hjb_optimal_ask_distance_bps": round(safe_float(r.get("hjb_optimal_ask_distance_bps"), 0), 2),
            "hjb_reservation_shift_bps": round(safe_float(r.get("hjb_reservation_shift_bps"), 0), 2),
            "graph_liquidity_score": round(safe_float(r.get("graph_liquidity_score"), 0), 2),
            "graph_spoofing_risk": round(safe_float(r.get("graph_spoofing_risk"), 0), 2),
            "hidden_liquidity_score": round(safe_float(r.get("hidden_liquidity_score"), 0), 2),
            "order_flow_network_score": round(safe_float(r.get("order_flow_network_score"), 0), 2),
            "graph_pressure_score": round(safe_float(r.get("graph_pressure_score"), 0), 2),
            "gp_edge_score": round(safe_float(r.get("gp_edge_score"), 0), 2),
            "mean_field_pressure_score": round(safe_float(r.get("mean_field_pressure_score"), 0), 2),
            "current_wyckoff_phase": r.get("current_wyckoff_phase"),
            "spring_strength": round(safe_float(r.get("spring_strength"), 0), 2),
            "selling_climax_score": round(safe_float(r.get("selling_climax_score"), 0), 2),
            "sos_strength": round(safe_float(r.get("sos_strength"), 0), 2),
            "volume_dry_up": round(safe_float(r.get("volume_dry_up"), 0), 2),
            "higher_low_formation": round(safe_float(r.get("higher_low_formation"), 0), 2),
            "range_width_score": round(safe_float(r.get("range_width_score"), 0), 2),
            "reacc_strength": round(safe_float(r.get("reacc_strength"), 0), 2),
            "spring_confirmation": round(safe_float(r.get("spring_confirmation"), 0), 2),
            "utad_strength": round(safe_float(r.get("utad_strength"), 0), 2),
            "feeble_rally_score": round(safe_float(r.get("feeble_rally_score"), 0), 2),
            "negative_divergence": round(safe_float(r.get("negative_divergence"), 0), 2),
            "volume_profile_poc_distance": round(safe_float(r.get("volume_profile_poc_distance"), 0), 2),
            "volume_profile_poc_distance_pct": round(safe_float(r.get("volume_profile_poc_distance_pct"), 0), 3),
            "order_block_resistance": round(safe_float(r.get("order_block_resistance"), 0), 2),
            "sow_strength": round(safe_float(r.get("sow_strength"), 0), 2),
            "accumulation_spring_score": round(safe_float(r.get("accumulation_spring_score"), 0), 2),
            "wyckoff_accumulation_score": round(safe_float(r.get("wyckoff_accumulation_score"), 0), 2),
            "wyckoff_distribution_score": round(safe_float(r.get("wyckoff_distribution_score"), 0), 2),
            "wyckoff_strength_score": round(safe_float(r.get("wyckoff_strength_score"), 0), 2),
            "spring_detected": bool(r.get("spring_detected")),
            "sos_detected": bool(r.get("sos_detected")),
            "utad_detected": bool(r.get("utad_detected")),
            "sow_detected": bool(r.get("sow_detected")),
            "wyckoff_events": list(r.get("wyckoff_events") or [])[:6],
        },
        "advanced_quant": {
            "hjb": {"bid_distance_bps": round(safe_float(r.get("hjb_optimal_bid_distance_bps"), 0), 2), "ask_distance_bps": round(safe_float(r.get("hjb_optimal_ask_distance_bps"), 0), 2), "inventory_risk": round(safe_float(r.get("inventory_risk_score"), 0), 2)},
            "hidden_regime": {"label": r.get("hidden_regime_label"), "score": round(safe_float(r.get("latent_regime_score"), 0), 2), "crash_prob": round(safe_float(r.get("particle_momentum_crash_prob"), 0), 2)},
            "information_theory": {"edge": round(safe_float(r.get("information_edge_score"), 0), 2), "mutual_info": round(safe_float(r.get("mutual_info_score"), 0), 2), "entropy_penalty": round(safe_float(r.get("entropy_penalty"), 0), 2)},
            "graph_order_flow": {"network_score": round(safe_float(r.get("order_flow_network_score"), 0), 2), "spoofing_risk": round(safe_float(r.get("graph_spoofing_risk"), 0), 2), "pressure": round(safe_float(r.get("graph_pressure_score"), 0), 2)},
        },
        "raw_rank": r.get("rank"),
        "tags": list(r.get("thesis_tags") or [])[:5],
        "no_trade_reasons": no_trade_reasons(r, gate, playbook, regime, settings),
    }
    return out


def infer_liquidity_from_volume(row: Dict[str, Any]) -> float:
    qv = safe_float(row.get("quote_volume_24h"), 0.0)
    if qv <= 0:
        return 45.0
    return clamp(25.0 + 22.0 * math.log10(max(qv, 1.0) / 100_000.0 + 1.0), 0, 92)


def score_grade(score: float) -> str:
    score = safe_float(score)
    if score >= 86:
        return "A+"
    if score >= 78:
        return "A"
    if score >= 70:
        return "B+"
    if score >= 62:
        return "B"
    if score >= 52:
        return "C"
    return "D"


def no_trade_reasons(row: Dict[str, Any], gate: Dict[str, Any], playbook: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> List[str]:
    reasons = []
    hazard = safe_float(row.get("hazard_score"), 0.0)
    if playbook.get("key") == "no_trade":
        reasons.append("Strateji playbook'u no-trade olarak sınıflandırdı")
    if not gate.get("passed"):
        reasons.extend(gate.get("reasons", [])[:3])
    if hazard > settings["max_hazard"] and playbook.get("key") != "wyckoff_distribution":
        reasons.append(f"Hazard {hazard:.1f} > eşik {settings['max_hazard']:.1f}")
    if safe_float(regime.get("risk_score"), 0.0) > 75:
        reasons.append("Piyasa rejimi risk-off")
    if safe_float(row.get("lowcap_flag"), 0.0):
        reasons.append("Düşük likidite/düşük piyasa değeri listesinde")
    if safe_float(row.get("entropy_penalty"), 0.0) >= 32:
        reasons.append("Entropy/MI no-edge riski yüksek")
    if safe_float(row.get("stochastic_no_trade_score"), 0.0) >= 70:
        reasons.append("Stochastic HJB inventory guard aktif")
    if safe_float(row.get("graph_spoofing_risk"), 0.0) >= 68:
        reasons.append("Graph order-flow spoofing/wall riski")
    if safe_float(row.get("particle_momentum_crash_prob"), 0.0) >= 64 and playbook.get("key") != "wyckoff_distribution":
        reasons.append("Particle filter crash-regime posterior yüksek")
    return reasons[:8]


def alert_levels(row: Dict[str, Any], status: str, score: Dict[str, Any], confidence: Dict[str, Any], gate: Dict[str, Any], playbook: Dict[str, Any], regime: Dict[str, Any]) -> List[Dict[str, Any]]:
    pair = row.get("pair") or ""
    alerts = []
    final = safe_float(score.get("score"), 0.0)
    conf = safe_float(confidence.get("posterior_pct"), 0.0)
    if final >= 55:
        alerts.append({"level": 1, "type": "watch", "pair": pair, "message": "Watchlist'e girdi", "severity": "info"})
    if status in {"TEYİT BEKLE", "AL ADAYI", "SHORT ADAYI"}:
        alerts.append({"level": 2, "type": "setup", "pair": pair, "message": f"{playbook.get('name')} kurulumu oluşuyor", "severity": "info"})
    if status in {"AL ADAYI", "SHORT ADAYI"} and conf >= 58 and gate.get("passed"):
        msg = "Short bias için UTAD/SOW teyidi takip edilebilir" if playbook.get("key") == "wyckoff_distribution" else "Giriş bölgesi için teyit takip edilebilir"
        alerts.append({"level": 3, "type": "trigger", "pair": pair, "message": msg, "severity": "positive"})
    if status in {"UZAK DUR", "RİSK AZALT"} or safe_float(row.get("hazard_score"), 0) >= 75:
        alerts.append({"level": 4, "type": "risk", "pair": pair, "message": "Risk filtresi aktif", "severity": "warning"})
    if safe_float(regime.get("risk_score"), 0.0) >= 78:
        alerts.append({"level": 5, "type": "system", "pair": pair, "message": "Piyasa geneli risk-off; pozisyon boyutu kısılmalı", "severity": "danger"})
    return alerts[:4]


def bucket_candidates(candidates: List[Dict[str, Any]], limit: int = 18) -> Dict[str, List[Dict[str, Any]]]:
    buckets = {"ready": [], "watch": [], "avoid": [], "risk": []}
    for c in candidates:
        status = str(c.get("status") or "")
        if status in {"AL ADAYI", "SHORT ADAYI"}:
            buckets["ready"].append(c)
        elif status in {"TEYİT BEKLE", "İZLE", "NÖTR"}:
            buckets["watch"].append(c)
        elif status == "RİSK AZALT":
            buckets["risk"].append(c)
        else:
            buckets["avoid"].append(c)
    buckets["ready"].sort(key=lambda c: (-safe_float(c.get("final_score")), -safe_float((c.get("confidence") or {}).get("posterior_pct"))))
    buckets["watch"].sort(key=lambda c: (-safe_float(c.get("final_score")), -safe_float((c.get("confidence") or {}).get("posterior_pct"))))
    buckets["risk"].sort(key=lambda c: (-safe_float((c.get("metrics") or {}).get("hazard_score")), safe_float(c.get("final_score"))))
    buckets["avoid"].sort(key=lambda c: (-len(c.get("no_trade_reasons") or []), -safe_float((c.get("metrics") or {}).get("hazard_score"))))
    return {k: v[:limit] for k, v in buckets.items()}


def scanner_funnel(summary: Dict[str, Any], candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = safe_int(summary.get("universe_count"), safe_int(summary.get("eligible_pairs"), safe_int(summary.get("consensus_count"), len(candidates))))
    consensus_count = safe_int(summary.get("consensus_count"), len(candidates))
    deep_count = len(candidates)
    ready = len([c for c in candidates if c.get("status") in {"AL ADAYI", "SHORT ADAYI"}])
    watch = len([c for c in candidates if c.get("status") in {"TEYİT BEKLE", "İZLE"}])
    avoid = len([c for c in candidates if c.get("status") == "UZAK DUR"])
    return {
        "universe": total,
        "fast_scan_passed": max(consensus_count, deep_count),
        "deep_scan_analyzed": deep_count,
        "strategy_assigned": len([c for c in candidates if c.get("playbook")]),
        "ready": ready,
        "watch": watch,
        "avoid": avoid,
        "conversion_pct": round(100.0 * ready / max(1, total), 2),
    }


def build_risk_engine(candidates: List[Dict[str, Any]], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    ready = [c for c in candidates if c.get("status") in {"AL ADAYI", "SHORT ADAYI"}]
    total_unit = sum(safe_float((c.get("trade_plan") or {}).get("unit_pct"), 0.0) for c in ready)
    max_unit = max([safe_float((c.get("trade_plan") or {}).get("unit_pct"), 0.0) for c in ready] or [0.0])
    heat_limit = settings["unit_ceiling_pct"] * (1.2 if settings["key"] == "aggressive" else 0.9 if settings["key"] == "conservative" else 1.0)
    if regime.get("mode") in {"risk_off", "defensive"}:
        posture = "Savunmacı: yeni işlem sayısı ve birim düşürülmeli"
        heat_limit *= 0.45
    elif regime.get("mode") == "volatile":
        posture = "Volatil: stop geniş, pozisyon küçük"
        heat_limit *= 0.65
    else:
        posture = "Normal: planlı paper/test takip"
    adv_no_trade = len([c for c in candidates if safe_float((c.get("metrics") or {}).get("stochastic_no_trade_score"), 0.0) >= 70 or safe_float((c.get("metrics") or {}).get("entropy_penalty"), 0.0) >= 34])
    avg_inventory_risk = round(float(np.mean([safe_float((c.get("metrics") or {}).get("inventory_risk_score"), 50.0) for c in candidates])), 2) if candidates else 0.0
    return {
        "default_mode": "paper",
        "live_trade_locked": True,
        "daily_loss_limit_pct": settings.get("daily_loss_limit_pct"),
        "risk_per_trade_pct": settings.get("risk_per_trade_pct"),
        "max_order_quote_usdt_default": safe_float(os.environ.get("COLAB_MAX_ORDER_QUOTE_USDT"), 15.0),
        "portfolio_heat_pct": round(total_unit, 2),
        "portfolio_heat_limit_pct": round(heat_limit, 2),
        "max_single_unit_pct": round(max_unit, 2),
        "advanced_no_trade_count": adv_no_trade,
        "avg_inventory_risk_score": avg_inventory_risk,
        "posture": posture,
        "kill_switches": [
            "Günlük zarar limiti aşılırsa yeni setup kapalı",
            "Likidite kapısı geçmeyen aday emir üretemez",
            "Ardışık zarar sonrası cooldown",
            "Cloudflare/Colab runtime kapanırsa link ve canlı izleme geçersiz olur",
        ],
    }


def build_kpis(candidates: List[Dict[str, Any]], funnel: Dict[str, Any]) -> Dict[str, Any]:
    exp_values = [safe_float((c.get("expectancy") or {}).get("expectancy_r"), 0.0) for c in candidates]
    conf_values = [safe_float((c.get("confidence") or {}).get("posterior_pct"), 0.0) for c in candidates]
    false_breakout = [safe_float((c.get("metrics") or {}).get("hazard_score"), 0.0) for c in candidates if str((c.get("playbook") or {}).get("key")) == "breakout_retest"]
    entropy_values = [safe_float((c.get("metrics") or {}).get("entropy_penalty"), 0.0) for c in candidates]
    info_values = [safe_float((c.get("metrics") or {}).get("information_edge_score"), 45.0) for c in candidates]
    inventory_values = [safe_float((c.get("metrics") or {}).get("inventory_risk_score"), 50.0) for c in candidates]
    return {
        "candidate_count": len(candidates),
        "median_expectancy_r": round(float(np.median(exp_values)), 3) if exp_values else 0.0,
        "avg_confidence_pct": round(float(np.mean(conf_values)), 2) if conf_values else 0.0,
        "false_breakout_risk_avg": round(float(np.mean(false_breakout)), 2) if false_breakout else 0.0,
        "avg_information_edge": round(float(np.mean(info_values)), 2) if info_values else 0.0,
        "avg_entropy_penalty": round(float(np.mean(entropy_values)), 2) if entropy_values else 0.0,
        "avg_inventory_risk": round(float(np.mean(inventory_values)), 2) if inventory_values else 0.0,
        "ready_ratio_pct": funnel.get("conversion_pct", 0.0),
        "quality_note": "KPI'lar scanner çıktısından ve hızlı expectancy modelinden hesaplandı.",
    }



def build_wyckoff_intelligence(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    strategy_keys = {
        "accumulation_spring": "Accumulation Spring",
        "wyckoff_reaccumulation": "Reaccumulation",
        "wyckoff_distribution": "Distribution / Short Bias",
        "wyckoff_accumulation": "Full Accumulation",
    }
    phase_counts: Dict[str, int] = {}
    strategy_rows = {k: {"name": v, "count": 0, "avg_strength": 0.0, "ready_count": 0} for k, v in strategy_keys.items()}
    strength_values: List[float] = []
    poc_values: List[float] = []
    ob_values: List[float] = []
    spring_count = sos_count = utad_count = sow_count = 0
    top: List[Dict[str, Any]] = []
    for c in candidates:
        metrics = c.get("metrics") or {}
        playbook = c.get("playbook") or {}
        phase = str(metrics.get("current_wyckoff_phase") or "Unknown")
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
        spring_count += int(bool(metrics.get("spring_detected")))
        sos_count += int(bool(metrics.get("sos_detected")))
        utad_count += int(bool(metrics.get("utad_detected")))
        sow_count += int(bool(metrics.get("sow_detected")))
        strength = safe_float(metrics.get("wyckoff_strength_score"), max(safe_float(metrics.get("accumulation_spring_score"), 0), safe_float(metrics.get("wyckoff_distribution_score"), 0)))
        strength_values.append(strength)
        poc_values.append(abs(safe_float(metrics.get("volume_profile_poc_distance_pct"), 0.0)))
        ob_values.append(safe_float(metrics.get("order_block_resistance"), 0.0))
        key = str(playbook.get("key") or "")
        if key in strategy_rows:
            strategy_rows[key]["count"] += 1
            strategy_rows[key].setdefault("_strength", []).append(strength)
            if c.get("status") in {"AL ADAYI", "SHORT ADAYI"}:
                strategy_rows[key]["ready_count"] += 1
        if strength >= 58 or key in strategy_rows:
            top.append({
                "pair": c.get("pair"),
                "status": c.get("status"),
                "playbook": playbook.get("name"),
                "phase": phase,
                "strength": round(strength, 2),
                "spring": metrics.get("spring_strength"),
                "sos": metrics.get("sos_strength"),
                "utad": metrics.get("utad_strength"),
                "sow": metrics.get("sow_strength"),
            })
    for row in strategy_rows.values():
        vals = row.pop("_strength", []) if "_strength" in row else []
        row["avg_strength"] = round(float(np.mean(vals)), 2) if vals else 0.0
    current_phase = max(phase_counts.items(), key=lambda kv: kv[1])[0] if phase_counts else "Wyckoff veri bekleniyor"
    top.sort(key=lambda x: -safe_float(x.get("strength"), 0.0))
    return {
        "title": "Wyckoff Intelligence",
        "current_phase": current_phase,
        "strength_score": round(float(np.mean(strength_values)), 2) if strength_values else 0.0,
        "phase_counts": phase_counts,
        "strategies": strategy_rows,
        "events": {
            "spring_detected": spring_count,
            "sos_detected": sos_count,
            "utad_detected": utad_count,
            "sow_detected": sow_count,
        },
        "volume_profile": {
            "avg_abs_poc_distance_pct": round(float(np.mean(poc_values)), 3) if poc_values else 0.0,
            "summary": "POC uzaklığı, mevcut fiyatın hacim ağırlıklı işlem bölgesinden ne kadar ayrıştığını gösterir.",
        },
        "order_block": {
            "avg_resistance_score": round(float(np.mean(ob_values)), 2) if ob_values else 0.0,
            "summary": "Order block resistance skoru, üst range/supply bölgesinden gelen potansiyel baskıyı özetler.",
        },
        "top_wyckoff_candidates": top[:10],
    }


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    portfolio = portfolio or {}
    metrics = [c.get("metrics") or {} for c in candidates]
    def avg(key: str, default: float = 0.0) -> float:
        vals = [safe_float(m.get(key), default) for m in metrics]
        return round(float(np.mean(vals)), 2) if vals else 0.0
    regime_counts: Dict[str, int] = {}
    for m in metrics:
        label = str(m.get("hidden_regime_label") or "latent-neutral")
        regime_counts[label] = regime_counts.get(label, 0) + 1
    top_hjb = sorted(candidates, key=lambda c: safe_float((c.get("metrics") or {}).get("inventory_control_score"), 0.0), reverse=True)[:8]
    top_info = sorted(candidates, key=lambda c: safe_float((c.get("metrics") or {}).get("information_edge_score"), 0.0), reverse=True)[:8]
    high_entropy = [c.get("pair") for c in candidates if safe_float((c.get("metrics") or {}).get("entropy_penalty"), 0.0) >= 34]
    spoofing = [c.get("pair") for c in candidates if safe_float((c.get("metrics") or {}).get("graph_spoofing_risk"), 0.0) >= 68]
    return {
        "title": "Advanced Quant Intelligence",
        "hjb_market_making": {
            "avg_inventory_risk": avg("inventory_risk_score", 50.0),
            "avg_inventory_control": avg("inventory_control_score", 50.0),
            "avg_bid_distance_bps": avg("hjb_optimal_bid_distance_bps", 0.0),
            "avg_ask_distance_bps": avg("hjb_optimal_ask_distance_bps", 0.0),
            "top_control_pairs": [{"pair": c.get("pair"), "score": (c.get("metrics") or {}).get("inventory_control_score")} for c in top_hjb],
        },
        "hidden_regime": {
            "current_distribution": regime_counts,
            "avg_latent_score": avg("latent_regime_score", 50.0),
            "avg_crash_prob": avg("particle_momentum_crash_prob", 18.0),
            "avg_squeeze_prob": avg("particle_squeeze_prob", 33.0),
        },
        "information_theory": {
            "avg_information_edge": avg("information_edge_score", 45.0),
            "avg_mutual_info": avg("mutual_info_score", 35.0),
            "avg_transfer_entropy": avg("transfer_entropy_score", 35.0),
            "avg_entropy_penalty": avg("entropy_penalty", 12.0),
            "high_entropy_pairs": high_entropy[:12],
            "top_info_pairs": [{"pair": c.get("pair"), "edge": (c.get("metrics") or {}).get("information_edge_score")} for c in top_info],
        },
        "order_flow_graph": {
            "avg_network_score": avg("order_flow_network_score", 50.0),
            "avg_spoofing_risk": avg("graph_spoofing_risk", 25.0),
            "avg_hidden_liquidity": avg("hidden_liquidity_score", 45.0),
            "mean_field_pressure": avg("mean_field_pressure_score", 50.0),
            "spoofing_watch_pairs": spoofing[:12],
        },
        "quantum_portfolio": portfolio,
        "note": "v6.3: HJB stochastic control, Kalman/particle regimes, entropy/MI, graph order-flow ve QUBO optimizer birlikte kullanılır.",
    }

def build_quant_terminal(summary: Optional[Dict[str, Any]] = None, health: Optional[Dict[str, Any]] = None, risk_profile: str = "balanced", min_score: Optional[float] = None, max_hazard: Optional[float] = None, min_liquidity: Optional[float] = None, limit: int = 18, **_ignored: Any) -> Dict[str, Any]:
    summary = summary or {}
    health = health or {}
    settings = profile_settings(risk_profile, min_score, max_hazard, min_liquidity)
    regime = market_regime_from_context(summary, health)
    rows = extract_rows(summary)
    candidates = [build_candidate(row, regime, settings) for row in rows]
    mean_field = BayesianMeanFieldOrderFlowModel.apply(candidates)
    optimizer = QuantumInspiredPortfolioOptimizer(max_assets=limit, risk_aversion=0.86 if settings["key"] == "conservative" else 0.58 if settings["key"] == "aggressive" else 0.72)
    portfolio = optimizer.optimize(candidates, settings)
    selected = set(portfolio.get("selected_pairs") or [])
    weights = portfolio.get("weights") or {}
    for c in candidates:
        pair = str(c.get("pair") or "")
        m = c.get("metrics") or {}
        c["portfolio_optimizer"] = {"selected": pair in selected, "weight_pct": weights.get(pair, 0.0), "method": portfolio.get("method")}
        c["mean_field"] = {"gp_edge_score": m.get("gp_edge_score"), "pressure_score": m.get("mean_field_pressure_score")}
    candidates.sort(key=lambda c: (0 if str(c.get("pair") or "") in selected else 1, -safe_float(c.get("final_score")), safe_float((c.get("metrics") or {}).get("hazard_score"))))
    effective_limit = int(clamp(safe_float(portfolio.get("recommended_portal_limit"), limit), 8, max(limit, 42)))
    buckets = bucket_candidates(candidates, limit=effective_limit)
    funnel = scanner_funnel(summary, candidates)
    risk = build_risk_engine(candidates, regime, settings)
    alerts = collect_alerts(candidates, health)
    playbooks = summarize_playbooks(candidates)
    kpis = build_kpis(candidates, funnel)
    data_quality = terminal_data_quality(summary, health, candidates)
    wyckoff_intelligence = build_wyckoff_intelligence(candidates)
    advanced_quant_intelligence = build_advanced_quant_intelligence(candidates, portfolio)
    return {
        "ok": True,
        "version": VERSION,
        "generated_at": utc_now_iso(),
        "source": "scanner_summary",
        "settings": settings,
        "regime": regime,
        "funnel": funnel,
        "candidates": buckets,
        "all_candidates_count": len(candidates),
        "top_candidates": candidates[:limit],
        "alerts": alerts,
        "playbooks": playbooks,
        "risk_engine": risk,
        "kpis": kpis,
        "data_quality": data_quality,
        "wyckoff_intelligence": wyckoff_intelligence,
        "advanced_quant_intelligence": advanced_quant_intelligence,
        "portfolio_optimizer": portfolio,
        "mean_field_model": mean_field,
        "effective_portal_limit": effective_limit,
        "watchlist_plan": build_watchlist_plan(candidates[: min(30, len(candidates))]),
        "paper_ledger": read_paper_ledger_summary(),
    }


def collect_alerts(candidates: List[Dict[str, Any]], health: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for c in candidates:
        out.extend(c.get("alerts") or [])
    if not candidates:
        out.append({"level": 5, "type": "system", "pair": "SYSTEM", "message": "Scanner verisi bekleniyor; full scan başlatılabilir", "severity": "warning"})
    if safe_float(health.get("data_age_sec"), 0.0) > 900:
        out.append({"level": 5, "type": "system", "pair": "SYSTEM", "message": "Scanner verisi eski; yeni tarama önerilir", "severity": "warning"})
    out.sort(key=lambda a: (-safe_int(a.get("level"), 0), str(a.get("pair"))))
    return out[:18]


def summarize_playbooks(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        name = str((c.get("playbook") or {}).get("name") or "Bilinmiyor")
        grouped.setdefault(name, []).append(c)
    rows = []
    for name, items in grouped.items():
        rows.append({
            "name": name,
            "count": len(items),
            "avg_score": round(float(np.mean([safe_float(i.get("final_score"), 0) for i in items])), 2),
            "avg_expectancy_r": round(float(np.mean([safe_float((i.get("expectancy") or {}).get("expectancy_r"), 0) for i in items])), 3),
            "ready_count": len([i for i in items if i.get("status") in {"AL ADAYI", "SHORT ADAYI"}]),
        })
    rows.sort(key=lambda x: (-safe_int(x.get("ready_count"), 0), -safe_float(x.get("avg_score"), 0)))
    return {"summary": rows, "best": rows[:3]}


def terminal_data_quality(summary: Dict[str, Any], health: Dict[str, Any], candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    ready = bool(summary.get("consensus") or candidates)
    age = health.get("data_age_sec")
    flags = [
        _quality_flag("scanner_ready", ready, "consensus mevcut" if ready else "tarama bekleniyor"),
        _quality_flag("data_age", safe_float(age, 0.0) <= 900 if age is not None else True, f"age={age}"),
        _quality_flag("candidate_enrichment", bool(candidates) or not ready, "v6 enrichment tamam"),
    ]
    score = round(100.0 * sum(1 for f in flags if f["ok"]) / len(flags), 2)
    return {"score": score, "flags": flags, "ok": score >= 66.0}


def build_watchlist_plan(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    pairs = [c.get("pair") for c in candidates if c.get("pair") and c.get("status") in {"AL ADAYI", "SHORT ADAYI", "TEYİT BEKLE", "İZLE"}]
    pairs = list(dict.fromkeys(pairs))[:40]
    exchanges = {normalize_direct_exchange(c.get("exchange")) for c in candidates if c.get("exchange")}
    exchange = "binance_tr" if exchanges == {"binance_tr"} else "gateio"
    if exchange == "binance_tr":
        return {
            "mode": "REST+WebSocket-ready",
            "exchange": "binance_tr",
            "pairs": pairs,
            "rest_refresh_seconds": 180,
            "websocket_base": "wss://stream-cloud.binance.tr/ws",
            "channels": ["<symbol>@miniTicker", "<symbol>@depth", "<symbol>@trade"],
            "note": "Binance TR public REST izleme anahtarsızdır; WebSocket kanalları watchlist için hazırlandı.",
        }
    return {
        "mode": "REST+WebSocket-ready",
        "exchange": "gateio",
        "pairs": pairs,
        "rest_refresh_seconds": 180,
        "websocket_base": "wss://api.gateio.ws/ws/v4/",
        "channels": ["spot.book_ticker", "spot.order_book_update", "spot.trades"],
        "note": "Colab'da varsayılan izleme REST heartbeat; WebSocket kanalları watchlist için hazırlandı.",
    }


def run_direct_quant_scan(
    max_pairs: int = 60,
    deep_limit: int = 18,
    min_quote_volume: float = 150_000.0,
    risk_profile: str = "balanced",
    min_score: Optional[float] = None,
    max_hazard: Optional[float] = None,
    min_liquidity: Optional[float] = None,
    intervals: Sequence[str] = ("1h",),
    candle_limit: int = 180,
    include_orderbook: bool = True,
    workers: int = 6,
    exchange: str = "gateio",
    quote_assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    started = time.time()
    exchange_id = normalize_direct_exchange(exchange)
    quote_assets_norm = normalize_quote_assets(quote_assets, exchange_id)
    settings = profile_settings(risk_profile, min_score, max_hazard, min_liquidity)
    timeout_env = "ASTROGATE_BINANCE_TR_TIMEOUT" if exchange_id == "binance_tr" else "ASTROGATE_GATE_TIMEOUT"
    client = make_public_client(exchange_id, timeout=safe_int(os.environ.get(timeout_env), 8 if exchange_id == "binance_tr" else 15))
    scan_warnings: List[str] = []
    try:
        if exchange_id == "binance_tr":
            ticker_probe_limit = min(max(int(max_pairs) * 2, int(max_pairs) + 20), 120)
            tickers = client.fetch_tickers(quote_assets=quote_assets_norm, max_symbols=ticker_probe_limit, workers=int(min(max(1, int(workers)), 6)))
        else:
            tickers = client.fetch_tickers()
    except Exception as exc:
        tickers = []
        scan_warnings.append(f"ticker_fetch_failed: {str(exc)[:240]}")
    if exchange_id == "binance_tr" and not tickers:
        reason = getattr(client, "last_market_data_error", "") or getattr(client, "last_symbol_error", "") or "Binance TR public market-data yanıtı boş döndü"
        scan_warnings.append(f"no_binance_tr_tickers: {str(reason)[:240]}")
    try:
        meta = normalize_pair_meta(client.fetch_currency_pairs())
    except Exception as exc:
        meta = normalize_pair_meta(make_binance_tr_fallback_symbols(quote_assets_norm)) if exchange_id == "binance_tr" else {}
        scan_warnings.append(f"symbol_fetch_failed: {str(exc)[:240]}")
    try:
        lowcap = client.fetch_lowcap_tokens()
    except Exception as exc:
        lowcap = []
        scan_warnings.append(f"lowcap_fetch_failed: {str(exc)[:240]}")
    universe = build_universe(tickers, meta, lowcap, min_quote_volume=min_quote_volume, limit=max_pairs, quote_assets=quote_assets_norm)
    stage1_count = len(universe)
    rows: List[Dict[str, Any]] = []

    def fetch_features(item: Dict[str, Any]) -> Dict[str, Any]:
        pair = item["pair"]
        merged = dict(item)
        features_by_tf = []
        quality_flags = []
        for interval in intervals:
            df = client.fetch_candles(pair, interval=interval, limit=candle_limit)
            quality_flags.append(data_quality_report(df).get("score", 0.0))
            feat = compute_candle_features(df)
            feat["timeframe"] = interval
            features_by_tf.append(feat)
        if not features_by_tf:
            return merged
        # Weighted average, longer interval has slightly more weight if present.
        weights = []
        for feat in features_by_tf:
            tf = str(feat.get("timeframe"))
            weights.append({"15m": 0.8, "1h": 1.0, "4h": 1.2, "1d": 1.25}.get(tf, 1.0))
        total_w = sum(weights) or 1.0
        numeric_keys = [
            "trend_quality", "momentum_score", "signal_score", "breakout_score", "bottom_score", "squeeze_score",
            "hazard_score", "pump_risk", "downtrend_risk", "stability_score", "resilience_score", "q_prob",
            "opportunity_score", "atr_pct", "bb_width_pct", "volatility_regime", "consolidation_score", "rsi", "adx",
            "ret_1_pct", "ret_4_pct", "ret_12_pct", "ret_24_pct", "volume_ratio",
            *WYCKOFF_NUMERIC_KEYS,
            *ADVANCED_NUMERIC_KEYS,
        ]
        for key in numeric_keys:
            merged[key] = round(sum(safe_float(f.get(key), 0.0) * w for f, w in zip(features_by_tf, weights)) / total_w, 3)
        last_feat = features_by_tf[-1]
        merged["backtest"] = last_feat.get("backtest") or {}
        merged["current_wyckoff_phase"] = last_feat.get("current_wyckoff_phase", "Wyckoff Neutral / Watch")
        merged["wyckoff_events"] = list(last_feat.get("wyckoff_events") or [])[:6]
        merged["spring_detected"] = bool(last_feat.get("spring_detected"))
        merged["sos_detected"] = bool(last_feat.get("sos_detected"))
        merged["utad_detected"] = bool(last_feat.get("utad_detected"))
        merged["sow_detected"] = bool(last_feat.get("sow_detected"))
        harmony = multi_timeframe_harmony_from_features(features_by_tf)
        merged.update(harmony.get("flat", {}))
        merged["timeframe_harmony"] = harmony
        merged["strategy_mtf_scores"] = harmony.get("strategy_scores", {})
        merged["data_quality"] = {"score": round(sum(quality_flags) / max(1, len(quality_flags)), 2), "timeframes": list(intervals), "mtf_harmony_score": merged.get("mtf_harmony_score"), "mtf_confluence_count": merged.get("mtf_confluence_count")}
        merged["research_score"] = merged["opportunity_score"]
        merged["consensus_score"] = merged["opportunity_score"]
        merged["consensus_label"] = label_from_features(merged)
        return merged

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futures = {ex.submit(fetch_features, item): item for item in universe}
        for fut in as_completed(futures):
            try:
                row = fut.result()
                if safe_float(row.get("opportunity_score"), 0.0) > 0:
                    rows.append(row)
            except Exception as exc:
                item = futures[fut]
                rows.append({**item, "error": str(exc), "hazard_score": 100.0, "liquidity_score": infer_liquidity_from_volume(item), "consensus_label": "VERİ HATASI", "research_score": 0.0})
    # Stage 2: fast technical ranking.
    rows.sort(key=lambda r: (-safe_float(r.get("opportunity_score"), 0.0), safe_float(r.get("hazard_score"), 100.0), -safe_float(r.get("quote_volume_24h"), 0.0)))
    deep_rows = rows[: max(1, int(deep_limit))]
    if include_orderbook:
        for row in deep_rows:
            try:
                book = client.fetch_order_book(str(row.get("pair")), limit=50)
                candle_information_edge = safe_float(row.get("information_edge_score"), 45.0)
                candle_entropy_penalty = safe_float(row.get("entropy_penalty"), 12.0)
                row.update(parse_orderbook_metrics(book, safe_float(row.get("last_price"), 0.0)))
                if "book_information_edge_score" in row:
                    row["information_edge_score"] = round(clamp(0.62 * candle_information_edge + 0.38 * safe_float(row.get("book_information_edge_score"), 45.0), 0, 100), 2)
                    row["entropy_penalty"] = round(clamp(max(candle_entropy_penalty, safe_float(row.get("book_entropy_penalty"), 12.0)), 0, 55), 2)
                # Combine candle and book liquidity.
                book_liq = safe_float(row.get("liquidity_score"), infer_liquidity_from_volume(row))
                volume_liq = infer_liquidity_from_volume(row)
                row["liquidity_score"] = round(clamp(0.58 * book_liq + 0.42 * volume_liq, 0, 100), 2)
            except Exception as exc:
                row["orderbook_error"] = str(exc)[:200]
                row["liquidity_score"] = infer_liquidity_from_volume(row)
    # Stage 2b: Net Positioning Intelligence (NPI) is collected only for deep rows
    # to avoid overloading Colab/public endpoints. Non-deep rows receive a spot-flow proxy later.
    npi_limit = int(clamp(safe_float(os.environ.get("ASTROGATE_NPI_DEEP_LIMIT", min(len(deep_rows), 12)), min(len(deep_rows), 12)), 0, max(0, len(deep_rows))))
    for row in deep_rows[:npi_limit]:
        try:
            if "attach_positioning_snapshot" in globals():
                attach_positioning_snapshot(row, exchange_id=exchange_id, quote_asset=row.get("quote_asset"), deep=True)
        except Exception as exc:
            row["positioning_error"] = str(exc)[:220]

    # Non-deep rows still get volume-based liquidity.
    for row in rows:
        if "liquidity_score" not in row:
            row["liquidity_score"] = infer_liquidity_from_volume(row)
    # Build terminal from direct rows.
    synthetic_summary = {
        "consensus": rows,
        "consensus_count": len(rows),
        "universe_count": len(tickers),
        "eligible_pairs": stage1_count,
        "market_regime": market_regime_from_rows(rows),
    }
    health = {"summary_ready": True, "data_age_sec": 0, "last_success_scan": utc_now_iso()}
    payload = build_quant_terminal(synthetic_summary, health, risk_profile=risk_profile, min_score=settings["min_score"], max_hazard=settings["max_hazard"], min_liquidity=settings["min_liquidity"], limit=deep_limit)
    payload["source"] = f"direct_{exchange_id}_public_rest"
    payload["direct_scan"] = {
        "exchange": exchange_id,
        "quote_assets": list(quote_assets_norm),
        "api_base": getattr(client, "active_base", ""),
        "site_base": getattr(client, "active_site_base", None),
        "started_at": utc_now_iso(),
        "duration_sec": round(time.time() - started, 2),
        "tickers_received": len(tickers),
        "stage1_universe_passed": stage1_count,
        "stage2_fast_analyzed": len(rows),
        "stage3_orderbook_analyzed": len(deep_rows) if include_orderbook else 0,
        "lowcap_tokens_received": len(lowcap),
        "max_pairs": max_pairs,
        "deep_limit": deep_limit,
        "intervals": list(intervals),
        "paper_only": True,
        "warnings": scan_warnings,
        "symbol_fallback_used": bool(getattr(client, "last_symbol_fallback", False)),
    }
    with _CACHE_LOCK:
        _DIRECT_SCAN_CACHE["last_scan_at"] = utc_now_iso()
        _DIRECT_SCAN_CACHE["payload"] = copy.deepcopy(payload)
        _DIRECT_SCAN_CACHE["error"] = None
    return payload


def label_from_features(row: Dict[str, Any]) -> str:
    if safe_float(row.get("stochastic_no_trade_score"), 0.0) >= 82 or safe_float(row.get("entropy_penalty"), 0.0) >= 46:
        return "ADVANCED NO-TRADE"
    if safe_float(row.get("wyckoff_distribution_score"), 0.0) >= 70:
        return "WYCKOFF DISTRIBUTION"
    if safe_float(row.get("wyckoff_accumulation_score"), 0.0) >= 68:
        return "WYCKOFF ACCUMULATION"
    if safe_float(row.get("accumulation_spring_score"), 0.0) >= 66:
        return "WYCKOFF SPRING"
    if safe_float(row.get("reacc_strength"), 0.0) >= 66:
        return "WYCKOFF REACCUMULATION"
    if safe_float(row.get("hazard_score"), 0.0) >= 80:
        return "UZAK DUR"
    if safe_float(row.get("breakout_score"), 0.0) >= 66 and safe_float(row.get("trend_quality"), 0.0) >= 55:
        return "KONSENSÜS UZUN"
    if safe_float(row.get("bottom_score"), 0.0) >= 65:
        return "ERKEN TOPARLANMA"
    if safe_float(row.get("trend_quality"), 0.0) >= 62:
        return "YAPILANMA"
    if safe_float(row.get("signal_score"), 0.0) >= 56:
        return "KARMA"
    return "NÖTR"


def market_regime_from_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"bullish_pct": 0, "bearish_pct": 0, "avg_opportunity": 50, "avg_defensive": 50, "avg_stability": 50}
    bullish = 100.0 * sum(1 for r in rows if safe_float(r.get("opportunity_score"), 0.0) >= 58 and safe_float(r.get("hazard_score"), 0.0) < 72) / len(rows)
    bearish = 100.0 * sum(1 for r in rows if safe_float(r.get("hazard_score"), 0.0) >= 72 or safe_float(r.get("trend_quality"), 0.0) < 42) / len(rows)
    return {
        "bullish_pct": round(bullish, 2),
        "bearish_pct": round(bearish, 2),
        "avg_opportunity": round(float(np.mean([safe_float(r.get("opportunity_score"), 50) for r in rows])), 2),
        "avg_defensive": round(float(np.mean([safe_float(r.get("hazard_score"), 50) for r in rows])), 2),
        "avg_stability": round(float(np.mean([safe_float(r.get("stability_score"), 50) for r in rows])), 2),
    }


def get_cached_direct_scan() -> Dict[str, Any]:
    with _CACHE_LOCK:
        return copy.deepcopy(_DIRECT_SCAN_CACHE)


def candidates_to_csv(payload: Dict[str, Any]) -> str:
    rows = []
    for bucket, items in ((payload.get("candidates") or {}).items()):
        for c in items:
            metrics = c.get("metrics") or {}
            plan = c.get("trade_plan") or {}
            conf = c.get("confidence") or {}
            exp = c.get("expectancy") or {}
            gate = c.get("liquidity_gate") or {}
            rows.append({
                "bucket": bucket,
                "pair": c.get("pair"),
                "status": c.get("status"),
                "playbook": (c.get("playbook") or {}).get("name"),
                "playbook_key": (c.get("playbook") or {}).get("key"),
                "side": (c.get("trade_plan") or {}).get("side"),
                "wyckoff_phase": metrics.get("current_wyckoff_phase"),
                "wyckoff_strength": metrics.get("wyckoff_strength_score"),
                "spring_strength": metrics.get("spring_strength"),
                "sos_strength": metrics.get("sos_strength"),
                "utad_strength": metrics.get("utad_strength"),
                "sow_strength": metrics.get("sow_strength"),
                "hidden_regime": metrics.get("hidden_regime_label"),
                "info_edge": metrics.get("information_edge_score"),
                "entropy_penalty": metrics.get("entropy_penalty"),
                "mutual_info": metrics.get("mutual_info_score"),
                "inventory_risk": metrics.get("inventory_risk_score"),
                "hjb_bid_bps": metrics.get("hjb_optimal_bid_distance_bps"),
                "hjb_ask_bps": metrics.get("hjb_optimal_ask_distance_bps"),
                "graph_spoofing": metrics.get("graph_spoofing_risk"),
                "network_score": metrics.get("order_flow_network_score"),
                "qubo_selected": (c.get("portfolio_optimizer") or {}).get("selected"),
                "qubo_weight_pct": (c.get("portfolio_optimizer") or {}).get("weight_pct"),
                "final_score": c.get("final_score"),
                "grade": c.get("grade"),
                "confidence_pct": conf.get("posterior_pct"),
                "confidence_interval": f"{conf.get('interval_low_pct')} - {conf.get('interval_high_pct')}",
                "expectancy_r": exp.get("expectancy_r"),
                "win_probability": exp.get("win_probability"),
                "liquidity_score": gate.get("liquidity_score"),
                "spread_bps": gate.get("spread_bps"),
                "hazard_score": metrics.get("hazard_score"),
                "trend_quality": metrics.get("trend_quality"),
                "signal_score": metrics.get("signal_score"),
                "entry_low": plan.get("entry_price_low"),
                "entry_high": plan.get("entry_price_high"),
                "stop_pct": plan.get("stop_pct"),
                "tp1_pct": plan.get("target_1_pct"),
                "tp2_pct": plan.get("target_2_pct"),
                "tp3_pct": plan.get("target_3_pct"),
                "unit_pct": plan.get("unit_pct"),
                "trade_url": c.get("trade_url"),
            })
    fields = list(rows[0].keys()) if rows else [
        "bucket", "pair", "status", "playbook", "playbook_key", "side", "wyckoff_phase", "wyckoff_strength",
        "spring_strength", "sos_strength", "utad_strength", "sow_strength", "hidden_regime", "info_edge", "entropy_penalty", "mutual_info", "inventory_risk", "hjb_bid_bps", "hjb_ask_bps", "graph_spoofing", "network_score", "qubo_selected", "qubo_weight_pct", "final_score", "grade",
        "confidence_pct", "confidence_interval", "expectancy_r", "win_probability", "liquidity_score",
        "spread_bps", "hazard_score", "trend_quality", "signal_score", "entry_low", "entry_high",
        "stop_pct", "tp1_pct", "tp2_pct", "tp3_pct", "unit_pct", "trade_url",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return "\ufeff" + buf.getvalue()


def paper_ledger_path() -> str:
    return os.path.abspath(os.environ.get("ASTROGATE_PAPER_LEDGER", "paper_trade_ledger.json"))


def read_json_file(path: str, default: Any) -> Any:
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return copy.deepcopy(default)


def write_json_file(path: str, payload: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def create_paper_plan(candidate: Dict[str, Any], note: str = "") -> Dict[str, Any]:
    with _PAPER_LEDGER_LOCK:
        path = paper_ledger_path()
        ledger = read_json_file(path, {"created_at": utc_now_iso(), "plans": []})
        plan = {
            "id": f"paper-{int(time.time())}-{len(ledger.get('plans', [])) + 1}",
            "created_at": utc_now_iso(),
            "pair": candidate.get("pair"),
            "status": "planned",
            "candidate_status": candidate.get("status"),
            "playbook": (candidate.get("playbook") or {}).get("name"),
            "final_score": candidate.get("final_score"),
            "confidence_pct": (candidate.get("confidence") or {}).get("posterior_pct"),
            "trade_plan": candidate.get("trade_plan"),
            "expectancy": candidate.get("expectancy"),
            "note": note,
            "paper_only": True,
        }
        ledger.setdefault("plans", []).append(plan)
        ledger["updated_at"] = utc_now_iso()
        write_json_file(path, ledger)
        return plan


def read_paper_ledger_summary() -> Dict[str, Any]:
    ledger = read_json_file(paper_ledger_path(), {"plans": []})
    plans = ledger.get("plans") or []
    return {
        "plans_count": len(plans),
        "open_plans": len([p for p in plans if p.get("status") in {"planned", "open"}]),
        "last_plan": plans[-1] if plans else None,
        "path": paper_ledger_path(),
    }

# ---------------------------------------------------------------------------
# v6.4 EXPANDED PATCH: MTF harmony, volume profile, order-flow delta, HMM,
# GNN-inspired graph scoring, transfer-entropy/Granger hybrid, Wyckoff AI,
# volatility clusters and post-scan meta-learner reranking.
# ---------------------------------------------------------------------------
VERSION = "v6.5.0-net-positioning-intelligence"
HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.5.0-net-positioning-intelligence/1.0"

V64_NUMERIC_KEYS = [
    "mtf_harmony_score", "mtf_confluence_count", "mtf_available_count", "mtf_long_score", "mtf_short_score",
    "mtf_mixed_penalty", "mtf_required_count", "volume_profile_poc", "volume_profile_vah", "volume_profile_val",
    "volume_profile_poc_distance_pct_v64", "volume_profile_poc_proximity_score", "value_area_breakout_score",
    "value_area_acceptance_score", "session_poc_distance_pct", "session_value_area_breakout_score",
    "order_flow_imbalance_score", "aggressive_delta_score", "passive_delta_score", "cumulative_delta_score",
    "delta_price_divergence_score", "enhanced_spoofing_score", "hmm_bull_prob", "hmm_bear_prob",
    "hmm_squeeze_prob", "hmm_crash_prob", "hmm_mean_reversion_prob", "hmm_regime_confidence",
    "gnn_hidden_liquidity_cluster_score", "gnn_orderflow_community_score", "gnn_message_passing_score",
    "gnn_spoofing_risk", "lead_lag_score", "granger_causality_score", "transfer_entropy_granger_hybrid_score",
    "pair_leadership_score", "pair_followership_score", "wyckoff_ai_accumulation_prob", "wyckoff_ai_spring_prob",
    "wyckoff_ai_reaccumulation_prob", "wyckoff_ai_distribution_prob", "wyckoff_ai_confidence",
    "volatility_cluster_score", "adaptive_parameter_multiplier", "adaptive_position_multiplier",
    "squeeze_divergence_confirmation_score", "regular_bullish_divergence_score", "hidden_bullish_divergence_score",
    "regular_bearish_divergence_score", "hidden_bearish_divergence_score", "meta_learner_score",
    "meta_precision_proxy", "meta_recall_proxy", "meta_rank_score", "mtf_strategy_fit_score",
]
for _v64_key in V64_NUMERIC_KEYS:
    if _v64_key not in ADVANCED_NUMERIC_KEYS:
        ADVANCED_NUMERIC_KEYS.append(_v64_key)
for _v64_key in ["volume_profile_vah", "volume_profile_val", "value_area_breakout_score", "value_area_acceptance_score"]:
    if _v64_key not in WYCKOFF_NUMERIC_KEYS:
        WYCKOFF_NUMERIC_KEYS.append(_v64_key)


def _v64_softmax(scores: Dict[str, float]) -> Dict[str, float]:
    vals = {k: safe_float(v, 0.0) for k, v in scores.items()}
    if not vals:
        return {}
    mx = max(vals.values())
    exps = {k: math.exp((v - mx) / 12.0) for k, v in vals.items()}
    total = sum(exps.values()) or 1.0
    return {k: 100.0 * v / total for k, v in exps.items()}


def _v64_clean_ohlcv(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    if df is None or len(df) == 0:
        empty = pd.Series(dtype="float64")
        return empty, empty, empty, empty, empty
    close = pd.to_numeric(df.get("close"), errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if close.empty:
        empty = pd.Series(dtype="float64")
        return empty, empty, empty, empty, empty
    high = pd.to_numeric(df.get("high", close), errors="coerce").astype(float).reindex(close.index).ffill().bfill()
    low = pd.to_numeric(df.get("low", close), errors="coerce").astype(float).reindex(close.index).ffill().bfill()
    open_ = pd.to_numeric(df.get("open", close), errors="coerce").astype(float).reindex(close.index).ffill().bfill()
    volume = pd.to_numeric(df.get("quote_volume", df.get("base_volume", pd.Series([0.0] * len(df)))), errors="coerce").astype(float).reindex(close.index).fillna(0.0)
    return open_, high, low, close, volume


def _v64_volume_profile_from_arrays(close: pd.Series, high: pd.Series, low: pd.Series, volume: pd.Series, lookback: int = 160, bins_count: int = 36) -> Dict[str, Any]:
    if len(close) < 20:
        return {
            "volume_profile_poc": 0.0, "volume_profile_vah": 0.0, "volume_profile_val": 0.0,
            "volume_profile_poc_distance_pct_v64": 0.0, "volume_profile_poc_proximity_score": 50.0,
            "value_area_breakout_score": 50.0, "value_area_acceptance_score": 50.0,
        }
    c = close.tail(min(lookback, len(close))).astype(float)
    h = high.reindex(c.index).astype(float)
    l = low.reindex(c.index).astype(float)
    v = volume.reindex(c.index).fillna(0.0).astype(float)
    lo = safe_float(l.min(), safe_float(c.min(), 0.0))
    hi = safe_float(h.max(), safe_float(c.max(), 0.0))
    last = safe_float(close.iloc[-1], 0.0)
    if hi <= lo or last <= 0:
        return {
            "volume_profile_poc": round(last, 12), "volume_profile_vah": round(last, 12), "volume_profile_val": round(last, 12),
            "volume_profile_poc_distance_pct_v64": 0.0, "volume_profile_poc_proximity_score": 50.0,
            "value_area_breakout_score": 50.0, "value_area_acceptance_score": 50.0,
        }
    bins = np.linspace(lo, hi, max(8, int(bins_count)))
    hist = np.zeros(len(bins) - 1, dtype=float)
    idx = np.digitize(c.values, bins) - 1
    for i, vv in zip(idx, v.values):
        if 0 <= i < len(hist):
            hist[i] += max(0.0, float(vv))
    if float(hist.sum()) <= 1e-12:
        # Fall back to time-at-price when volume is absent.
        hist = np.ones_like(hist, dtype=float)
    centers = (bins[:-1] + bins[1:]) / 2.0
    poc_i = int(np.argmax(hist))
    poc = float(centers[poc_i])
    target = float(hist.sum()) * 0.70
    chosen = {poc_i}
    total = float(hist[poc_i])
    left = right = poc_i
    while total < target and (left > 0 or right < len(hist) - 1):
        lv = hist[left - 1] if left > 0 else -1
        rv = hist[right + 1] if right < len(hist) - 1 else -1
        if rv >= lv and right < len(hist) - 1:
            right += 1
            chosen.add(right)
            total += float(hist[right])
        elif left > 0:
            left -= 1
            chosen.add(left)
            total += float(hist[left])
        else:
            break
    val = float(bins[max(0, min(chosen))])
    vah = float(bins[min(len(bins) - 1, max(chosen) + 1)])
    dist_pct = (last / max(poc, 1e-12) - 1.0) * 100.0
    range_pct = (hi - lo) / max((hi + lo) / 2.0, 1e-12) * 100.0
    poc_prox = clamp(100.0 - abs(dist_pct) * 18.0 / max(0.6, range_pct / 9.0), 0, 100)
    breakout_up = (last / max(vah, 1e-12) - 1.0) * 100.0
    breakout_down = (val / max(last, 1e-12) - 1.0) * 100.0
    value_breakout = clamp(50.0 + 28.0 * sigmoid((breakout_up - 0.15) / 0.45) + 18.0 * sigmoid((breakout_down - 0.15) / 0.45) + 10.0 * sigmoid((safe_float(v.tail(3).mean(), 0.0) / max(safe_float(v.tail(30).median(), 1.0), 1e-9) - 1.05) / 0.5), 0, 100)
    acceptance = clamp(35.0 + 45.0 * (1.0 if val <= last <= vah else 0.0) + 20.0 * sigmoid((poc_prox - 60.0) / 10.0), 0, 100)
    return {
        "volume_profile_poc": round(poc, 12),
        "volume_profile_vah": round(vah, 12),
        "volume_profile_val": round(val, 12),
        "volume_profile_poc_distance_pct_v64": round(dist_pct, 3),
        "volume_profile_poc_proximity_score": round(poc_prox, 2),
        "value_area_breakout_score": round(value_breakout, 2),
        "value_area_acceptance_score": round(acceptance, 2),
    }


def _v64_divergence_features(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> Dict[str, Any]:
    if len(close) < 55:
        return {
            "regular_bullish_divergence_score": 0.0, "hidden_bullish_divergence_score": 0.0,
            "regular_bearish_divergence_score": 0.0, "hidden_bearish_divergence_score": 0.0,
            "squeeze_divergence_confirmation_score": 0.0,
        }
    r = rsi(close, 14)
    stoch = ((close - low.rolling(14).min()) / (high.rolling(14).max() - low.rolling(14).min()).replace(0, np.nan) * 100.0).fillna(50.0)
    macd = _ema(close, 12) - _ema(close, 26)
    macd_hist = macd - _ema(macd, 9)
    left = slice(max(0, len(close) - 72), max(1, len(close) - 28))
    right = slice(max(0, len(close) - 28), len(close))
    try:
        left_low_idx = low.iloc[left].idxmin()
        right_low_idx = low.iloc[right].idxmin()
        left_high_idx = high.iloc[left].idxmax()
        right_high_idx = high.iloc[right].idxmax()
        price_lower_low = (safe_float(low.loc[right_low_idx]) / max(safe_float(low.loc[left_low_idx]), 1e-9) - 1.0) * 100.0
        osc_higher_low = np.mean([
            safe_float(r.loc[right_low_idx]) - safe_float(r.loc[left_low_idx]),
            safe_float(stoch.loc[right_low_idx]) - safe_float(stoch.loc[left_low_idx]),
            16.0 * (safe_float(macd_hist.loc[right_low_idx]) - safe_float(macd_hist.loc[left_low_idx])),
        ])
        price_higher_low = (safe_float(low.loc[right_low_idx]) / max(safe_float(low.loc[left_low_idx]), 1e-9) - 1.0) * 100.0
        osc_lower_low = -osc_higher_low
        price_higher_high = (safe_float(high.loc[right_high_idx]) / max(safe_float(high.loc[left_high_idx]), 1e-9) - 1.0) * 100.0
        osc_lower_high = np.mean([
            safe_float(r.loc[left_high_idx]) - safe_float(r.loc[right_high_idx]),
            safe_float(stoch.loc[left_high_idx]) - safe_float(stoch.loc[right_high_idx]),
            16.0 * (safe_float(macd_hist.loc[left_high_idx]) - safe_float(macd_hist.loc[right_high_idx])),
        ])
        price_lower_high = -price_higher_high
        osc_higher_high = -osc_lower_high
    except Exception:
        price_lower_low = price_higher_low = price_higher_high = price_lower_high = 0.0
        osc_higher_low = osc_lower_low = osc_lower_high = osc_higher_high = 0.0
    regular_bull = clamp(22.0 + 38.0 * sigmoid((-price_lower_low - 0.10) / 0.45) + 35.0 * sigmoid((osc_higher_low - 2.0) / 3.0), 0, 100)
    hidden_bull = clamp(18.0 + 36.0 * sigmoid((price_higher_low - 0.10) / 0.45) + 34.0 * sigmoid((osc_lower_low - 2.0) / 3.0), 0, 100)
    regular_bear = clamp(22.0 + 38.0 * sigmoid((price_higher_high - 0.10) / 0.45) + 35.0 * sigmoid((osc_lower_high - 2.0) / 3.0), 0, 100)
    hidden_bear = clamp(18.0 + 36.0 * sigmoid((price_lower_high - 0.10) / 0.45) + 34.0 * sigmoid((osc_higher_high - 2.0) / 3.0), 0, 100)
    bb = bollinger_width_pct(close, 20)
    squeeze = clamp(100.0 - rank_percentile(bb.tail(90), safe_float(bb.iloc[-1], 0.0)) * 100.0, 0, 100) if len(bb) >= 25 else 40.0
    squeeze_conf = clamp(0.42 * max(regular_bull, hidden_bull, regular_bear, hidden_bear) + 0.38 * squeeze + 0.20 * (100.0 - _discrete_entropy(close.pct_change().dropna().tail(45), bins=5)), 0, 100)
    return {
        "regular_bullish_divergence_score": round(regular_bull, 2),
        "hidden_bullish_divergence_score": round(hidden_bull, 2),
        "regular_bearish_divergence_score": round(regular_bear, 2),
        "hidden_bearish_divergence_score": round(hidden_bear, 2),
        "squeeze_divergence_confirmation_score": round(squeeze_conf, 2),
    }


def _v64_volatility_cluster_features(df: pd.DataFrame, close: pd.Series) -> Dict[str, Any]:
    if len(close) < 40:
        return {"volatility_cluster_label": "unknown", "volatility_cluster_score": 50.0, "adaptive_parameter_multiplier": 1.0, "adaptive_position_multiplier": 0.75}
    atr_now = safe_float(atr_pct(df, 14).iloc[-1], 2.0)
    ret_vol = safe_float(close.pct_change().tail(36).std(ddof=0), 0.0) * 100.0
    hist = atr_pct(df, 14).tail(140)
    pct = rank_percentile(hist, atr_now) * 100.0
    if pct >= 72 or ret_vol >= 5.0:
        label = "high-vol-cluster"
        param_mult = 1.22
        pos_mult = 0.58
    elif pct <= 32 and ret_vol <= 2.2:
        label = "low-vol-cluster"
        param_mult = 0.88
        pos_mult = 0.92
    else:
        label = "normal-vol-cluster"
        param_mult = 1.0
        pos_mult = 0.78
    cluster_score = clamp(100.0 - abs(pct - 48.0) * 1.0 + (8.0 if label == "low-vol-cluster" else 0.0), 0, 100)
    return {"volatility_cluster_label": label, "volatility_cluster_score": round(cluster_score, 2), "adaptive_parameter_multiplier": round(param_mult, 3), "adaptive_position_multiplier": round(pos_mult, 3)}


def _v64_hmm_regime_features(close: pd.Series, base: Dict[str, Any]) -> Dict[str, Any]:
    if len(close) < 50:
        return {"hmm_regime_label": "hmm-neutral", "hmm_bull_prob": 25.0, "hmm_bear_prob": 25.0, "hmm_squeeze_prob": 25.0, "hmm_crash_prob": 12.0, "hmm_mean_reversion_prob": 25.0, "hmm_regime_confidence": 25.0}
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0
    trend = safe_float(base.get("trend_quality"), 50.0)
    momentum = safe_float(base.get("momentum_score"), safe_float(base.get("signal_score"), 50.0))
    squeeze = safe_float(base.get("squeeze_score"), safe_float(base.get("consolidation_score"), 50.0))
    hazard = safe_float(base.get("hazard_score"), 50.0)
    vol = safe_float(ret.tail(36).std(ddof=0), 0.0)
    ret12 = safe_float(close.pct_change(12).iloc[-1], 0.0) * 100.0
    # Forward-filtering proxy with sticky transition priors.
    scores = {
        "hmm-bull": 0.45 * trend + 0.28 * momentum + 0.14 * max(ret12, 0.0) + 0.13 * (100.0 - hazard),
        "hmm-bear": 0.42 * hazard + 0.28 * max(0.0, -ret12) + 0.18 * (100.0 - trend) + 0.12 * vol * 10.0,
        "hmm-squeeze": 0.54 * squeeze + 0.22 * (100.0 - min(100.0, vol * 18.0)) + 0.24 * safe_float(base.get("range_width_score"), 50.0),
        "hmm-crash": 0.54 * hazard + 0.24 * max(0.0, -ret12) * 5.0 + 0.22 * max(0.0, vol * 18.0 - 35.0),
        "hmm-mean-reversion": 0.44 * safe_float(base.get("bottom_score"), 45.0) + 0.30 * safe_float(base.get("particle_mean_reversion_prob"), 33.0) + 0.26 * max(0.0, 55.0 - trend),
    }
    probs = _v64_softmax(scores)
    label = max(probs.items(), key=lambda kv: kv[1])[0] if probs else "hmm-neutral"
    return {
        "hmm_regime_label": label,
        "hmm_bull_prob": round(probs.get("hmm-bull", 0.0), 2),
        "hmm_bear_prob": round(probs.get("hmm-bear", 0.0), 2),
        "hmm_squeeze_prob": round(probs.get("hmm-squeeze", 0.0), 2),
        "hmm_crash_prob": round(probs.get("hmm-crash", 0.0), 2),
        "hmm_mean_reversion_prob": round(probs.get("hmm-mean-reversion", 0.0), 2),
        "hmm_regime_confidence": round(max(probs.values()) if probs else 0.0, 2),
    }


def _v64_information_leadlag_features(close: pd.Series, volume: pd.Series, base: Dict[str, Any]) -> Dict[str, Any]:
    if len(close) < 60:
        return {"lead_lag_score": 35.0, "granger_causality_score": 35.0, "transfer_entropy_granger_hybrid_score": safe_float(base.get("transfer_entropy_score"), 35.0), "pair_leadership_score": 50.0, "pair_followership_score": 50.0}
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).tail(96)
    v = volume.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).tail(len(ret))
    try:
        lag_corrs = []
        for lag in (1, 2, 3):
            x = v.shift(lag).dropna()
            y = ret.reindex(x.index).fillna(0.0)
            lag_corrs.append(abs(float(np.corrcoef(x.values, y.values)[0, 1])) if len(x) > 8 and float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12 else 0.0)
        ret_autocorr = abs(float(ret.autocorr(lag=1))) if len(ret) > 10 else 0.0
    except Exception:
        lag_corrs = [0.0]
        ret_autocorr = 0.0
    granger = clamp(25.0 + 280.0 * max(lag_corrs) + 120.0 * ret_autocorr, 0, 100)
    te = safe_float(base.get("transfer_entropy_score"), 35.0)
    mi = safe_float(base.get("mutual_info_score"), 35.0)
    hybrid = clamp(0.40 * te + 0.35 * granger + 0.25 * mi, 0, 100)
    leadership = clamp(50.0 + 0.5 * (hybrid - 50.0) + 0.18 * (safe_float(base.get("momentum_score"), 50.0) - 50.0), 0, 100)
    followership = clamp(100.0 - leadership + 0.2 * safe_float(base.get("entropy_penalty"), 12.0), 0, 100)
    return {"lead_lag_score": round(hybrid, 2), "granger_causality_score": round(granger, 2), "transfer_entropy_granger_hybrid_score": round(hybrid, 2), "pair_leadership_score": round(leadership, 2), "pair_followership_score": round(followership, 2)}


def _v64_wyckoff_ai_features(df: pd.DataFrame, base: Dict[str, Any]) -> Dict[str, Any]:
    open_, high, low, close, volume = _v64_clean_ohlcv(df)
    if len(close) < 45:
        return {"wyckoff_ai_label": "ai-neutral", "wyckoff_ai_confidence": 0.0, "wyckoff_ai_accumulation_prob": 0.0, "wyckoff_ai_spring_prob": 0.0, "wyckoff_ai_reaccumulation_prob": 0.0, "wyckoff_ai_distribution_prob": 0.0}
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    vol_z = zscore_latest(volume, 40)
    # Lightweight transformer-style attention proxy: recent high-volume/range tokens get higher attention.
    token_range = ((high - low) / close.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).tail(48)
    token_vol = volume.tail(48)
    raw_att = np.abs(token_range.values) * (1.0 + np.log1p(np.maximum(token_vol.values, 0.0)) / 12.0)
    if raw_att.size and float(raw_att.sum()) > 1e-12:
        att_recent = float((raw_att[-12:].sum()) / raw_att.sum())
    else:
        att_recent = 0.25
    scores = {
        "ai-accumulation": 0.30 * safe_float(base.get("wyckoff_accumulation_score"), 0.0) + 0.22 * safe_float(base.get("selling_climax_score"), 0.0) + 0.20 * safe_float(base.get("volume_dry_up"), 0.0) + 0.18 * safe_float(base.get("range_width_score"), 0.0) + 10.0 * att_recent,
        "ai-spring": 0.36 * safe_float(base.get("spring_strength"), 0.0) + 0.24 * safe_float(base.get("accumulation_spring_score"), 0.0) + 0.18 * safe_float(base.get("sos_strength"), 0.0) + 0.12 * max(0.0, vol_z * 12.0) + 10.0 * att_recent,
        "ai-reaccumulation": 0.34 * safe_float(base.get("reacc_strength"), 0.0) + 0.22 * safe_float(base.get("trend_quality"), 50.0) + 0.18 * safe_float(base.get("higher_low_formation"), 0.0) + 0.16 * safe_float(base.get("sos_strength"), 0.0) + 10.0 * (1.0 - min(att_recent, 0.75)),
        "ai-distribution": 0.34 * safe_float(base.get("wyckoff_distribution_score"), 0.0) + 0.22 * safe_float(base.get("utad_strength"), 0.0) + 0.18 * safe_float(base.get("sow_strength"), 0.0) + 0.16 * safe_float(base.get("negative_divergence"), 0.0) + 10.0 * att_recent,
    }
    probs = _v64_softmax(scores)
    label = max(probs.items(), key=lambda kv: kv[1])[0] if probs else "ai-neutral"
    return {
        "wyckoff_ai_label": label,
        "wyckoff_ai_confidence": round(max(probs.values()) if probs else 0.0, 2),
        "wyckoff_ai_accumulation_prob": round(probs.get("ai-accumulation", 0.0), 2),
        "wyckoff_ai_spring_prob": round(probs.get("ai-spring", 0.0), 2),
        "wyckoff_ai_reaccumulation_prob": round(probs.get("ai-reaccumulation", 0.0), 2),
        "wyckoff_ai_distribution_prob": round(probs.get("ai-distribution", 0.0), 2),
    }


def compute_v64_candle_features(df: pd.DataFrame, base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = base or {}
    open_, high, low, close, volume = _v64_clean_ohlcv(df)
    out: Dict[str, Any] = {}
    if len(close) < 20:
        return {
            "mtf_harmony_score": 50.0, "mtf_confluence_count": 0.0, "mtf_available_count": 0.0,
            "volatility_cluster_label": "unknown", "hmm_regime_label": "hmm-neutral", "wyckoff_ai_label": "ai-neutral",
            "squeeze_divergence_confirmation_score": 0.0,
        }
    vp_fixed = _v64_volume_profile_from_arrays(close, high, low, volume, lookback=160, bins_count=40)
    vp_session = _v64_volume_profile_from_arrays(close, high, low, volume, lookback=48, bins_count=28)
    div = _v64_divergence_features(open_, high, low, close, volume)
    vol_cluster = _v64_volatility_cluster_features(df, close)
    hmm = _v64_hmm_regime_features(close, {**base, **div, **vp_fixed})
    leadlag = _v64_information_leadlag_features(close, volume, base)
    ai = _v64_wyckoff_ai_features(df, {**base, **vp_fixed, **div})
    # Candle delta proxy: aggressive if candle body direction and volume agree.
    body = (close - open_).tail(80)
    delta = np.sign(body.values) * np.maximum(volume.tail(80).values, 0.0)
    cum_delta = float(np.sum(delta))
    vol_sum = float(np.sum(np.maximum(volume.tail(80).values, 0.0))) or 1.0
    delta_ratio = cum_delta / vol_sum
    price_ret = (safe_float(close.iloc[-1]) / max(safe_float(close.iloc[max(0, len(close) - 80)]), 1e-9) - 1.0) * 100.0
    delta_score = clamp(50.0 + 50.0 * delta_ratio, 0, 100)
    delta_div = clamp(45.0 + 25.0 * sigmoid((abs(price_ret) - abs(delta_ratio * 100.0)) / 5.0) + 20.0 * sigmoid((abs(delta_ratio) - 0.18) / 0.12), 0, 100)
    out.update(vp_fixed)
    out.update({
        "session_poc_distance_pct": vp_session.get("volume_profile_poc_distance_pct_v64", 0.0),
        "session_value_area_breakout_score": vp_session.get("value_area_breakout_score", 50.0),
        "order_flow_imbalance_score": round(delta_score, 2),
        "aggressive_delta_score": round(clamp(50.0 + max(delta_ratio, 0.0) * 100.0, 0, 100), 2),
        "passive_delta_score": round(clamp(50.0 + max(-delta_ratio, 0.0) * 100.0, 0, 100), 2),
        "cumulative_delta_score": round(delta_score, 2),
        "delta_price_divergence_score": round(delta_div, 2),
    })
    out.update(div)
    out.update(vol_cluster)
    out.update(hmm)
    out.update(leadlag)
    out.update(ai)
    return out


class OrderFlowDeltaFeatures:
    @staticmethod
    def from_orderbook_levels(bids: Sequence[Tuple[float, float]], asks: Sequence[Tuple[float, float]], mid: float) -> Dict[str, Any]:
        if not bids or not asks or mid <= 0:
            return {"order_flow_imbalance_score": 50.0, "aggressive_delta_score": 50.0, "passive_delta_score": 50.0, "cumulative_delta_score": 50.0, "enhanced_spoofing_score": 25.0}
        bid_quote = np.array([p * a for p, a in bids[:30]], dtype=float)
        ask_quote = np.array([p * a for p, a in asks[:30]], dtype=float)
        bid_near = float(bid_quote[:10].sum())
        ask_near = float(ask_quote[:10].sum())
        total = max(bid_near + ask_near, 1e-9)
        imbalance = (bid_near - ask_near) / total
        # Cumulative delta proxy from stacked level pressure.
        n = int(min(len(bid_quote), len(ask_quote), 30))
        if n > 0:
            weights = np.linspace(1.0, 0.25, n)
            cum_delta = float(np.sum((bid_quote[:n] - ask_quote[:n]) * weights)) / max(float(np.sum((bid_quote[:n] + ask_quote[:n]) * weights)), 1e-9)
        else:
            cum_delta = 0.0
        max_bid = float(bid_quote.max()) if bid_quote.size else 0.0
        max_ask = float(ask_quote.max()) if ask_quote.size else 0.0
        med_bid = float(np.median(bid_quote)) if bid_quote.size else 1.0
        med_ask = float(np.median(ask_quote)) if ask_quote.size else 1.0
        wall_ratio = max(max_bid / max(med_bid, 1.0), max_ask / max(med_ask, 1.0))
        enhanced_spoof = clamp(15.0 + 18.0 * sigmoid((wall_ratio - 7.0) / 2.4) + 24.0 * sigmoid((abs(imbalance) - 0.30) / 0.13) + 18.0 * sigmoid((abs(cum_delta) - 0.34) / 0.12), 0, 100)
        return {
            "order_flow_imbalance_score": round(clamp(50.0 + imbalance * 50.0, 0, 100), 2),
            "aggressive_delta_score": round(clamp(50.0 + max(cum_delta, 0.0) * 58.0, 0, 100), 2),
            "passive_delta_score": round(clamp(50.0 + max(-cum_delta, 0.0) * 58.0, 0, 100), 2),
            "cumulative_delta_score": round(clamp(50.0 + cum_delta * 50.0, 0, 100), 2),
            "enhanced_spoofing_score": round(enhanced_spoof, 2),
        }


class GNNOrderFlowFeatures:
    @staticmethod
    def from_orderbook_levels(bids: Sequence[Tuple[float, float]], asks: Sequence[Tuple[float, float]], mid: float) -> Dict[str, Any]:
        if not bids or not asks or mid <= 0:
            return {"gnn_hidden_liquidity_cluster_score": 45.0, "gnn_orderflow_community_score": 45.0, "gnn_message_passing_score": 45.0, "gnn_spoofing_risk": 25.0, "gnn_community_count": 0}
        levels: List[Tuple[float, float, float]] = []
        for p, a in list(bids[:24]) + list(asks[:24]):
            dist = abs(p / max(mid, 1e-12) - 1.0) * 10000.0
            levels.append((p, p * a, dist))
        if not levels:
            return {"gnn_hidden_liquidity_cluster_score": 45.0, "gnn_orderflow_community_score": 45.0, "gnn_message_passing_score": 45.0, "gnn_spoofing_risk": 25.0, "gnn_community_count": 0}
        sizes = np.array([x[1] for x in levels], dtype=float)
        dist = np.array([x[2] for x in levels], dtype=float)
        node = np.log1p(np.maximum(sizes, 0.0)) * np.exp(-dist / 160.0)
        # Two rounds of message passing on neighboring price levels sorted by distance.
        order = np.argsort(dist)
        h = node[order].astype(float)
        for _ in range(2):
            left = np.r_[h[0], h[:-1]]
            right = np.r_[h[1:], h[-1]]
            h = 0.50 * h + 0.25 * left + 0.25 * right
        if h.size <= 2:
            cluster_count = 1
        else:
            threshold = float(np.mean(h) + 0.75 * np.std(h))
            cluster_count = int(np.sum(h > threshold))
        hidden_liq = clamp(28.0 + 10.0 * cluster_count + 8.0 * math.log1p(float(np.sum(sizes)) / 12000.0), 0, 100)
        community = clamp(35.0 + 18.0 * sigmoid((cluster_count - 2.0) / 1.4) + 22.0 * sigmoid((float(np.std(h)) / max(float(np.mean(h)), 1e-9) - 0.35) / 0.25), 0, 100)
        gnn_msg = clamp(0.42 * hidden_liq + 0.34 * community + 0.24 * (100.0 - _normalized_entropy(sizes)), 0, 100)
        spoof = clamp(18.0 + 14.0 * max(0.0, cluster_count - 4) + 16.0 * sigmoid((float(np.max(sizes)) / max(float(np.median(sizes)), 1.0) - 8.0) / 2.5) - 0.12 * hidden_liq, 0, 100)
        return {
            "gnn_hidden_liquidity_cluster_score": round(hidden_liq, 2),
            "gnn_orderflow_community_score": round(community, 2),
            "gnn_message_passing_score": round(gnn_msg, 2),
            "gnn_spoofing_risk": round(spoof, 2),
            "gnn_community_count": int(cluster_count),
        }


def multi_timeframe_harmony_from_features(features_by_tf: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ordered = [f for f in features_by_tf or [] if isinstance(f, dict)]
    if not ordered:
        return {"ok": False, "flat": {"mtf_harmony_score": 50.0, "mtf_confluence_count": 0.0, "mtf_available_count": 0.0, "mtf_required_count": 3.0, "mtf_pass": False}, "strategy_scores": {}, "details": []}
    details = []
    strat_values: Dict[str, List[float]] = {
        "breakout_retest": [], "trend_pullback": [], "squeeze_breakout": [], "mean_reversion": [],
        "momentum_continuation": [], "accumulation_spring": [], "wyckoff_reaccumulation": [],
        "wyckoff_distribution": [], "wyckoff_accumulation": [],
    }
    long_scores, short_scores = [], []
    for f in ordered:
        tf = str(f.get("timeframe") or "?")
        trend = safe_float(f.get("trend_quality"), 50.0)
        mom = safe_float(f.get("momentum_score"), safe_float(f.get("signal_score"), 50.0))
        signal = safe_float(f.get("signal_score"), 50.0)
        hazard = safe_float(f.get("hazard_score"), 50.0)
        breakout = safe_float(f.get("breakout_score"), 50.0)
        bottom = safe_float(f.get("bottom_score"), 45.0)
        squeeze = safe_float(f.get("squeeze_score"), safe_float(f.get("consolidation_score"), 50.0))
        bull_div = max(safe_float(f.get("regular_bullish_divergence_score"), 0.0), safe_float(f.get("hidden_bullish_divergence_score"), 0.0))
        bear_div = max(safe_float(f.get("regular_bearish_divergence_score"), 0.0), safe_float(f.get("hidden_bearish_divergence_score"), 0.0))
        vp = safe_float(f.get("value_area_breakout_score"), 50.0)
        bull = clamp(0.28 * trend + 0.20 * mom + 0.16 * signal + 0.13 * breakout + 0.10 * safe_float(f.get("hmm_bull_prob"), 25.0) + 0.08 * bull_div + 0.05 * (100.0 - hazard), 0, 100)
        bear = clamp(0.28 * hazard + 0.24 * safe_float(f.get("wyckoff_distribution_score"), 0.0) + 0.16 * safe_float(f.get("downtrend_risk"), hazard) + 0.14 * safe_float(f.get("hmm_crash_prob"), 12.0) + 0.10 * bear_div + 0.08 * safe_float(f.get("sow_strength"), 0.0), 0, 100)
        long_scores.append(bull)
        short_scores.append(bear)
        direction = "bullish" if bull - bear >= 6 else "bearish" if bear - bull >= 6 else "neutral"
        details.append({"timeframe": tf, "bull_score": round(bull, 2), "bear_score": round(bear, 2), "direction": direction, "hazard": round(hazard, 2), "vp_breakout": round(vp, 2)})
        strat_values["breakout_retest"].append(clamp(0.34 * breakout + 0.22 * trend + 0.16 * vp + 0.14 * bull + 0.14 * (100.0 - hazard), 0, 100))
        strat_values["trend_pullback"].append(clamp(0.34 * trend + 0.22 * safe_float(f.get("resilience_score"), 50.0) + 0.18 * bull + 0.14 * mom + 0.12 * (100.0 - hazard), 0, 100))
        strat_values["squeeze_breakout"].append(clamp(0.32 * squeeze + 0.24 * safe_float(f.get("squeeze_divergence_confirmation_score"), 0.0) + 0.16 * vp + 0.14 * bull + 0.14 * safe_float(f.get("hmm_squeeze_prob"), 25.0), 0, 100))
        strat_values["mean_reversion"].append(clamp(0.30 * bottom + 0.24 * safe_float(f.get("hmm_mean_reversion_prob"), 25.0) + 0.18 * bull_div + 0.14 * safe_float(f.get("particle_mean_reversion_prob"), 33.0) + 0.14 * (100.0 - hazard), 0, 100))
        strat_values["momentum_continuation"].append(clamp(0.32 * mom + 0.24 * trend + 0.18 * safe_float(f.get("hmm_bull_prob"), 25.0) + 0.14 * bull + 0.12 * safe_float(f.get("lead_lag_score"), 35.0), 0, 100))
        strat_values["accumulation_spring"].append(clamp(0.30 * safe_float(f.get("accumulation_spring_score"), 0.0) + 0.22 * safe_float(f.get("spring_strength"), 0.0) + 0.16 * safe_float(f.get("sos_strength"), 0.0) + 0.16 * bull_div + 0.16 * vp, 0, 100))
        strat_values["wyckoff_accumulation"].append(clamp(0.32 * safe_float(f.get("wyckoff_accumulation_score"), 0.0) + 0.20 * safe_float(f.get("spring_strength"), 0.0) + 0.16 * safe_float(f.get("sos_strength"), 0.0) + 0.16 * safe_float(f.get("wyckoff_ai_accumulation_prob"), 0.0) + 0.16 * vp, 0, 100))
        strat_values["wyckoff_reaccumulation"].append(clamp(0.32 * safe_float(f.get("reacc_strength"), 0.0) + 0.20 * trend + 0.18 * safe_float(f.get("sos_strength"), 0.0) + 0.16 * safe_float(f.get("wyckoff_ai_reaccumulation_prob"), 0.0) + 0.14 * vp, 0, 100))
        strat_values["wyckoff_distribution"].append(clamp(0.34 * safe_float(f.get("wyckoff_distribution_score"), 0.0) + 0.20 * safe_float(f.get("utad_strength"), 0.0) + 0.18 * safe_float(f.get("sow_strength"), 0.0) + 0.16 * bear + 0.12 * bear_div, 0, 100))
    available = len(ordered)
    required = min(3, max(1, available)) if available else 3
    strategy_scores: Dict[str, Dict[str, Any]] = {}
    best_count = 0
    best_score = 0.0
    best_key = ""
    for key, vals in strat_values.items():
        count = sum(1 for x in vals if x >= 55.0)
        score = float(np.mean(vals)) if vals else 0.0
        if count > best_count or (count == best_count and score > best_score):
            best_count, best_score, best_key = int(count), score, key
        strategy_scores[key] = {"score": round(score, 2), "confluence_count": int(count), "required_count": int(required), "pass": bool(count >= required), "timeframes": [details[i]["timeframe"] for i, x in enumerate(vals) if x >= 55.0]}
    mixed = clamp(100.0 - abs(float(np.mean(long_scores)) - float(np.mean(short_scores))) * 1.2, 0, 100) if long_scores and short_scores else 50.0
    harmony = clamp(0.56 * best_score + 0.24 * (best_count / max(required, 1) * 100.0) + 0.10 * float(np.mean(long_scores or [50])) + 0.10 * (100.0 - mixed * 0.45), 0, 100)
    flat = {
        "mtf_harmony_score": round(harmony, 2),
        "mtf_confluence_count": float(best_count),
        "mtf_available_count": float(available),
        "mtf_required_count": float(required),
        "mtf_long_score": round(float(np.mean(long_scores)), 2) if long_scores else 50.0,
        "mtf_short_score": round(float(np.mean(short_scores)), 2) if short_scores else 50.0,
        "mtf_mixed_penalty": round(mixed, 2),
        "mtf_strategy_fit_score": round(best_score, 2),
        "mtf_pass": bool(best_count >= required),
    }
    return {"ok": True, "best_strategy": best_key, "flat": flat, "strategy_scores": strategy_scores, "details": details, **flat}


# Preserve v6.3 functions, then override with v6.4 behavior.
_V63_compute_candle_features = compute_candle_features
_V63_parse_orderbook_metrics = parse_orderbook_metrics
_V63_enrich_advanced_quant_fields = enrich_advanced_quant_fields
_V63_infer_playbook = infer_playbook
_V63_bayesian_confidence = bayesian_confidence
_V63_liquidity_gate = liquidity_gate
_V63_final_score = final_score
_V63_build_trade_plan = build_trade_plan
_V63_confirmation_texts = confirmation_texts
_V63_invalidation_text = invalidation_text
_V63_explainability = explainability
_V63_decide_status = decide_status
_V63_no_trade_reasons = no_trade_reasons
_V63_build_candidate = build_candidate
_V63_build_advanced_quant_intelligence = build_advanced_quant_intelligence
_V63_candidates_to_csv = candidates_to_csv


def ensure_v64_feature_defaults(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    trend = safe_float(out.get("trend_quality"), 50.0)
    signal = safe_float(out.get("signal_score"), 50.0)
    hazard = safe_float(out.get("hazard_score"), 50.0)
    liq = safe_float(out.get("liquidity_score"), 50.0)
    out.setdefault("mtf_harmony_score", round(clamp(0.35 * trend + 0.28 * signal + 0.20 * (100.0 - hazard) + 0.17 * liq, 0, 100), 2))
    out.setdefault("mtf_available_count", 3.0)
    out.setdefault("mtf_required_count", 3.0)
    out.setdefault("mtf_confluence_count", 3.0 if safe_float(out.get("mtf_harmony_score"), 50.0) >= 52 else 2.0)
    out.setdefault("mtf_long_score", safe_float(out.get("mtf_harmony_score"), 50.0))
    out.setdefault("mtf_short_score", clamp(0.45 * hazard + 0.30 * safe_float(out.get("wyckoff_distribution_score"), 0.0) + 0.25 * safe_float(out.get("sow_strength"), 0.0), 0, 100))
    out.setdefault("mtf_mixed_penalty", 30.0)
    out.setdefault("mtf_strategy_fit_score", safe_float(out.get("mtf_harmony_score"), 50.0))
    out.setdefault("mtf_pass", bool(safe_float(out.get("mtf_confluence_count"), 3.0) >= min(3.0, max(1.0, safe_float(out.get("mtf_available_count"), 3.0)))))
    out.setdefault("strategy_mtf_scores", {})
    out.setdefault("timeframe_harmony", {"ok": False, "flat": {k: out.get(k) for k in ("mtf_harmony_score", "mtf_confluence_count", "mtf_available_count", "mtf_required_count")}, "strategy_scores": out.get("strategy_mtf_scores") or {}, "details": []})
    out.setdefault("volume_profile_poc_proximity_score", 50.0)
    out.setdefault("value_area_breakout_score", safe_float(out.get("volume_profile_poc_distance"), 50.0))
    out.setdefault("value_area_acceptance_score", 50.0)
    out.setdefault("volume_profile_poc_distance_pct_v64", safe_float(out.get("volume_profile_poc_distance_pct"), 0.0))
    out.setdefault("session_value_area_breakout_score", out.get("value_area_breakout_score"))
    out.setdefault("order_flow_imbalance_score", 50.0 + clamp(safe_float(out.get("book_imbalance"), 0.0), -100, 100) / 2.0)
    out.setdefault("cumulative_delta_score", out.get("order_flow_imbalance_score"))
    out.setdefault("aggressive_delta_score", max(50.0, safe_float(out.get("order_flow_imbalance_score"), 50.0)))
    out.setdefault("passive_delta_score", max(50.0, 100.0 - safe_float(out.get("order_flow_imbalance_score"), 50.0)))
    out.setdefault("delta_price_divergence_score", 45.0)
    out.setdefault("enhanced_spoofing_score", max(safe_float(out.get("graph_spoofing_risk"), 25.0), safe_float(out.get("gnn_spoofing_risk"), 25.0)))
    out.setdefault("hmm_regime_label", str(out.get("hidden_regime_label") or "hmm-neutral"))
    out.setdefault("hmm_bull_prob", safe_float(out.get("particle_momentum_prob"), 33.0))
    out.setdefault("hmm_bear_prob", safe_float(out.get("particle_momentum_crash_prob"), 18.0))
    out.setdefault("hmm_squeeze_prob", safe_float(out.get("particle_squeeze_prob"), 33.0))
    out.setdefault("hmm_crash_prob", safe_float(out.get("particle_momentum_crash_prob"), 18.0))
    out.setdefault("hmm_mean_reversion_prob", safe_float(out.get("particle_mean_reversion_prob"), 33.0))
    out.setdefault("hmm_regime_confidence", max(safe_float(out.get("hidden_regime_confidence"), 35.0), safe_float(out.get("hmm_bull_prob"), 25.0), safe_float(out.get("hmm_crash_prob"), 18.0)))
    out.setdefault("gnn_hidden_liquidity_cluster_score", safe_float(out.get("hidden_liquidity_score"), 45.0))
    out.setdefault("gnn_orderflow_community_score", safe_float(out.get("order_flow_network_score"), 50.0))
    out.setdefault("gnn_message_passing_score", safe_float(out.get("order_flow_network_score"), 50.0))
    out.setdefault("gnn_spoofing_risk", safe_float(out.get("graph_spoofing_risk"), 25.0))
    out.setdefault("lead_lag_score", safe_float(out.get("transfer_entropy_score"), 35.0))
    out.setdefault("granger_causality_score", 35.0)
    out.setdefault("transfer_entropy_granger_hybrid_score", safe_float(out.get("transfer_entropy_score"), 35.0))
    out.setdefault("pair_leadership_score", clamp(50.0 + 0.18 * (trend - 50.0), 0, 100))
    out.setdefault("pair_followership_score", 100.0 - safe_float(out.get("pair_leadership_score"), 50.0))
    out.setdefault("wyckoff_ai_accumulation_prob", safe_float(out.get("wyckoff_accumulation_score"), 0.0))
    out.setdefault("wyckoff_ai_spring_prob", safe_float(out.get("accumulation_spring_score"), 0.0))
    out.setdefault("wyckoff_ai_reaccumulation_prob", safe_float(out.get("reacc_strength"), 0.0))
    out.setdefault("wyckoff_ai_distribution_prob", safe_float(out.get("wyckoff_distribution_score"), 0.0))
    ai_scores = {
        "ai-accumulation": out.get("wyckoff_ai_accumulation_prob"),
        "ai-spring": out.get("wyckoff_ai_spring_prob"),
        "ai-reaccumulation": out.get("wyckoff_ai_reaccumulation_prob"),
        "ai-distribution": out.get("wyckoff_ai_distribution_prob"),
    }
    out.setdefault("wyckoff_ai_label", max(ai_scores.items(), key=lambda kv: safe_float(kv[1]))[0])
    out.setdefault("wyckoff_ai_confidence", max(safe_float(v) for v in ai_scores.values()))
    out.setdefault("volatility_cluster_label", "normal-vol-cluster")
    out.setdefault("volatility_cluster_score", 55.0)
    out.setdefault("adaptive_parameter_multiplier", 1.0)
    out.setdefault("adaptive_position_multiplier", 0.78)
    out.setdefault("regular_bullish_divergence_score", 0.0)
    out.setdefault("hidden_bullish_divergence_score", 0.0)
    out.setdefault("regular_bearish_divergence_score", 0.0)
    out.setdefault("hidden_bearish_divergence_score", 0.0)
    out.setdefault("squeeze_divergence_confirmation_score", max(safe_float(out.get("regular_bullish_divergence_score"), 0.0), safe_float(out.get("hidden_bullish_divergence_score"), 0.0), safe_float(out.get("regular_bearish_divergence_score"), 0.0), safe_float(out.get("hidden_bearish_divergence_score"), 0.0)))
    out.setdefault("meta_learner_score", 50.0)
    out.setdefault("meta_precision_proxy", 50.0)
    out.setdefault("meta_recall_proxy", 50.0)
    out.setdefault("meta_rank_score", 50.0)
    return out


def compute_candle_features(df: pd.DataFrame) -> Dict[str, Any]:  # type: ignore[override]
    # v6.4 wrapper: keep v6.3 feature engine intact but make notebook/direct
    # synthetic scans robust when a timestamp column is not available.
    work_df = df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
    if "timestamp" not in work_df.columns:
        work_df["timestamp"] = np.arange(len(work_df), dtype=float)
    base = _V63_compute_candle_features(work_df)
    try:
        base.update(compute_v64_candle_features(work_df, base))
    except Exception as exc:
        base["v64_feature_error"] = str(exc)[:180]
    return ensure_v64_feature_defaults(base)


def parse_orderbook_metrics(book: Dict[str, Any], last_price: float, quote_size_usdt: float = 100.0) -> Dict[str, Any]:  # type: ignore[override]
    out = _V63_parse_orderbook_metrics(book, last_price, quote_size_usdt)
    bids_raw = book.get("bids") or []
    asks_raw = book.get("asks") or []
    def parse_side(side: Sequence[Any]) -> List[Tuple[float, float]]:
        parsed: List[Tuple[float, float]] = []
        for item in side or []:
            try:
                if isinstance(item, dict):
                    p = safe_float(item.get("p") or item.get("price"))
                    a = safe_float(item.get("s") or item.get("amount") or item.get("size"))
                else:
                    vals = list(item)
                    p = safe_float(vals[0]) if len(vals) > 0 else 0.0
                    a = safe_float(vals[1]) if len(vals) > 1 else 0.0
                if p > 0 and a > 0:
                    parsed.append((p, a))
            except Exception:
                continue
        return parsed
    bids = sorted(parse_side(bids_raw), key=lambda x: -x[0])
    asks = sorted(parse_side(asks_raw), key=lambda x: x[0])
    mid = last_price
    if (mid or 0) <= 0 and bids and asks:
        mid = (bids[0][0] + asks[0][0]) / 2.0
    try:
        delta = OrderFlowDeltaFeatures.from_orderbook_levels(bids, asks, mid)
        gnn = GNNOrderFlowFeatures.from_orderbook_levels(bids, asks, mid)
        out.update(delta)
        out.update(gnn)
        out["enhanced_spoofing_score"] = round(clamp(max(safe_float(out.get("graph_spoofing_risk"), 25.0), safe_float(delta.get("enhanced_spoofing_score"), 25.0), safe_float(gnn.get("gnn_spoofing_risk"), 25.0)), 0, 100), 2)
        out["order_flow_network_score"] = round(clamp(0.45 * safe_float(out.get("order_flow_network_score"), 50.0) + 0.30 * safe_float(gnn.get("gnn_message_passing_score"), 50.0) + 0.25 * (100.0 - safe_float(out.get("enhanced_spoofing_score"), 25.0)), 0, 100), 2)
    except Exception as exc:
        out["v64_orderflow_error"] = str(exc)[:160]
    return out


def enrich_advanced_quant_fields(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    out = _V63_enrich_advanced_quant_fields(row, regime, settings)
    out = ensure_v64_feature_defaults(out)
    # Harmonize Kalman/particle posterior with HMM posterior.
    hmm_latent = clamp(0.34 * safe_float(out.get("hmm_bull_prob"), 25.0) + 0.22 * safe_float(out.get("hmm_squeeze_prob"), 25.0) + 0.24 * safe_float(out.get("hmm_mean_reversion_prob"), 25.0) + 0.20 * (100.0 - safe_float(out.get("hmm_crash_prob"), 12.0)), 0, 100)
    out["latent_regime_score"] = round(clamp(0.68 * safe_float(out.get("latent_regime_score"), 50.0) + 0.32 * hmm_latent, 0, 100), 2)
    if safe_float(out.get("hmm_crash_prob"), 0.0) >= max(safe_float(out.get("particle_momentum_crash_prob"), 0.0), 34.0):
        out["hidden_regime_label"] = out.get("hmm_regime_label") or out.get("hidden_regime_label")
    out["information_edge_score"] = round(clamp(0.70 * safe_float(out.get("information_edge_score"), 45.0) + 0.18 * safe_float(out.get("transfer_entropy_granger_hybrid_score"), 35.0) + 0.12 * safe_float(out.get("pair_leadership_score"), 50.0), 0, 100), 2)
    out["entropy_penalty"] = round(clamp(safe_float(out.get("entropy_penalty"), 12.0) + max(0.0, 50.0 - safe_float(out.get("lead_lag_score"), 35.0)) * 0.12 + max(0.0, safe_float(out.get("hmm_crash_prob"), 12.0) - 55.0) * 0.10, 0, 55), 2)
    out["graph_spoofing_risk"] = round(clamp(max(safe_float(out.get("graph_spoofing_risk"), 25.0), 0.80 * safe_float(out.get("enhanced_spoofing_score"), 25.0), 0.75 * safe_float(out.get("gnn_spoofing_risk"), 25.0)), 0, 100), 2)
    out["hidden_liquidity_score"] = round(clamp(0.64 * safe_float(out.get("hidden_liquidity_score"), 45.0) + 0.36 * safe_float(out.get("gnn_hidden_liquidity_cluster_score"), 45.0), 0, 100), 2)
    return out


def _v64_strategy_mtf(row: Dict[str, Any], key: str) -> Dict[str, Any]:
    scores = row.get("strategy_mtf_scores") or {}
    entry = scores.get(key) if isinstance(scores, dict) else None
    if isinstance(entry, dict):
        return entry
    return {"score": safe_float(row.get("mtf_strategy_fit_score"), safe_float(row.get("mtf_harmony_score"), 50.0)), "confluence_count": safe_int(row.get("mtf_confluence_count"), 3), "required_count": safe_int(row.get("mtf_required_count"), 3), "pass": bool(row.get("mtf_pass", True)), "timeframes": []}


def infer_playbook(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    base = _V63_infer_playbook(row, regime, settings)
    key = str(base.get("key") or "")
    if key in {"no_trade", "watch_only"}:
        return base
    mtf = _v64_strategy_mtf(row, key)
    available = safe_int(row.get("mtf_available_count"), 3)
    confluence = safe_int(mtf.get("confluence_count"), safe_int(row.get("mtf_confluence_count"), 3))
    required = safe_int(mtf.get("required_count"), min(3, max(1, available)))
    if available >= 3 and confluence < required:
        return {"key": "watch_only", "name": f"MTF Confluence Guard / {base.get('name')}", "side": "watch", "fit_score": clamp(0.55 * safe_float(base.get("fit_score"), 50.0) + 0.45 * safe_float(row.get("mtf_harmony_score"), 50.0) - 10.0, 0, 100), "priority": 11, "mtf_guard": True, "original_playbook": base}
    if key == "squeeze_breakout" and safe_float(row.get("squeeze_divergence_confirmation_score"), 0.0) < 55.0:
        return {"key": "watch_only", "name": "Squeeze Divergence Guard / Teyit Bekle", "side": "watch", "fit_score": clamp(0.58 * safe_float(base.get("fit_score"), 50.0) + 0.42 * safe_float(row.get("squeeze_divergence_confirmation_score"), 0.0), 0, 100), "priority": 10, "divergence_guard": True, "original_playbook": base}
    boost = 0.0
    boost += clamp((safe_float(mtf.get("score"), 50.0) - 55.0) * 0.10, -3.5, 5.0)
    if key in {"breakout_retest", "accumulation_spring", "wyckoff_accumulation", "wyckoff_reaccumulation"}:
        boost += clamp((safe_float(row.get("value_area_breakout_score"), 50.0) - 55.0) * 0.06, -2.0, 3.2)
    if key in WYCKOFF_STRATEGY_KEYS:
        ai_key = {
            "accumulation_spring": "wyckoff_ai_spring_prob",
            "wyckoff_accumulation": "wyckoff_ai_accumulation_prob",
            "wyckoff_reaccumulation": "wyckoff_ai_reaccumulation_prob",
            "wyckoff_distribution": "wyckoff_ai_distribution_prob",
        }.get(key, "wyckoff_ai_confidence")
        boost += clamp((safe_float(row.get(ai_key), 0.0) - 45.0) * 0.06, -2.0, 3.0)
    base = dict(base)
    base["fit_score"] = round(clamp(safe_float(base.get("fit_score"), 50.0) + boost, 0, 100), 2)
    base["mtf_confluence"] = mtf
    return base


def bayesian_confidence(row: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    out = _V63_bayesian_confidence(row, playbook, expectancy, regime)
    p = clamp(safe_float(out.get("posterior_pct"), 40.0), 1.0, 99.0) / 100.0
    logit = math.log(p / max(1.0 - p, 1e-9))
    key = str(playbook.get("key") or "")
    mtf = _v64_strategy_mtf(row, key)
    mtf_e = (safe_float(mtf.get("score"), safe_float(row.get("mtf_harmony_score"), 50.0)) - 50.0) / 100.0
    hmm_good = safe_float(row.get("hmm_bull_prob"), 25.0) if key != "wyckoff_distribution" else safe_float(row.get("hmm_bear_prob"), safe_float(row.get("hmm_crash_prob"), 25.0))
    hmm_bad = safe_float(row.get("hmm_crash_prob"), 12.0) if key != "wyckoff_distribution" else safe_float(row.get("hmm_bull_prob"), 25.0)
    ai_e = 0.0
    if key in WYCKOFF_STRATEGY_KEYS:
        ai_map = {"accumulation_spring": "wyckoff_ai_spring_prob", "wyckoff_accumulation": "wyckoff_ai_accumulation_prob", "wyckoff_reaccumulation": "wyckoff_ai_reaccumulation_prob", "wyckoff_distribution": "wyckoff_ai_distribution_prob"}
        ai_e = (safe_float(row.get(ai_map.get(key, "wyckoff_ai_confidence")), 0.0) - 35.0) / 100.0
    meta_e = (safe_float(row.get("meta_learner_score"), safe_float(row.get("meta_rank_score"), 50.0)) - 50.0) / 100.0
    edge_e = (safe_float(row.get("transfer_entropy_granger_hybrid_score"), 35.0) - 35.0) / 100.0
    penalty_e = (safe_float(row.get("entropy_penalty"), 12.0) + safe_float(row.get("enhanced_spoofing_score"), 25.0) * 0.35 + max(0.0, hmm_bad - 55.0) * 0.55) / 100.0
    logit += 1.05 * mtf_e + 0.72 * ((hmm_good - 35.0) / 100.0) + 0.56 * ai_e + 0.70 * meta_e + 0.42 * edge_e - 0.86 * penalty_e
    newp = sigmoid(logit) * 100.0
    spread = clamp(22.0 - safe_float(row.get("mtf_confluence_count"), 3.0) * 1.8 + safe_float(row.get("entropy_penalty"), 12.0) * 0.10, 9.0, 33.0)
    out.update({
        "posterior_pct": round(clamp(newp, 1, 99), 2),
        "interval_low_pct": round(clamp(newp - spread / 2.0, 1, 99), 2),
        "interval_high_pct": round(clamp(newp + spread / 2.0, 1, 99), 2),
        "model_uncertainty": "düşük" if spread < 16 else "orta" if spread < 27 else "yüksek",
    })
    ev = dict(out.get("evidence") or {})
    ev.update({"mtf_harmony": round(mtf_e, 3), "hmm_good_minus_bad": round((hmm_good - hmm_bad) / 100.0, 3), "wyckoff_ai": round(ai_e, 3), "meta_learner": round(meta_e, 3), "te_granger": round(edge_e, 3)})
    out["evidence"] = ev
    return out


def liquidity_gate(row: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    out = _V63_liquidity_gate(row, settings)
    liq = safe_float(out.get("liquidity_score"), safe_float(row.get("liquidity_score"), 50.0))
    gnn_liq = safe_float(row.get("gnn_hidden_liquidity_cluster_score"), 45.0)
    delta = safe_float(row.get("cumulative_delta_score"), 50.0)
    vp_prox = safe_float(row.get("volume_profile_poc_proximity_score"), 50.0)
    enhanced_spoof = safe_float(row.get("enhanced_spoofing_score"), safe_float(row.get("graph_spoofing_risk"), 25.0))
    liq2 = clamp(0.76 * liq + 0.10 * gnn_liq + 0.07 * (100.0 - enhanced_spoof) + 0.04 * vp_prox + 0.03 * abs(delta - 50.0), 0, 100)
    out["liquidity_score"] = round(liq2, 2)
    out["gnn_hidden_liquidity_cluster_score"] = round(gnn_liq, 2)
    out["order_flow_delta_score"] = round(delta, 2)
    out["volume_profile_poc_proximity_score"] = round(vp_prox, 2)
    out["enhanced_spoofing_score"] = round(enhanced_spoof, 2)
    reasons = list(out.get("reasons") or [])
    if enhanced_spoof >= 82.0:
        out["passed"] = False
        reasons.append(f"Enhanced spoofing/GNN wall riski yüksek: {enhanced_spoof:.1f}")
    if safe_float(row.get("lead_lag_score"), 35.0) < 18.0:
        out["passed"] = False
        reasons.append("Transfer entropy + Granger lead-lag edge çok zayıf")
    if liq2 < settings["min_liquidity"]:
        out["passed"] = False
        reasons.append(f"v6.4 likidite skoru {liq2:.1f} < eşik {settings['min_liquidity']:.1f}")
    out["reasons"] = reasons[:8] if reasons else ["v6.4 Liquidity/Delta/GNN kapısı geçildi"]
    return out


def final_score(row: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any], gate: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    out = _V63_final_score(row, playbook, expectancy, regime, gate)
    key = str(playbook.get("key") or "")
    mtf = _v64_strategy_mtf(row, key)
    mtf_boost = clamp((safe_float(mtf.get("score"), safe_float(row.get("mtf_harmony_score"), 50.0)) - 55.0) * 0.12, -6.5, 6.0)
    vp_boost = clamp((safe_float(row.get("value_area_breakout_score"), 50.0) - 55.0) * 0.055, -2.5, 3.5) if key in {"breakout_retest", "accumulation_spring", "wyckoff_accumulation", "wyckoff_reaccumulation"} else 0.0
    if key == "wyckoff_distribution":
        hmm_boost = clamp((safe_float(row.get("hmm_bear_prob"), safe_float(row.get("hmm_crash_prob"), 12.0)) - 30.0) * 0.055, -2.5, 3.5)
    else:
        hmm_boost = clamp((safe_float(row.get("hmm_bull_prob"), 25.0) - safe_float(row.get("hmm_crash_prob"), 12.0)) * 0.045, -4.0, 4.2)
    delta_boost = clamp((safe_float(row.get("cumulative_delta_score"), 50.0) - 50.0) * (0.045 if key != "wyckoff_distribution" else -0.045), -2.5, 2.5)
    gnn_boost = clamp((safe_float(row.get("gnn_message_passing_score"), 50.0) - 50.0) * 0.045 - max(0.0, safe_float(row.get("enhanced_spoofing_score"), 25.0) - 65.0) * 0.07, -4.0, 3.5)
    te_boost = clamp((safe_float(row.get("transfer_entropy_granger_hybrid_score"), 35.0) - 35.0) * 0.05, -2.0, 3.0)
    ai_boost = 0.0
    if key in WYCKOFF_STRATEGY_KEYS:
        ai_map = {"accumulation_spring": "wyckoff_ai_spring_prob", "wyckoff_accumulation": "wyckoff_ai_accumulation_prob", "wyckoff_reaccumulation": "wyckoff_ai_reaccumulation_prob", "wyckoff_distribution": "wyckoff_ai_distribution_prob"}
        ai_boost = clamp((safe_float(row.get(ai_map.get(key, "wyckoff_ai_confidence")), 0.0) - 35.0) * 0.055, -2.0, 3.5)
    squeeze_penalty = -5.0 if key == "squeeze_breakout" and safe_float(row.get("squeeze_divergence_confirmation_score"), 0.0) < 55 else 0.0
    meta_boost = clamp((safe_float(row.get("meta_learner_score"), 50.0) - 50.0) * 0.055, -3.0, 4.0)
    vol_adj = clamp((safe_float(row.get("volatility_cluster_score"), 55.0) - 50.0) * 0.025, -1.5, 1.5)
    adjustment = mtf_boost + vp_boost + hmm_boost + delta_boost + gnn_boost + te_boost + ai_boost + squeeze_penalty + meta_boost + vol_adj
    out["score"] = round(clamp(safe_float(out.get("score"), 0.0) + adjustment, 0, 100), 2)
    comps = dict(out.get("components") or {})
    comps.update({
        "mtf_harmony": round(mtf_boost, 2), "volume_profile": round(vp_boost, 2), "hmm_regime": round(hmm_boost, 2),
        "delta_flow": round(delta_boost, 2), "gnn_orderflow": round(gnn_boost, 2), "te_granger": round(te_boost, 2),
        "wyckoff_ai": round(ai_boost, 2), "squeeze_divergence_guard": round(squeeze_penalty, 2), "meta_learner": round(meta_boost, 2),
        "vol_cluster": round(vol_adj, 2),
    })
    out["components"] = comps
    return out


def build_trade_plan(row: Dict[str, Any], score: Dict[str, Any], confidence: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    out = _V63_build_trade_plan(row, score, confidence, regime, settings, playbook, expectancy)
    mtf_mult = clamp(0.62 + safe_float(row.get("mtf_harmony_score"), 50.0) / 145.0, 0.45, 1.16)
    vol_mult = clamp(safe_float(row.get("adaptive_position_multiplier"), 0.78), 0.35, 1.05)
    meta_mult = clamp(0.65 + safe_float(row.get("meta_precision_proxy"), 50.0) / 155.0, 0.45, 1.20)
    old_unit = safe_float(out.get("unit_pct"), 0.0)
    out["unit_pct"] = round(clamp(old_unit * mtf_mult * vol_mult * meta_mult, 0.0, safe_float(settings.get("unit_ceiling_pct"), 22.0)), 2)
    out["timeframe_harmony"] = {
        "score": round(safe_float(row.get("mtf_harmony_score"), 50.0), 2),
        "confluence_count": safe_int(row.get("mtf_confluence_count"), 0),
        "available_count": safe_int(row.get("mtf_available_count"), 0),
        "required_count": safe_int(row.get("mtf_required_count"), 3),
        "pass": bool(row.get("mtf_pass", False)),
        "strategy": _v64_strategy_mtf(row, str(playbook.get("key") or "")),
    }
    out["volume_profile"] = {
        "poc": row.get("volume_profile_poc"), "vah": row.get("volume_profile_vah"), "val": row.get("volume_profile_val"),
        "poc_distance_pct": row.get("volume_profile_poc_distance_pct_v64"), "value_area_breakout_score": row.get("value_area_breakout_score"),
    }
    out["adaptive_parameters"] = {
        "volatility_cluster": row.get("volatility_cluster_label"),
        "parameter_multiplier": row.get("adaptive_parameter_multiplier"),
        "position_multiplier": vol_mult,
        "mtf_position_multiplier": round(mtf_mult, 3),
        "meta_precision_multiplier": round(meta_mult, 3),
    }
    out["order_flow_delta"] = {
        "imbalance_score": row.get("order_flow_imbalance_score"),
        "cumulative_delta_score": row.get("cumulative_delta_score"),
        "delta_price_divergence_score": row.get("delta_price_divergence_score"),
    }
    return out


def confirmation_texts(row: Dict[str, Any], playbook: Dict[str, Any]) -> List[str]:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    out = list(_V63_confirmation_texts(row, playbook))
    if safe_float(row.get("mtf_available_count"), 0.0) >= 3:
        out.append(f"15m/1h/4h/1D MTF confluence: {safe_int(row.get('mtf_confluence_count'), 0)}/{safe_int(row.get('mtf_required_count'), 3)}")
    if playbook.get("key") == "squeeze_breakout":
        out.append("Squeeze için RSI/Stochastic/MACD divergence teyidi zorunlu")
    if playbook.get("key") in {"breakout_retest", "accumulation_spring", "wyckoff_accumulation", "wyckoff_reaccumulation"}:
        out.append("Volume Profile POC/VAH/VAL ve value-area acceptance kontrol edilmeli")
    if safe_float(row.get("lead_lag_score"), 35.0) >= 55:
        out.append("Transfer Entropy + Granger lead-lag edge destekli")
    return out[:7]


def invalidation_text(row: Dict[str, Any], playbook: Dict[str, Any], settings: Dict[str, Any], stop_pct: float) -> str:  # type: ignore[override]
    base = _V63_invalidation_text(row, playbook, settings, stop_pct)
    extras = []
    if safe_float(row.get("mtf_available_count"), 0.0) >= 3:
        extras.append("MTF confluence 3 timeframe altına düşerse teyit düşer")
    if safe_float(row.get("enhanced_spoofing_score"), 0.0) >= 78:
        extras.append("enhanced order-flow/GNN spoofing guard aktif")
    if playbook.get("key") == "squeeze_breakout":
        extras.append("divergence teyidi kaybolursa squeeze işlemi açılmaz")
    return base + (" Ek filtreler: " + "; ".join(extras) + "." if extras else "")


def explainability(row: Dict[str, Any], score: Dict[str, Any], playbook: Dict[str, Any], gate: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    out = _V63_explainability(row, score, playbook, gate, expectancy, regime)
    pos = list(out.get("positive") or [])
    neg = list(out.get("negative") or [])
    def add_pos(label: str, value: float, threshold: float, note: str) -> None:
        if value >= threshold:
            pos.append({"label": label, "value": round(value, 2), "note": note})
    def add_neg(label: str, value: float, threshold: float, note: str) -> None:
        if value >= threshold:
            neg.append({"label": label, "value": round(value, 2), "note": note})
    add_pos("MTF", safe_float(row.get("mtf_harmony_score"), 0), 58, "15m/1h/4h/1D konfluansı")
    add_pos("Value Area", safe_float(row.get("value_area_breakout_score"), 0), 60, "POC/VAH/VAL volume profile filtresi")
    add_pos("Delta", safe_float(row.get("cumulative_delta_score"), 0), 58, "cumulative delta akışı destekli")
    add_pos("HMM", safe_float(row.get("hmm_regime_confidence"), 0), 35, str(row.get("hmm_regime_label") or "hmm"))
    add_pos("GNN", safe_float(row.get("gnn_message_passing_score"), 0), 58, "order-flow community/hidden liquidity skoru")
    add_pos("TE/Granger", safe_float(row.get("transfer_entropy_granger_hybrid_score"), 0), 55, "lead-lag bilgi akışı")
    add_pos("Meta", safe_float(row.get("meta_learner_score"), 0), 58, "post-scan meta-learner rerank")
    add_neg("MTF eksik", max(0.0, safe_float(row.get("mtf_required_count"), 3) - safe_float(row.get("mtf_confluence_count"), 0)), 1, "3+ timeframe konfluans yok")
    add_neg("Enhanced spoof", safe_float(row.get("enhanced_spoofing_score"), 0), 72, "agresif/passive delta + GNN spoof guard")
    add_neg("HMM crash", safe_float(row.get("hmm_crash_prob"), 0), 55, "HMM crash posterior yüksek")
    if playbook.get("key") == "squeeze_breakout":
        add_neg("Divergence eksik", 100.0 - safe_float(row.get("squeeze_divergence_confirmation_score"), 0), 45, "squeeze divergence filtresi zayıf")
    out["positive"] = pos[:10]
    out["negative"] = neg[:10]
    out["summary"] = "v6.4 score: MTF confluence, Volume Profile POC/VAH/VAL, order-flow delta, HMM, GNN, TE/Granger, Wyckoff AI, volatility clusters ve meta-learner birlikte değerlendirilir."
    return out


def decide_status(row: Dict[str, Any], score: Dict[str, Any], confidence: Dict[str, Any], gate: Dict[str, Any], settings: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any]) -> str:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    status = _V63_decide_status(row, score, confidence, gate, settings, playbook, expectancy)
    if status in {"AL ADAYI", "SHORT ADAYI"}:
        if safe_float(row.get("mtf_available_count"), 0.0) >= 3 and safe_float(row.get("mtf_confluence_count"), 0.0) < safe_float(row.get("mtf_required_count"), 3.0):
            return "TEYİT BEKLE"
        if playbook.get("key") == "squeeze_breakout" and safe_float(row.get("squeeze_divergence_confirmation_score"), 0.0) < 55:
            return "TEYİT BEKLE"
        if safe_float(row.get("enhanced_spoofing_score"), 0.0) >= 84:
            return "UZAK DUR"
    return status


def no_trade_reasons(row: Dict[str, Any], gate: Dict[str, Any], playbook: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> List[str]:  # type: ignore[override]
    row = ensure_v64_feature_defaults(row)
    reasons = list(_V63_no_trade_reasons(row, gate, playbook, regime, settings))
    if safe_float(row.get("mtf_available_count"), 0.0) >= 3 and safe_float(row.get("mtf_confluence_count"), 0.0) < safe_float(row.get("mtf_required_count"), 3.0):
        reasons.append("MTF harmony guard: 3+ timeframe konfluans yok")
    if playbook.get("key") == "squeeze_breakout" and safe_float(row.get("squeeze_divergence_confirmation_score"), 0.0) < 55:
        reasons.append("Squeeze divergence filtresi teyit vermiyor")
    if safe_float(row.get("enhanced_spoofing_score"), 0.0) >= 78:
        reasons.append("Aggressive/passive delta + GNN spoofing riski")
    if safe_float(row.get("lead_lag_score"), 35.0) < 18:
        reasons.append("Transfer entropy + Granger lead-lag edge zayıf")
    if safe_float(row.get("hmm_crash_prob"), 0.0) >= 62 and playbook.get("key") != "wyckoff_distribution":
        reasons.append("HMM crash regime posterior yüksek")
    return list(dict.fromkeys(reasons))[:10]


def _v64_extra_metric_keys() -> List[str]:
    return [
        "mtf_harmony_score", "mtf_confluence_count", "mtf_available_count", "mtf_required_count", "mtf_long_score", "mtf_short_score", "mtf_mixed_penalty", "mtf_strategy_fit_score",
        "volume_profile_poc", "volume_profile_vah", "volume_profile_val", "volume_profile_poc_distance_pct_v64", "volume_profile_poc_proximity_score", "value_area_breakout_score", "value_area_acceptance_score", "session_poc_distance_pct", "session_value_area_breakout_score",
        "order_flow_imbalance_score", "aggressive_delta_score", "passive_delta_score", "cumulative_delta_score", "delta_price_divergence_score", "enhanced_spoofing_score",
        "hmm_regime_label", "hmm_bull_prob", "hmm_bear_prob", "hmm_squeeze_prob", "hmm_crash_prob", "hmm_mean_reversion_prob", "hmm_regime_confidence",
        "gnn_hidden_liquidity_cluster_score", "gnn_orderflow_community_score", "gnn_message_passing_score", "gnn_spoofing_risk", "gnn_community_count",
        "lead_lag_score", "granger_causality_score", "transfer_entropy_granger_hybrid_score", "pair_leadership_score", "pair_followership_score",
        "wyckoff_ai_label", "wyckoff_ai_accumulation_prob", "wyckoff_ai_spring_prob", "wyckoff_ai_reaccumulation_prob", "wyckoff_ai_distribution_prob", "wyckoff_ai_confidence",
        "volatility_cluster_label", "volatility_cluster_score", "adaptive_parameter_multiplier", "adaptive_position_multiplier",
        "squeeze_divergence_confirmation_score", "regular_bullish_divergence_score", "hidden_bullish_divergence_score", "regular_bearish_divergence_score", "hidden_bearish_divergence_score",
        "meta_learner_score", "meta_precision_proxy", "meta_recall_proxy", "meta_rank_score",
    ]


def build_candidate(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    c = _V63_build_candidate(row, regime, settings)
    r = enrich_wyckoff_fields(dict(row))
    r = enrich_advanced_quant_fields(r, regime, settings)
    metrics = dict(c.get("metrics") or {})
    for k in _v64_extra_metric_keys():
        val = r.get(k)
        if isinstance(val, (int, float, np.floating)):
            metrics[k] = round(safe_float(val), 3)
        else:
            metrics[k] = val
    metrics["strategy_mtf_scores"] = r.get("strategy_mtf_scores") or {}
    metrics["timeframe_harmony_details"] = (r.get("timeframe_harmony") or {}).get("details", []) if isinstance(r.get("timeframe_harmony"), dict) else []
    c["metrics"] = metrics
    c["multi_timeframe_harmony"] = r.get("timeframe_harmony") or {}
    c["market_profile"] = {
        "poc": r.get("volume_profile_poc"), "vah": r.get("volume_profile_vah"), "val": r.get("volume_profile_val"),
        "poc_distance_pct": r.get("volume_profile_poc_distance_pct_v64"), "value_area_breakout_score": r.get("value_area_breakout_score"),
        "session_poc_distance_pct": r.get("session_poc_distance_pct"),
    }
    c["order_flow_delta"] = {
        "imbalance_score": r.get("order_flow_imbalance_score"), "aggressive_delta_score": r.get("aggressive_delta_score"),
        "passive_delta_score": r.get("passive_delta_score"), "cumulative_delta_score": r.get("cumulative_delta_score"),
        "delta_price_divergence_score": r.get("delta_price_divergence_score"), "enhanced_spoofing_score": r.get("enhanced_spoofing_score"),
    }
    c["hmm_regime"] = {"label": r.get("hmm_regime_label"), "bull_prob": r.get("hmm_bull_prob"), "bear_prob": r.get("hmm_bear_prob"), "squeeze_prob": r.get("hmm_squeeze_prob"), "crash_prob": r.get("hmm_crash_prob"), "confidence": r.get("hmm_regime_confidence")}
    c["gnn_order_flow"] = {"hidden_liquidity_cluster_score": r.get("gnn_hidden_liquidity_cluster_score"), "community_score": r.get("gnn_orderflow_community_score"), "message_passing_score": r.get("gnn_message_passing_score"), "spoofing_risk": r.get("gnn_spoofing_risk")}
    c["wyckoff_ai"] = {"label": r.get("wyckoff_ai_label"), "confidence": r.get("wyckoff_ai_confidence"), "accumulation_prob": r.get("wyckoff_ai_accumulation_prob"), "spring_prob": r.get("wyckoff_ai_spring_prob"), "reaccumulation_prob": r.get("wyckoff_ai_reaccumulation_prob"), "distribution_prob": r.get("wyckoff_ai_distribution_prob")}
    c["lead_lag"] = {"score": r.get("lead_lag_score"), "granger": r.get("granger_causality_score"), "te_granger_hybrid": r.get("transfer_entropy_granger_hybrid_score"), "leadership": r.get("pair_leadership_score"), "followership": r.get("pair_followership_score")}
    return c


class PostScanMetaLearnerReranker:
    """LightGBM/XGBoost-style deterministic meta-reranker.

    Heavy booster dependencies are optional in Colab. This proxy keeps the same
    feature semantics (precision/recall calibrated rerank) without requiring a
    separate model file or ZIP upload.
    """
    method = "LightGBM/XGBoost-compatible meta-learner proxy"

    @staticmethod
    def score_candidate(c: Dict[str, Any]) -> Dict[str, Any]:
        m = c.get("metrics") or {}
        conf = c.get("confidence") or {}
        exp = c.get("expectancy") or {}
        gate = c.get("liquidity_gate") or {}
        status = str(c.get("status") or "")
        x = 0.0
        x += 0.020 * (safe_float(c.get("final_score"), 50.0) - 50.0)
        x += 0.018 * (safe_float(conf.get("posterior_pct"), 50.0) - 50.0)
        x += 0.014 * (safe_float(exp.get("expectancy_score"), 50.0) - 50.0)
        x += 0.012 * (safe_float(gate.get("liquidity_score"), 50.0) - 50.0)
        x += 0.016 * (safe_float(m.get("mtf_harmony_score"), 50.0) - 50.0)
        x += 0.010 * (safe_float(m.get("information_edge_score"), 45.0) - 45.0)
        x += 0.010 * (safe_float(m.get("transfer_entropy_granger_hybrid_score"), 35.0) - 35.0)
        x += 0.012 * (safe_float(m.get("gnn_message_passing_score"), 50.0) - 50.0)
        x += 0.010 * (safe_float(m.get("value_area_breakout_score"), 50.0) - 50.0)
        x += 0.010 * (safe_float(m.get("wyckoff_ai_confidence"), 0.0) - 35.0)
        x -= 0.018 * max(0.0, safe_float(m.get("hazard_score"), 50.0) - 58.0)
        x -= 0.016 * max(0.0, safe_float(m.get("entropy_penalty"), 12.0) - 26.0)
        x -= 0.016 * max(0.0, safe_float(m.get("enhanced_spoofing_score"), 25.0) - 60.0)
        x -= 0.018 * max(0.0, safe_float(m.get("hmm_crash_prob"), 12.0) - 55.0)
        if status in {"AL ADAYI", "SHORT ADAYI"}:
            x += 0.18
        elif status == "TEYİT BEKLE":
            x += 0.05
        score = clamp(sigmoid(x) * 100.0, 0, 100)
        precision = clamp(35.0 + 0.48 * score + 0.10 * safe_float(conf.get("posterior_pct"), 50.0) - 0.16 * safe_float(m.get("entropy_penalty"), 12.0), 0, 100)
        recall = clamp(40.0 + 0.34 * score + 0.14 * safe_float(m.get("mtf_harmony_score"), 50.0) + 0.10 * safe_float(m.get("liquidity_score"), 50.0), 0, 100)
        return {"meta_learner_score": round(score, 2), "meta_precision_proxy": round(precision, 2), "meta_recall_proxy": round(recall, 2), "meta_rank_score": round(0.62 * score + 0.25 * precision + 0.13 * recall, 2), "method": PostScanMetaLearnerReranker.method}

    def rerank(self, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        for c in candidates:
            meta = self.score_candidate(c)
            c["meta_learner"] = meta
            c["meta_rank_score"] = meta["meta_rank_score"]
            c["final_score_before_meta"] = c.get("final_score")
            c["final_score"] = round(clamp(0.76 * safe_float(c.get("final_score"), 50.0) + 0.24 * meta["meta_rank_score"], 0, 100), 2)
            m = c.setdefault("metrics", {})
            m.update({k: v for k, v in meta.items() if k != "method"})
        candidates.sort(key=lambda c: (-safe_float(c.get("meta_rank_score"), 0.0), -safe_float(c.get("final_score"), 0.0), safe_float((c.get("metrics") or {}).get("hazard_score"), 100.0)))
        return {"method": self.method, "top_pairs": [{"pair": c.get("pair"), "meta_rank_score": c.get("meta_rank_score"), "final_score": c.get("final_score")} for c in candidates[:12]], "avg_meta_rank_score": round(float(np.mean([safe_float(c.get("meta_rank_score"), 50.0) for c in candidates])), 2) if candidates else 0.0}


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _V63_build_advanced_quant_intelligence(candidates, portfolio)
    metrics = [c.get("metrics") or {} for c in candidates]
    def avg(key: str, default: float = 0.0) -> float:
        vals = [safe_float(m.get(key), default) for m in metrics]
        return round(float(np.mean(vals)), 2) if vals else 0.0
    hmm_counts: Dict[str, int] = {}
    ai_counts: Dict[str, int] = {}
    for m in metrics:
        hmm_counts[str(m.get("hmm_regime_label") or "hmm-neutral")] = hmm_counts.get(str(m.get("hmm_regime_label") or "hmm-neutral"), 0) + 1
        ai_counts[str(m.get("wyckoff_ai_label") or "ai-neutral")] = ai_counts.get(str(m.get("wyckoff_ai_label") or "ai-neutral"), 0) + 1
    low_mtf = [c.get("pair") for c in candidates if safe_float((c.get("metrics") or {}).get("mtf_available_count"), 0) >= 3 and safe_float((c.get("metrics") or {}).get("mtf_confluence_count"), 0) < safe_float((c.get("metrics") or {}).get("mtf_required_count"), 3)]
    value_breakouts = [c.get("pair") for c in candidates if safe_float((c.get("metrics") or {}).get("value_area_breakout_score"), 0) >= 62]
    spoof = [c.get("pair") for c in candidates if safe_float((c.get("metrics") or {}).get("enhanced_spoofing_score"), 0) >= 72]
    out.update({
        "multi_timeframe_harmony": {"avg_harmony_score": avg("mtf_harmony_score", 50.0), "avg_confluence_count": avg("mtf_confluence_count", 0.0), "low_confluence_pairs": low_mtf[:12], "rule": "Ready sinyal için 3+ timeframe konfluansı aranır."},
        "volume_profile": {"avg_poc_proximity": avg("volume_profile_poc_proximity_score", 50.0), "avg_value_area_breakout": avg("value_area_breakout_score", 50.0), "value_area_breakout_pairs": value_breakouts[:12], "summary": "Fixed-range + session POC/VAH/VAL; Wyckoff ve breakout sinyallerine value-area filtresi eklenir."},
        "order_flow_delta": {"avg_cumulative_delta": avg("cumulative_delta_score", 50.0), "avg_delta_divergence": avg("delta_price_divergence_score", 45.0), "enhanced_spoofing_avg": avg("enhanced_spoofing_score", 25.0), "spoofing_watch_pairs": spoof[:12]},
        "hmm_regime": {"distribution": hmm_counts, "avg_bull_prob": avg("hmm_bull_prob", 25.0), "avg_crash_prob": avg("hmm_crash_prob", 12.0), "avg_confidence": avg("hmm_regime_confidence", 25.0)},
        "gnn_order_flow": {"avg_hidden_liquidity_clusters": avg("gnn_hidden_liquidity_cluster_score", 45.0), "avg_community_score": avg("gnn_orderflow_community_score", 45.0), "avg_message_passing": avg("gnn_message_passing_score", 45.0), "avg_gnn_spoofing": avg("gnn_spoofing_risk", 25.0)},
        "lead_lag": {"avg_te_granger_hybrid": avg("transfer_entropy_granger_hybrid_score", 35.0), "avg_granger": avg("granger_causality_score", 35.0), "avg_leadership": avg("pair_leadership_score", 50.0)},
        "wyckoff_ai_transformer": {"label_distribution": ai_counts, "avg_confidence": avg("wyckoff_ai_confidence", 0.0), "top_ai_pairs": [{"pair": c.get("pair"), "label": (c.get("metrics") or {}).get("wyckoff_ai_label"), "confidence": (c.get("metrics") or {}).get("wyckoff_ai_confidence")} for c in sorted(candidates, key=lambda x: -safe_float((x.get("metrics") or {}).get("wyckoff_ai_confidence"), 0.0))[:10]]},
        "meta_learner_rerank": {"method": PostScanMetaLearnerReranker.method, "avg_meta_rank_score": avg("meta_rank_score", 50.0), "top_pairs": [{"pair": c.get("pair"), "score": c.get("meta_rank_score")} for c in sorted(candidates, key=lambda x: -safe_float(x.get("meta_rank_score"), 0.0))[:10]]},
        "note": "v6.4: v6.3 HJB/Kalman/entropy/QUBO katmanına MTF harmony, Volume Profile POC/VAH/VAL, delta flow, HMM, GNN, TE+Granger, Wyckoff AI, volatility clusters ve meta-learner eklendi.",
    })
    return out


def build_quant_terminal(summary: Optional[Dict[str, Any]] = None, health: Optional[Dict[str, Any]] = None, risk_profile: str = "balanced", min_score: Optional[float] = None, max_hazard: Optional[float] = None, min_liquidity: Optional[float] = None, limit: int = 18, **_ignored: Any) -> Dict[str, Any]:  # type: ignore[override]
    summary = summary or {}
    health = health or {}
    settings = profile_settings(risk_profile, min_score, max_hazard, min_liquidity)
    regime = market_regime_from_context(summary, health)
    rows = extract_rows(summary)
    candidates = [build_candidate(row, regime, settings) for row in rows]
    meta_report = PostScanMetaLearnerReranker().rerank(candidates)
    mean_field = BayesianMeanFieldOrderFlowModel.apply(candidates)
    optimizer = QuantumInspiredPortfolioOptimizer(max_assets=limit, risk_aversion=0.86 if settings["key"] == "conservative" else 0.58 if settings["key"] == "aggressive" else 0.72)
    portfolio = optimizer.optimize(candidates, settings)
    selected = set(portfolio.get("selected_pairs") or [])
    weights = portfolio.get("weights") or {}
    for c in candidates:
        pair = str(c.get("pair") or "")
        m = c.get("metrics") or {}
        c["portfolio_optimizer"] = {"selected": pair in selected, "weight_pct": weights.get(pair, 0.0), "method": portfolio.get("method")}
        c["mean_field"] = {"gp_edge_score": m.get("gp_edge_score"), "pressure_score": m.get("mean_field_pressure_score")}
    candidates.sort(key=lambda c: (0 if str(c.get("pair") or "") in selected else 1, -safe_float(c.get("meta_rank_score"), 0.0), -safe_float(c.get("final_score"), 0.0), safe_float((c.get("metrics") or {}).get("hazard_score"))))
    effective_limit = int(clamp(safe_float(portfolio.get("recommended_portal_limit"), limit), 8, max(limit, 42)))
    buckets = bucket_candidates(candidates, limit=effective_limit)
    funnel = scanner_funnel(summary, candidates)
    risk = build_risk_engine(candidates, regime, settings)
    alerts = collect_alerts(candidates, health)
    playbooks = summarize_playbooks(candidates)
    kpis = build_kpis(candidates, funnel)
    data_quality = terminal_data_quality(summary, health, candidates)
    wyckoff_intelligence = build_wyckoff_intelligence(candidates)
    advanced_quant_intelligence = build_advanced_quant_intelligence(candidates, portfolio)
    return {
        "ok": True,
        "version": VERSION,
        "generated_at": utc_now_iso(),
        "source": "scanner_summary",
        "settings": settings,
        "regime": regime,
        "funnel": funnel,
        "candidates": buckets,
        "all_candidates_count": len(candidates),
        "top_candidates": candidates[:limit],
        "alerts": alerts,
        "playbooks": playbooks,
        "risk_engine": risk,
        "kpis": kpis,
        "data_quality": data_quality,
        "wyckoff_intelligence": wyckoff_intelligence,
        "advanced_quant_intelligence": advanced_quant_intelligence,
        "portfolio_optimizer": portfolio,
        "meta_learner_rerank": meta_report,
        "mean_field_model": mean_field,
        "effective_portal_limit": effective_limit,
        "watchlist_plan": build_watchlist_plan(candidates[: min(30, len(candidates))]),
        "paper_ledger": read_paper_ledger_summary(),
    }


def _v64_merge_direct_features(pair: str, item: Dict[str, Any], features_by_tf: List[Dict[str, Any]], intervals: Sequence[str], quality_flags: List[float]) -> Dict[str, Any]:
    merged = dict(item)
    if not features_by_tf:
        return ensure_v64_feature_defaults(merged)
    weights = []
    for feat in features_by_tf:
        tf = str(feat.get("timeframe"))
        weights.append({"15m": 0.80, "1h": 1.00, "4h": 1.20, "1d": 1.35}.get(tf, 1.0))
    total_w = sum(weights) or 1.0
    numeric_keys = [
        "trend_quality", "momentum_score", "signal_score", "breakout_score", "bottom_score", "squeeze_score",
        "hazard_score", "pump_risk", "downtrend_risk", "stability_score", "resilience_score", "q_prob",
        "opportunity_score", "atr_pct", "bb_width_pct", "volatility_regime", "consolidation_score", "rsi", "adx",
        "ret_1_pct", "ret_4_pct", "ret_12_pct", "ret_24_pct", "volume_ratio",
        *WYCKOFF_NUMERIC_KEYS, *ADVANCED_NUMERIC_KEYS,
    ]
    for key in numeric_keys:
        merged[key] = round(sum(safe_float(f.get(key), 0.0) * w for f, w in zip(features_by_tf, weights)) / total_w, 3)
    last_feat = features_by_tf[-1]
    merged["backtest"] = last_feat.get("backtest") or {}
    merged["current_wyckoff_phase"] = last_feat.get("current_wyckoff_phase", "Wyckoff Neutral / Watch")
    merged["wyckoff_events"] = list(last_feat.get("wyckoff_events") or [])[:6]
    merged["spring_detected"] = bool(last_feat.get("spring_detected"))
    merged["sos_detected"] = bool(last_feat.get("sos_detected"))
    merged["utad_detected"] = bool(last_feat.get("utad_detected"))
    merged["sow_detected"] = bool(last_feat.get("sow_detected"))
    harmony = multi_timeframe_harmony_from_features(features_by_tf)
    merged.update(harmony.get("flat", {}))
    merged["timeframe_harmony"] = harmony
    merged["strategy_mtf_scores"] = harmony.get("strategy_scores", {})
    merged["data_quality"] = {"score": round(sum(quality_flags) / max(1, len(quality_flags)), 2), "timeframes": list(intervals), "mtf_harmony_score": merged.get("mtf_harmony_score"), "mtf_confluence_count": merged.get("mtf_confluence_count")}
    merged["research_score"] = merged.get("opportunity_score")
    merged["consensus_score"] = merged.get("opportunity_score")
    merged["consensus_label"] = label_from_features(merged)
    return ensure_v64_feature_defaults(merged)


def analyze_pair_direct(
    pair: str,
    risk_profile: str = "balanced",
    intervals: Sequence[str] = ("15m", "1h", "4h", "1d"),
    candle_limit: int = 220,
    include_orderbook: bool = True,
    exchange: str = "gateio",
    quote_asset: Optional[str] = None,
) -> Dict[str, Any]:
    exchange_id = normalize_direct_exchange(exchange)
    q_assets = normalize_quote_assets([quote_asset] if quote_asset else None, exchange_id)
    default_quote = q_assets[0] if q_assets else ("TRY" if exchange_id == "binance_tr" else "USDT")
    pair = normalize_pair_symbol(pair, default_quote=default_quote, exchange=exchange_id)
    if exchange_id == "gateio" and pair and not pair.endswith("_USDT"):
        pair = pair.split("_")[0] + "_USDT"
    if not pair:
        return {"ok": False, "error": "pair boş", "pair": pair, "exchange": exchange_id}
    settings = profile_settings(risk_profile)
    timeout_env = "ASTROGATE_BINANCE_TR_TIMEOUT" if exchange_id == "binance_tr" else "ASTROGATE_GATE_TIMEOUT"
    client = make_public_client(exchange_id, timeout=safe_int(os.environ.get(timeout_env), 8 if exchange_id == "binance_tr" else 15))

    if exchange_id == "binance_tr":
        ticker = client.fetch_ticker_for_pair(pair)
        try:
            meta_payload = client.fetch_symbol_meta(pair)
        except Exception:
            meta_payload = {"exchange": "binance_tr", "currency_pair": pair, "trade_url": default_trade_url(pair, "binance_tr")}
    else:
        ticker_payload = client.get("/spot/tickers", params={"currency_pair": pair}, bucket="market")
        ticker = ticker_payload[0] if isinstance(ticker_payload, list) and ticker_payload else {}
        if not ticker:
            ticker = {"currency_pair": pair}
        try:
            meta_payload = client.get(f"/spot/currency_pairs/{pair}", bucket="market")
        except Exception:
            meta_payload = {}

    meta = normalize_pair_meta([meta_payload] if isinstance(meta_payload, dict) else [])
    quote = pair.rsplit("_", 1)[-1] if "_" in pair else default_quote
    item = build_universe([ticker], meta, [], min_quote_volume=0.0, limit=1, quote_assets=[quote])
    if item:
        item = item[0]
    else:
        item = {
            "exchange": exchange_id,
            "pair": pair,
            "quote_asset": quote,
            "base": pair.split("_")[0],
            "last_price": safe_float(ticker.get("last") or ticker.get("lastPrice"), 0.0),
            "quote_volume_24h": safe_float(ticker.get("quote_volume") or ticker.get("quoteVolume"), 0.0),
            "change_pct_24h": safe_float(ticker.get("change_percentage") or ticker.get("priceChangePercent"), 0.0),
            "trade_url": default_trade_url(pair, exchange_id),
        }
    features_by_tf: List[Dict[str, Any]] = []
    quality_flags: List[float] = []
    chart_df = pd.DataFrame()
    clean_intervals = [x for x in [str(v) for v in intervals] if x in {"15m", "1h", "4h", "1d"}] or ["15m", "1h", "4h", "1d"]
    for interval in clean_intervals:
        df = client.fetch_candles(pair, interval=interval, limit=int(candle_limit))
        if interval == "1h" or chart_df.empty:
            chart_df = df.copy()
        quality_flags.append(data_quality_report(df).get("score", 0.0))
        feat = compute_candle_features(df)
        feat["timeframe"] = interval
        features_by_tf.append(feat)
    row = _v64_merge_direct_features(pair, item, features_by_tf, clean_intervals, quality_flags)
    row["exchange"] = exchange_id
    row["quote_asset"] = quote
    if include_orderbook:
        try:
            book = client.fetch_order_book(pair, limit=60)
            candle_information_edge = safe_float(row.get("information_edge_score"), 45.0)
            candle_entropy_penalty = safe_float(row.get("entropy_penalty"), 12.0)
            row.update(parse_orderbook_metrics(book, safe_float(row.get("last_price"), 0.0)))
            if "book_information_edge_score" in row:
                row["information_edge_score"] = round(clamp(0.62 * candle_information_edge + 0.38 * safe_float(row.get("book_information_edge_score"), 45.0), 0, 100), 2)
                row["entropy_penalty"] = round(clamp(max(candle_entropy_penalty, safe_float(row.get("book_entropy_penalty"), 12.0)), 0, 55), 2)
        except Exception as exc:
            row["orderbook_error"] = str(exc)[:180]
            row["liquidity_score"] = infer_liquidity_from_volume(row)
    try:
        if "attach_positioning_snapshot" in globals():
            attach_positioning_snapshot(row, exchange_id=exchange_id, quote_asset=quote, deep=True)
    except Exception as exc:
        row["positioning_error"] = str(exc)[:220]
    regime = market_regime_from_rows([row])
    quant_regime = market_regime_from_context({"consensus": [row], "consensus_count": 1, "market_regime": regime}, {"summary_ready": True, "data_age_sec": 0})
    candidate = build_candidate(row, quant_regime, settings)
    PostScanMetaLearnerReranker().rerank([candidate])
    # compact chart payload
    chart = []
    if chart_df is not None and not chart_df.empty:
        sub = chart_df.tail(140)
        for _, rr in sub.iterrows():
            chart.append({"t": safe_int(rr.get("timestamp")), "o": safe_float(rr.get("open")), "h": safe_float(rr.get("high")), "l": safe_float(rr.get("low")), "c": safe_float(rr.get("close")), "v": safe_float(rr.get("quote_volume"))})
    return {"ok": True, "version": VERSION, "exchange": exchange_id, "quote_asset": quote, "pair": pair, "generated_at": utc_now_iso(), "api_base": getattr(client, "active_base", ""), "candidate": candidate, "row": {k: v for k, v in row.items() if k not in {"timeframe_harmony"}}, "timeframe_harmony": row.get("timeframe_harmony"), "chart": chart, "paper_only": True}
def candidates_to_csv(payload: Dict[str, Any]) -> str:  # type: ignore[override]
    rows = []
    for bucket, items in ((payload.get("candidates") or {}).items()):
        for c in items:
            metrics = c.get("metrics") or {}
            plan = c.get("trade_plan") or {}
            conf = c.get("confidence") or {}
            exp = c.get("expectancy") or {}
            gate = c.get("liquidity_gate") or {}
            meta = c.get("meta_learner") or {}
            rows.append({
                "bucket": bucket,
                "pair": c.get("pair"),
                "status": c.get("status"),
                "playbook": (c.get("playbook") or {}).get("name"),
                "playbook_key": (c.get("playbook") or {}).get("key"),
                "side": (c.get("trade_plan") or {}).get("side"),
                "final_score": c.get("final_score"),
                "meta_rank_score": meta.get("meta_rank_score", metrics.get("meta_rank_score")),
                "mtf_harmony_score": metrics.get("mtf_harmony_score"),
                "mtf_confluence_count": metrics.get("mtf_confluence_count"),
                "mtf_required_count": metrics.get("mtf_required_count"),
                "volume_profile_poc": metrics.get("volume_profile_poc"),
                "volume_profile_vah": metrics.get("volume_profile_vah"),
                "volume_profile_val": metrics.get("volume_profile_val"),
                "value_area_breakout_score": metrics.get("value_area_breakout_score"),
                "cumulative_delta_score": metrics.get("cumulative_delta_score"),
                "enhanced_spoofing_score": metrics.get("enhanced_spoofing_score"),
                "hmm_regime_label": metrics.get("hmm_regime_label"),
                "hmm_crash_prob": metrics.get("hmm_crash_prob"),
                "gnn_message_passing_score": metrics.get("gnn_message_passing_score"),
                "te_granger_hybrid": metrics.get("transfer_entropy_granger_hybrid_score"),
                "wyckoff_ai_label": metrics.get("wyckoff_ai_label"),
                "wyckoff_ai_confidence": metrics.get("wyckoff_ai_confidence"),
                "squeeze_divergence_confirmation_score": metrics.get("squeeze_divergence_confirmation_score"),
                "volatility_cluster_label": metrics.get("volatility_cluster_label"),
                "wyckoff_phase": metrics.get("current_wyckoff_phase"),
                "wyckoff_strength": metrics.get("wyckoff_strength_score"),
                "hidden_regime": metrics.get("hidden_regime_label"),
                "info_edge": metrics.get("information_edge_score"),
                "entropy_penalty": metrics.get("entropy_penalty"),
                "inventory_risk": metrics.get("inventory_risk_score"),
                "qubo_selected": (c.get("portfolio_optimizer") or {}).get("selected"),
                "qubo_weight_pct": (c.get("portfolio_optimizer") or {}).get("weight_pct"),
                "grade": c.get("grade"),
                "confidence_pct": conf.get("posterior_pct"),
                "confidence_interval": f"{conf.get('interval_low_pct')} - {conf.get('interval_high_pct')}",
                "expectancy_r": exp.get("expectancy_r"),
                "win_probability": exp.get("win_probability"),
                "liquidity_score": gate.get("liquidity_score"),
                "spread_bps": gate.get("spread_bps"),
                "hazard_score": metrics.get("hazard_score"),
                "trend_quality": metrics.get("trend_quality"),
                "signal_score": metrics.get("signal_score"),
                "entry_low": plan.get("entry_price_low"),
                "entry_high": plan.get("entry_price_high"),
                "stop_pct": plan.get("stop_pct"),
                "tp1_pct": plan.get("target_1_pct"),
                "tp2_pct": plan.get("target_2_pct"),
                "tp3_pct": plan.get("target_3_pct"),
                "unit_pct": plan.get("unit_pct"),
                "trade_url": c.get("trade_url"),
            })
    fields = list(rows[0].keys()) if rows else ["bucket", "pair", "status", "playbook", "playbook_key", "side", "final_score", "meta_rank_score", "mtf_harmony_score", "mtf_confluence_count", "volume_profile_poc", "volume_profile_vah", "volume_profile_val", "value_area_breakout_score", "cumulative_delta_score", "enhanced_spoofing_score", "hmm_regime_label", "hmm_crash_prob", "gnn_message_passing_score", "te_granger_hybrid", "wyckoff_ai_label", "wyckoff_ai_confidence", "squeeze_divergence_confirmation_score", "volatility_cluster_label", "confidence_pct", "expectancy_r", "liquidity_score"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return "\ufeff" + buf.getvalue()


# ---------------------------------------------------------------------------
# v6.5 PATCH: Net Positioning Intelligence (NPI)
# ---------------------------------------------------------------------------
# Purpose:
# - Distinguish healthy long/short position build from short-covering rallies,
#   long deleveraging, crowded long/short conditions and absorption traps.
# - Keep live derivatives calls limited to Pair Detail / deep direct-scan rows.
# - Fall back to spot-flow proxy when OI/funding/long-short data is unavailable.

VERSION = "v6.5.0-net-positioning-intelligence"
HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.5.0-net-positioning-intelligence/1.0"

_NPI_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_NPI_LOCK = threading.Lock()


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() not in {"0", "false", "no", "off", "hayir", "hayır"}


def _npi_ttl() -> int:
    return int(clamp(safe_float(os.environ.get("ASTROGATE_NPI_CACHE_TTL", 180), 180), 20, 900))


def _npi_timeout() -> float:
    return float(clamp(safe_float(os.environ.get("ASTROGATE_NPI_TIMEOUT", 2.5), 2.5), 0.8, 8.0))


def _cache_get(key: str, ttl: int) -> Optional[Dict[str, Any]]:
    now = time.time()
    with _NPI_LOCK:
        if key in _NPI_CACHE:
            ts, payload = _NPI_CACHE[key]
            if now - ts <= ttl:
                return copy.deepcopy(payload)
    return None


def _cache_set(key: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _NPI_LOCK:
        _NPI_CACHE[key] = (time.time(), copy.deepcopy(payload))
    return payload


def _http_get_json(url: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
    resp = requests.get(
        url,
        params={k: v for k, v in (params or {}).items() if v is not None},
        headers={"Accept": "application/json", "User-Agent": HEADERS.get("User-Agent", "astrogate")},
        timeout=float(timeout or _npi_timeout()),
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")
    return resp.json()


def _base_from_pair(pair: Any) -> str:
    raw = str(pair or "").upper().strip().replace("-", "_").replace("/", "_").replace(":", "_")
    raw = re.sub(r"[^A-Z0-9_]", "", raw)
    if not raw:
        return ""
    return raw.split("_")[0] if "_" in raw else raw[:-4] if raw.endswith("USDT") else raw


def _usdt_symbol_from_pair(pair: Any) -> Tuple[str, str]:
    base = _base_from_pair(pair)
    if not base or base in STABLE_BASES or base in {"TRY", "EUR", "USD"}:
        return "", ""
    return f"{base}USDT", f"{base}_USDT"


def _ratio_skew(ratio: Any) -> float:
    r = safe_float(ratio, 0.0)
    if r <= 0:
        return 0.0
    return round(clamp(100.0 * (r - 1.0) / (r + 1.0), -100.0, 100.0), 3)


def _series_values(items: Any, key: str) -> List[float]:
    vals: List[float] = []
    if isinstance(items, list):
        for row in items:
            if isinstance(row, dict):
                vals.append(safe_float(row.get(key), float("nan")))
    return [v for v in vals if math.isfinite(v)]


def _pct_change(values: List[float], periods: int = 1) -> Optional[float]:
    vals = [v for v in values if math.isfinite(v) and v != 0]
    if len(vals) <= periods:
        return None
    prev = vals[-1 - periods]
    if abs(prev) < 1e-12:
        return None
    return round(100.0 * (vals[-1] - prev) / abs(prev), 4)


def _zscore_last(values: List[float]) -> Optional[float]:
    vals = [v for v in values if math.isfinite(v)]
    if len(vals) < 5:
        return None
    arr = np.asarray(vals[-48:], dtype=float)
    mu = float(np.nanmean(arr))
    sig = float(np.nanstd(arr))
    if not math.isfinite(sig) or sig < 1e-12:
        return 0.0
    return round((float(arr[-1]) - mu) / sig, 4)


def _latest_dict(items: Any) -> Dict[str, Any]:
    if isinstance(items, list) and items:
        return items[-1] if isinstance(items[-1], dict) else {}
    if isinstance(items, dict):
        return items
    return {}


def fetch_binance_usdm_positioning(pair: Any, timeout: Optional[float] = None) -> Dict[str, Any]:
    symbol, contract = _usdt_symbol_from_pair(pair)
    if not symbol:
        return {"available": False, "source": "binance_usdm_public", "reason": "no_usdt_perp_symbol"}
    key = f"binance_usdm:{symbol}"
    cached = _cache_get(key, _npi_ttl())
    if cached is not None:
        return cached
    base = "https://fapi.binance.com"
    out: Dict[str, Any] = {
        "available": False,
        "source": "binance_usdm_public",
        "symbol": symbol,
        "contract": contract,
        "source_layers": [],
        "errors": [],
        "fetched_at": utc_now_iso(),
    }
    t = timeout or _npi_timeout()
    try:
        oi_now = _http_get_json(base + "/fapi/v1/openInterest", {"symbol": symbol}, t)
        out["open_interest"] = safe_float((oi_now or {}).get("openInterest"), 0.0)
        out["source_layers"].append("open_interest")
        out["available"] = out["open_interest"] > 0
    except Exception as exc:
        out["errors"].append("open_interest:" + str(exc)[:120])
        return _cache_set(key, out)
    period = str(os.environ.get("ASTROGATE_NPI_PERIOD", "15m") or "15m")
    try:
        hist = _http_get_json(base + "/futures/data/openInterestHist", {"symbol": symbol, "period": period, "limit": 32}, t)
        oi_vals = _series_values(hist, "sumOpenInterest")
        oi_value_vals = _series_values(hist, "sumOpenInterestValue")
        out["oi_change_15m_pct"] = _pct_change(oi_vals, 1)
        out["oi_change_1h_pct"] = _pct_change(oi_vals, 4 if period == "15m" else 1)
        out["oi_zscore"] = _zscore_last(oi_vals)
        if oi_value_vals:
            out["open_interest_value"] = round(oi_value_vals[-1], 3)
            out["oi_value_change_1h_pct"] = _pct_change(oi_value_vals, 4 if period == "15m" else 1)
        out["source_layers"].append("oi_history")
    except Exception as exc:
        out["errors"].append("oi_history:" + str(exc)[:120])
    try:
        prem = _http_get_json(base + "/fapi/v1/premiumIndex", {"symbol": symbol}, t)
        mark = safe_float((prem or {}).get("markPrice"), 0.0)
        index = safe_float((prem or {}).get("indexPrice"), 0.0)
        if index > 0 and mark > 0:
            out["basis_pct"] = round(100.0 * (mark - index) / index, 5)
        out["mark_price"] = mark or None
        out["index_price"] = index or None
        if (prem or {}).get("lastFundingRate") is not None:
            out["funding_rate"] = safe_float((prem or {}).get("lastFundingRate"), 0.0)
        out["source_layers"].append("premium_basis")
    except Exception as exc:
        out["errors"].append("premium:" + str(exc)[:120])
    try:
        funding = _http_get_json(base + "/fapi/v1/fundingRate", {"symbol": symbol, "limit": 24}, t)
        fvals = _series_values(funding, "fundingRate")
        if fvals:
            out["funding_rate"] = fvals[-1]
            bps = [v * 10000.0 for v in fvals]
            out["funding_bps"] = round(bps[-1], 4)
            out["funding_z"] = _zscore_last(bps)
        out["source_layers"].append("funding_history")
    except Exception as exc:
        out["errors"].append("funding:" + str(exc)[:120])
    for endpoint, layer, ratio_key in [
        ("/futures/data/topLongShortPositionRatio", "top_position_lsr", "top_position_long_short_ratio"),
        ("/futures/data/topLongShortAccountRatio", "top_account_lsr", "top_account_long_short_ratio"),
        ("/futures/data/globalLongShortAccountRatio", "global_account_lsr", "global_account_long_short_ratio"),
        ("/futures/data/takerlongshortRatio", "taker_flow", "taker_buy_sell_ratio"),
    ]:
        try:
            data = _http_get_json(base + endpoint, {"symbol": symbol, "period": period, "limit": 30}, t)
            last = _latest_dict(data)
            ratio = safe_float(last.get("longShortRatio") if "LongShort" in endpoint else last.get("buySellRatio"), 0.0)
            if ratio > 0:
                out[ratio_key] = ratio
                out[ratio_key.replace("ratio", "skew")] = _ratio_skew(ratio)
            out["source_layers"].append(layer)
        except Exception as exc:
            out["errors"].append(layer + ":" + str(exc)[:120])
    fields = [
        "open_interest", "oi_change_1h_pct", "funding_rate", "basis_pct",
        "top_position_long_short_ratio", "global_account_long_short_ratio", "taker_buy_sell_ratio",
    ]
    coverage = sum(1 for f in fields if out.get(f) is not None) / float(len(fields))
    out["source_quality"] = round(clamp(100.0 * coverage, 0, 100), 2)
    out["available"] = bool(out.get("open_interest") or out.get("oi_change_1h_pct") is not None)
    return _cache_set(key, out)


def fetch_gate_usdt_futures_positioning(pair: Any, timeout: Optional[float] = None) -> Dict[str, Any]:
    _symbol, contract = _usdt_symbol_from_pair(pair)
    if not contract:
        return {"available": False, "source": "gate_usdt_futures_public", "reason": "no_usdt_contract"}
    key = f"gate_usdt_futures:{contract}"
    cached = _cache_get(key, _npi_ttl())
    if cached is not None:
        return cached
    out: Dict[str, Any] = {
        "available": False,
        "source": "gate_usdt_futures_public",
        "symbol": contract.replace("_", ""),
        "contract": contract,
        "source_layers": [],
        "errors": [],
        "fetched_at": utc_now_iso(),
    }
    t = timeout or _npi_timeout()
    base = str(os.environ.get("ASTROGATE_GATE_FUTURES_BASE", "https://api.gateio.ws/api/v4")).rstrip("/")
    try:
        c = _http_get_json(base + f"/futures/usdt/contracts/{contract}", None, t)
        if isinstance(c, dict):
            out["open_interest"] = safe_float(c.get("open_interest") or c.get("open_interest_size"), 0.0)
            out["open_interest_value"] = safe_float(c.get("open_interest_usd") or c.get("open_interest_value"), 0.0) or None
            out["funding_rate"] = safe_float(c.get("funding_rate") or c.get("funding_rate_indicative"), 0.0)
            mark = safe_float(c.get("mark_price"), 0.0)
            index = safe_float(c.get("index_price"), 0.0)
            if mark > 0 and index > 0:
                out["basis_pct"] = round(100.0 * (mark - index) / index, 5)
            out["source_layers"].append("contract")
            out["available"] = bool(out.get("open_interest") or out.get("funding_rate") is not None)
    except Exception as exc:
        out["errors"].append("contract:" + str(exc)[:120])
        return _cache_set(key, out)
    try:
        stats = _http_get_json(base + "/futures/usdt/contract_stats", {"contract": contract, "interval": "15m", "limit": 32}, t)
        rows = stats if isinstance(stats, list) else []
        oi_vals = _series_values(rows, "open_interest") or _series_values(rows, "open_interest_size")
        if oi_vals:
            out["oi_change_15m_pct"] = _pct_change(oi_vals, 1)
            out["oi_change_1h_pct"] = _pct_change(oi_vals, 4)
            out["oi_zscore"] = _zscore_last(oi_vals)
        last = _latest_dict(rows)
        # Gate contract stats fields differ by deployment; parse defensively.
        for src_key, dst_key in [
            ("top_lsr_size", "top_position_long_short_ratio"),
            ("top_lsr_account", "top_account_long_short_ratio"),
            ("lsr_taker", "taker_buy_sell_ratio"),
            ("long_short_ratio", "global_account_long_short_ratio"),
        ]:
            if last.get(src_key) is not None:
                ratio = safe_float(last.get(src_key), 0.0)
                if ratio > 0:
                    out[dst_key] = ratio
                    out[dst_key.replace("ratio", "skew")] = _ratio_skew(ratio)
        out["source_layers"].append("contract_stats")
    except Exception as exc:
        out["errors"].append("contract_stats:" + str(exc)[:120])
    fields = ["open_interest", "oi_change_1h_pct", "funding_rate", "basis_pct", "taker_buy_sell_ratio"]
    coverage = sum(1 for f in fields if out.get(f) is not None) / float(len(fields))
    out["source_quality"] = round(clamp(100.0 * coverage, 0, 100), 2)
    return _cache_set(key, out)


def fetch_derivatives_positioning(pair: Any, exchange_id: Any = "", quote_asset: Any = "") -> Dict[str, Any]:
    if not _env_bool("ASTROGATE_NPI_LIVE_DERIVATIVES", True):
        return {"available": False, "source": "disabled", "reason": "ASTROGATE_NPI_LIVE_DERIVATIVES=0", "source_quality": 0.0}
    exch = normalize_direct_exchange(exchange_id or "gateio")
    errors: List[str] = []
    order = ["binance", "gate"] if exch == "binance_tr" else ["gate", "binance"]
    for source in order:
        try:
            snap = fetch_binance_usdm_positioning(pair) if source == "binance" else fetch_gate_usdt_futures_positioning(pair)
            if snap.get("available") and safe_float(snap.get("source_quality"), 0.0) >= 15.0:
                return snap
            errors.extend([str(x) for x in (snap.get("errors") or [])[:3]])
        except Exception as exc:
            errors.append(f"{source}:{str(exc)[:120]}")
    return {"available": False, "source": "derivatives_unavailable", "source_quality": 0.0, "errors": errors[:6]}


def attach_positioning_snapshot(row: Dict[str, Any], exchange_id: Any = "", quote_asset: Any = "", deep: bool = False) -> Dict[str, Any]:
    pair = row.get("pair") or row.get("currency_pair") or ""
    if not pair:
        return row
    try:
        snap = fetch_derivatives_positioning(pair, exchange_id=exchange_id or row.get("exchange"), quote_asset=quote_asset or row.get("quote_asset"))
    except Exception as exc:
        snap = {"available": False, "source": "snapshot_error", "source_quality": 0.0, "errors": [str(exc)[:180]]}
    row["positioning_snapshot"] = snap
    row["positioning_source"] = snap.get("source")
    row["positioning_source_quality"] = snap.get("source_quality", 0.0)
    return row


def _component_unit(value: float, scale: float = 50.0) -> float:
    return clamp(value / max(1e-9, scale), -1.0, 1.0)


def _sign_from_return(ret: float, deadband: float = 0.08) -> float:
    if ret > deadband:
        return 1.0
    if ret < -deadband:
        return -1.0
    return 0.0


def _spot_proxy_positioning_components(row: Dict[str, Any]) -> Dict[str, float]:
    ret = safe_float(row.get("ret_4_pct"), safe_float(row.get("ret_1_pct"), safe_float(row.get("change_pct_24h"), 0.0)))
    cvd = _component_unit(safe_float(row.get("cumulative_delta_score"), 50.0) - 50.0, 50.0)
    ofi = _component_unit(safe_float(row.get("order_flow_imbalance_score"), 50.0) - 50.0, 50.0)
    graph_pressure = _component_unit(safe_float(row.get("graph_pressure_score"), 50.0) - 50.0, 50.0)
    mtf = _component_unit(safe_float(row.get("mtf_long_score"), 50.0) - safe_float(row.get("mtf_short_score"), 50.0), 100.0)
    trend = _component_unit(safe_float(row.get("trend_quality"), 50.0) - 50.0, 50.0)
    hazard = _component_unit(safe_float(row.get("hazard_score"), 50.0) - 50.0, 50.0)
    book_pressure = clamp(0.50 * cvd + 0.25 * ofi + 0.25 * graph_pressure, -1.0, 1.0)
    price_unit = math.tanh(ret / 6.0)
    raw = clamp(0.32 * price_unit + 0.27 * book_pressure + 0.18 * mtf + 0.12 * trend - 0.11 * hazard, -1.0, 1.0)
    vol_ratio = safe_float(row.get("volume_ratio"), 1.0)
    spoof = safe_float(row.get("enhanced_spoofing_score"), safe_float(row.get("graph_spoofing_risk"), 45.0))
    volume_heat = clamp((vol_ratio - 1.0) / 4.0, 0.0, 1.0)
    crowd = clamp(100.0 * (0.38 * abs(raw) + 0.28 * volume_heat + 0.20 * max(0.0, (spoof - 55.0) / 45.0) + 0.14 * max(0.0, hazard)), 0, 100)
    return {"ret": ret, "raw": raw, "book_pressure": book_pressure, "crowding": crowd}


def compute_net_positioning(row: Dict[str, Any], candidate: Optional[Dict[str, Any]] = None, playbook: Optional[Dict[str, Any]] = None, settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    row = row or {}
    candidate = candidate or {}
    playbook = playbook or candidate.get("playbook") or {}
    pair = str(row.get("pair") or row.get("currency_pair") or candidate.get("pair") or "")
    snap = row.get("positioning_snapshot") or {}
    ret = safe_float(row.get("ret_4_pct"), safe_float(row.get("ret_1_pct"), safe_float(row.get("change_pct_24h"), 0.0)))
    price_sign = _sign_from_return(ret)
    mtf_long = safe_float(row.get("mtf_long_score"), safe_float((candidate.get("metrics") or {}).get("mtf_long_score"), 50.0))
    mtf_short = safe_float(row.get("mtf_short_score"), safe_float((candidate.get("metrics") or {}).get("mtf_short_score"), 50.0))
    mtf_tilt = _component_unit(mtf_long - mtf_short, 100.0)
    vp = _component_unit(safe_float(row.get("value_area_breakout_score"), 50.0) - 50.0, 50.0)
    spoof = safe_float(row.get("enhanced_spoofing_score"), safe_float(row.get("graph_spoofing_risk"), 45.0))
    source_quality = safe_float(snap.get("source_quality"), 0.0) if isinstance(snap, dict) else 0.0
    has_deriv = bool(isinstance(snap, dict) and snap.get("available") and source_quality >= 15.0)
    notes: List[str] = []
    no_trade: List[str] = []
    if has_deriv:
        oi_delta = safe_float(snap.get("oi_change_1h_pct"), safe_float(snap.get("oi_change_15m_pct"), 0.0))
        oi_z = safe_float(snap.get("oi_zscore"), 0.0)
        taker_skew = safe_float(snap.get("taker_buy_sell_skew"), 0.0) / 100.0
        top_pos = safe_float(snap.get("top_position_long_short_skew"), safe_float(snap.get("top_account_long_short_skew"), 0.0)) / 100.0
        global_acct = safe_float(snap.get("global_account_long_short_skew"), 0.0) / 100.0
        funding_bps = safe_float(snap.get("funding_bps"), safe_float(snap.get("funding_rate"), 0.0) * 10000.0)
        funding_pressure = math.tanh(funding_bps / 7.0)
        basis_pressure = math.tanh(safe_float(snap.get("basis_pct"), 0.0) / 0.35)
        if price_sign == 0.0:
            price_sign = 1.0 if taker_skew > 0.08 else -1.0 if taker_skew < -0.08 else 0.0
        directional_oi = price_sign * math.tanh(oi_delta / 3.0)
        raw = clamp(0.28 * directional_oi + 0.22 * taker_skew + 0.16 * top_pos + 0.12 * global_acct + 0.10 * funding_pressure + 0.06 * basis_pressure + 0.06 * clamp(0.55 * mtf_tilt + 0.45 * vp, -1, 1), -1.0, 1.0)
        bias = round(100.0 * math.tanh(1.20 * raw), 2)
        crowding = round(clamp(100.0 * (0.30 * abs(top_pos) + 0.25 * abs(funding_pressure) + 0.20 * abs(basis_pressure) + 0.15 * min(1.0, abs(oi_z) / 2.5) + 0.10 * max(0.0, (spoof - 55.0) / 45.0)), 0, 100), 2)
        confidence = round(clamp(32.0 + 0.62 * source_quality + 10.0 * min(1.0, len(snap.get("source_layers") or []) / 6.0), 0, 96), 2)
        if bias > 15 and oi_delta > 0 and taker_skew >= -0.05:
            notes.append("Fiyat/flow ile OI aynı yönde long build ihtimali")
        if bias < -15 and oi_delta > 0 and taker_skew <= 0.05:
            notes.append("Fiyat/flow ile OI aynı yönde short build ihtimali")
    else:
        proxy = _spot_proxy_positioning_components(row)
        raw = proxy["raw"]
        bias = round(100.0 * math.tanh(1.05 * raw), 2)
        crowding = round(proxy["crowding"], 2)
        confidence = round(clamp(26.0 + 0.18 * safe_float((row.get("data_quality") or {}).get("score"), 80.0) + 0.12 * safe_float(row.get("liquidity_score"), 45.0), 20, 58), 2)
        oi_delta = 0.0
        oi_z = 0.0
        funding_bps = 0.0
        basis_pressure = 0.0
        taker_skew = proxy["book_pressure"]
        top_pos = 0.0
        global_acct = 0.0
        notes.append("Derivatives OI/funding verisi yok; spot-flow proxy kullanıldı")
    # Regime classification
    regime_key = "neutral_positioning"
    regime_label = "Neutral Positioning"
    if bias > 65 and crowding >= 58:
        regime_key, regime_label = "crowded_long", "Crowded Long"
    elif bias < -65 and crowding >= 58:
        regime_key, regime_label = "crowded_short", "Crowded Short"
    elif has_deriv and ret > 0.15 and oi_delta < -0.20:
        regime_key, regime_label = "short_covering_rally", "Short Covering Rally"
    elif has_deriv and ret < -0.15 and oi_delta < -0.20:
        regime_key, regime_label = "long_deleveraging", "Long Deleveraging"
    elif bias > 18 and (not has_deriv or oi_delta >= -0.05):
        regime_key, regime_label = "healthy_long_build", "Healthy Long Build"
    elif bias < -18 and (not has_deriv or oi_delta >= -0.05):
        regime_key, regime_label = "healthy_short_build", "Healthy Short Build"
    if abs(ret) < 0.35 and (has_deriv and oi_delta > 0.35) and spoof >= 70:
        regime_key, regime_label = "absorption_trap", "Absorption Trap"
    key = str(playbook.get("key") or "")
    side = str((playbook.get("side") or (candidate.get("trade_plan") or {}).get("side") or "")).lower()
    is_short_setup = key == "wyckoff_distribution" or "short" in side
    long_crowding = round(max(0.0, bias) * crowding / 100.0, 2)
    short_crowding = round(max(0.0, -bias) * crowding / 100.0, 2)
    long_squeeze_edge = round(clamp(0.55 * short_crowding + 0.25 * max(0.0, vp * 100.0) + 0.20 * max(0.0, mtf_tilt * 100.0), 0, 100), 2)
    short_flush_risk = round(clamp(0.55 * long_crowding + 0.20 * max(0.0, -mtf_tilt * 100.0) + 0.15 * max(0.0, (spoof - 55.0)) + 0.10 * max(0.0, safe_float(row.get("hazard_score"), 50.0) - 50.0), 0, 100), 2)
    alignment = 0.0
    if is_short_setup:
        if -58 <= bias <= -10 and crowding < 66:
            alignment = 0.85
        elif regime_key == "crowded_long":
            alignment = 0.62
        elif regime_key == "crowded_short":
            alignment = -0.85
        elif bias > 35:
            alignment = -0.45
    else:
        if 10 <= bias <= 58 and crowding < 66:
            alignment = 0.85
        elif regime_key == "crowded_short" and key in set(WYCKOFF_STRATEGY_KEYS) | {"mean_reversion", "squeeze_breakout"}:
            alignment = 0.64
        elif regime_key == "crowded_long":
            alignment = -0.85
        elif bias < -35:
            alignment = -0.48
    if regime_key == "absorption_trap":
        alignment -= 0.35
    conf_factor = confidence / 100.0
    score_adj = round(clamp(8.5 * alignment * conf_factor, -10.0, 10.0), 2)
    same_side_crowding = short_crowding if is_short_setup else long_crowding
    adverse_side = max(0.0, bias) if is_short_setup else max(0.0, -bias)
    hazard_adj = round(clamp((0.12 * same_side_crowding) + (0.08 * adverse_side) - (3.5 if alignment > 0.45 else 0.0) + (7.5 if regime_key == "absorption_trap" else 0.0), -6.0, 16.0), 2)
    if same_side_crowding >= 62:
        no_trade.append(f"NPI aynı taraf kalabalık riski yüksek: {same_side_crowding:.1f}")
    if alignment <= -0.65:
        no_trade.append(f"NPI setup yönüyle uyumsuz: {bias:.1f}")
    if regime_key == "absorption_trap":
        no_trade.append("NPI absorption trap / OI birikimi + spoofing riski")
    if confidence < 35:
        notes.append("NPI güveni düşük; final skora etkisi sınırlı tutuldu")
    return {
        "pair": pair,
        "source": (snap or {}).get("source", "spot_flow_proxy") if isinstance(snap, dict) else "spot_flow_proxy",
        "source_quality": round(source_quality, 2),
        "source_layers": list((snap or {}).get("source_layers") or [])[:8] if isinstance(snap, dict) else [],
        "data_available": bool(has_deriv),
        "positioning_confidence": confidence,
        "net_positioning_bias": bias,
        "positioning_side": "long_bias" if bias > 10 else "short_bias" if bias < -10 else "neutral",
        "positioning_regime": regime_key,
        "positioning_regime_label": regime_label,
        "crowding_risk": crowding,
        "long_crowding": long_crowding,
        "short_crowding": short_crowding,
        "long_squeeze_edge": long_squeeze_edge,
        "short_flush_risk": short_flush_risk,
        "oi_change_15m_pct": (snap or {}).get("oi_change_15m_pct") if isinstance(snap, dict) else None,
        "oi_change_1h_pct": (snap or {}).get("oi_change_1h_pct") if isinstance(snap, dict) else None,
        "oi_zscore": (snap or {}).get("oi_zscore") if isinstance(snap, dict) else None,
        "open_interest": (snap or {}).get("open_interest") if isinstance(snap, dict) else None,
        "open_interest_value": (snap or {}).get("open_interest_value") if isinstance(snap, dict) else None,
        "funding_rate": (snap or {}).get("funding_rate") if isinstance(snap, dict) else None,
        "funding_bps": round(funding_bps, 4),
        "funding_pressure_score": round(50.0 + 50.0 * math.tanh(funding_bps / 7.0), 2),
        "basis_pct": (snap or {}).get("basis_pct") if isinstance(snap, dict) else None,
        "top_position_skew": round(top_pos * 100.0, 2),
        "global_account_skew": round(global_acct * 100.0, 2),
        "taker_flow_skew": round(taker_skew * 100.0, 2),
        "positioning_alignment": round(alignment, 3),
        "score_adjustment": score_adj,
        "hazard_adjustment": hazard_adj,
        "no_trade_reasons": no_trade[:4],
        "notes": notes[:5],
    }


_V650_ORIG_BUILD_CANDIDATE = build_candidate


def _adjust_status_with_positioning(candidate: Dict[str, Any], settings: Dict[str, Any], npi: Dict[str, Any]) -> str:
    status = str(candidate.get("status") or "")
    if status == "UZAK DUR":
        return status
    final = safe_float(candidate.get("final_score"), 0.0)
    conf = safe_float((candidate.get("confidence") or {}).get("posterior_pct"), 0.0)
    hazard = safe_float((candidate.get("metrics") or {}).get("hazard_score"), 50.0)
    gate_ok = bool((candidate.get("liquidity_gate") or {}).get("passed", True))
    playbook = candidate.get("playbook") or {}
    key = str(playbook.get("key") or "")
    is_short_setup = key == "wyckoff_distribution" or "short" in str((candidate.get("trade_plan") or {}).get("side") or "").lower()
    ready_label = "SHORT ADAYI" if is_short_setup else "AL ADAYI"
    align = safe_float(npi.get("positioning_alignment"), 0.0)
    same_side = safe_float(npi.get("short_crowding" if is_short_setup else "long_crowding"), 0.0)
    if same_side >= 70 or safe_float(npi.get("hazard_adjustment"), 0.0) >= 12.0:
        return "TEYİT BEKLE" if status in {"AL ADAYI", "SHORT ADAYI", "TEYİT BEKLE", "İZLE"} else status
    if align <= -0.70 and status in {"AL ADAYI", "SHORT ADAYI"}:
        return "TEYİT BEKLE"
    if hazard >= safe_float(settings.get("max_hazard"), 68.0) + 12.0 and not is_short_setup:
        return "RİSK AZALT"
    if status in {"TEYİT BEKLE", "İZLE", "NÖTR"} and gate_ok and align >= 0.30 and final >= safe_float(settings.get("min_score"), 67.0) + 7.0 and conf >= 58.0:
        return ready_label
    return status


def build_candidate(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    candidate = _V650_ORIG_BUILD_CANDIDATE(row, regime, settings)
    npi = compute_net_positioning(row, candidate, candidate.get("playbook") or {}, settings)
    metrics = candidate.setdefault("metrics", {})
    candidate["positioning"] = npi
    candidate["final_score_before_positioning"] = candidate.get("final_score")
    candidate["positioning_alignment_score"] = npi.get("positioning_alignment")
    metrics["hazard_score_before_positioning"] = metrics.get("hazard_score")
    metrics.update({
        "net_positioning_bias": npi.get("net_positioning_bias"),
        "positioning_confidence": npi.get("positioning_confidence"),
        "crowding_risk": npi.get("crowding_risk"),
        "long_squeeze_edge": npi.get("long_squeeze_edge"),
        "short_flush_risk": npi.get("short_flush_risk"),
        "positioning_alignment": npi.get("positioning_alignment"),
        "positioning_regime": npi.get("positioning_regime"),
        "positioning_regime_label": npi.get("positioning_regime_label"),
        "oi_change_15m_pct": npi.get("oi_change_15m_pct"),
        "oi_change_1h_pct": npi.get("oi_change_1h_pct"),
        "oi_zscore": npi.get("oi_zscore"),
        "funding_rate": npi.get("funding_rate"),
        "funding_bps": npi.get("funding_bps"),
        "basis_pct": npi.get("basis_pct"),
        "top_position_skew": npi.get("top_position_skew"),
        "global_account_skew": npi.get("global_account_skew"),
        "taker_flow_skew": npi.get("taker_flow_skew"),
    })
    candidate["final_score"] = round(clamp(safe_float(candidate.get("final_score"), 0.0) + safe_float(npi.get("score_adjustment"), 0.0), 0, 100), 2)
    candidate["grade"] = score_grade(candidate["final_score"])
    metrics["hazard_score"] = round(clamp(safe_float(metrics.get("hazard_score"), 50.0) + safe_float(npi.get("hazard_adjustment"), 0.0), 0, 100), 2)
    no_trade = list(candidate.get("no_trade_reasons") or [])
    for reason in npi.get("no_trade_reasons") or []:
        if reason not in no_trade:
            no_trade.append(reason)
    candidate["no_trade_reasons"] = no_trade[:10]
    exp = candidate.setdefault("explainability", {})
    if safe_float(npi.get("positioning_alignment"), 0.0) > 0.35:
        exp.setdefault("positive", []).insert(0, {"label": "NPI", "value": npi.get("net_positioning_bias"), "note": npi.get("positioning_regime_label")})
    elif safe_float(npi.get("positioning_alignment"), 0.0) < -0.35:
        exp.setdefault("negative", []).insert(0, {"label": "NPI", "value": npi.get("net_positioning_bias"), "note": npi.get("positioning_regime_label")})
    exp["positive"] = exp.get("positive", [])[:8]
    exp["negative"] = exp.get("negative", [])[:8]
    plan = candidate.setdefault("trade_plan", {})
    confirmations = list(plan.get("confirmations") or [])
    if npi.get("positioning_regime_label") and safe_float(npi.get("positioning_confidence"), 0.0) >= 35:
        confirmations.append(f"NPI {npi.get('positioning_regime_label')}: bias {safe_float(npi.get('net_positioning_bias')):.1f}, crowd {safe_float(npi.get('crowding_risk')):.1f}")
    plan["confirmations"] = confirmations[:8]
    inv = str(plan.get("invalidation") or "")
    add_inv = " NPI kalabalık taraf riski 70+ veya positioning alignment negatife dönerse setup teyidi düşer."
    if "NPI" not in inv:
        plan["invalidation"] = (inv + add_inv).strip()
    tags = list(candidate.get("tags") or [])
    tags.insert(0, str(npi.get("positioning_regime_label") or "NPI"))
    candidate["tags"] = list(dict.fromkeys([t for t in tags if t]))[:6]
    candidate["status_before_positioning"] = candidate.get("status")
    candidate["status"] = _adjust_status_with_positioning(candidate, settings, npi)
    return candidate


def build_market_positioning_intelligence(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = [c.get("positioning") or {} for c in candidates if isinstance(c, dict) and c.get("positioning")]
    if not rows:
        return {"available": False, "note": "NPI henüz aday verisi üretmedi."}
    def avg(key: str, default: float = 0.0) -> float:
        vals = [safe_float(r.get(key), float("nan")) for r in rows]
        vals = [v for v in vals if math.isfinite(v)]
        return round(float(np.mean(vals)), 2) if vals else default
    regime_counts: Dict[str, int] = {}
    for r in rows:
        label = str(r.get("positioning_regime_label") or r.get("positioning_regime") or "Neutral")
        regime_counts[label] = regime_counts.get(label, 0) + 1
    def top(filter_fn, sort_key, limit=8):
        vals = [c for c in candidates if c.get("positioning") and filter_fn(c.get("positioning") or {})]
        vals.sort(key=lambda c: sort_key(c.get("positioning") or {}), reverse=True)
        return [{"pair": c.get("pair"), "bias": (c.get("positioning") or {}).get("net_positioning_bias"), "crowding": (c.get("positioning") or {}).get("crowding_risk"), "regime": (c.get("positioning") or {}).get("positioning_regime_label"), "score": c.get("final_score")} for c in vals[:limit]]
    avg_bias = avg("net_positioning_bias")
    note = "Long tarafı baskın." if avg_bias > 12 else "Short tarafı baskın." if avg_bias < -12 else "Net pozisyonlanma nötr/karışık."
    return {
        "available": True,
        "avg_net_positioning_bias": avg_bias,
        "avg_crowding_risk": avg("crowding_risk"),
        "avg_positioning_confidence": avg("positioning_confidence"),
        "avg_long_squeeze_edge": avg("long_squeeze_edge"),
        "avg_short_flush_risk": avg("short_flush_risk"),
        "derivatives_coverage_pct": round(100.0 * sum(1 for r in rows if r.get("data_available")) / max(1, len(rows)), 2),
        "regime_distribution": regime_counts,
        "top_long_build": top(lambda r: safe_float(r.get("net_positioning_bias")) > 12, lambda r: safe_float(r.get("net_positioning_bias"))),
        "top_short_build": top(lambda r: safe_float(r.get("net_positioning_bias")) < -12, lambda r: -safe_float(r.get("net_positioning_bias"))),
        "crowded_long": top(lambda r: safe_float(r.get("net_positioning_bias")) > 55 and safe_float(r.get("crowding_risk")) > 50, lambda r: safe_float(r.get("long_crowding"))),
        "crowded_short": top(lambda r: safe_float(r.get("net_positioning_bias")) < -55 and safe_float(r.get("crowding_risk")) > 50, lambda r: safe_float(r.get("short_crowding"))),
        "squeeze_watch": top(lambda r: safe_float(r.get("long_squeeze_edge")) > 55 or safe_float(r.get("short_flush_risk")) > 55, lambda r: max(safe_float(r.get("long_squeeze_edge")), safe_float(r.get("short_flush_risk")))),
        "note": note + " NPI OI/funding/LSR varsa türev verisiyle, yoksa spot-flow proxy ile hesaplanır.",
    }


_V650_ORIG_BUILD_ADVANCED = build_advanced_quant_intelligence


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _V650_ORIG_BUILD_ADVANCED(candidates, portfolio)
    out["net_positioning"] = build_market_positioning_intelligence(candidates)
    if out.get("note"):
        out["note"] = str(out.get("note")) + " Net Positioning Intelligence layer aktif."
    else:
        out["note"] = "Advanced quant + Net Positioning Intelligence layer aktif."
    return out


_V650_ORIG_BUILD_TERMINAL = build_quant_terminal


def build_quant_terminal(summary: Optional[Dict[str, Any]] = None, health: Optional[Dict[str, Any]] = None, risk_profile: str = "balanced", min_score: Optional[float] = None, max_hazard: Optional[float] = None, min_liquidity: Optional[float] = None, limit: int = 18, **_ignored: Any) -> Dict[str, Any]:  # type: ignore[override]
    out = _V650_ORIG_BUILD_TERMINAL(summary, health, risk_profile=risk_profile, min_score=min_score, max_hazard=max_hazard, min_liquidity=min_liquidity, limit=limit, **_ignored)
    candidates: List[Dict[str, Any]] = []
    for items in (out.get("candidates") or {}).values():
        candidates.extend(items or [])
    for c in out.get("top_candidates") or []:
        if not any(x.get("pair") == c.get("pair") for x in candidates):
            candidates.append(c)
    npi = build_market_positioning_intelligence(candidates)
    out["market_positioning_intelligence"] = npi
    out.setdefault("advanced_quant_intelligence", {})["net_positioning"] = npi
    out["version"] = VERSION
    return out


_V650_ORIG_CANDIDATES_TO_CSV = candidates_to_csv


def candidates_to_csv(payload: Dict[str, Any]) -> str:  # type: ignore[override]
    base_text = _V650_ORIG_CANDIDATES_TO_CSV(payload)
    try:
        reader = csv.DictReader(io.StringIO(base_text))
        rows = list(reader)
        fields = list(reader.fieldnames or [])
        extras = [
            "net_positioning_bias", "positioning_regime", "positioning_confidence", "crowding_risk",
            "long_squeeze_edge", "short_flush_risk", "oi_change_15m_pct", "oi_change_1h_pct",
            "funding_rate", "funding_bps", "basis_pct", "top_position_skew", "global_account_skew",
            "taker_flow_skew", "positioning_alignment", "positioning_source", "positioning_data_available",
        ]
        for e in extras:
            if e not in fields:
                fields.append(e)
        lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for bucket, items in ((payload.get("candidates") or {}).items()):
            for c in items or []:
                lookup[(str(bucket), str(c.get("pair") or ""))] = c
        for row in rows:
            c = lookup.get((str(row.get("bucket") or ""), str(row.get("pair") or ""))) or {}
            n = c.get("positioning") or {}
            row.update({
                "net_positioning_bias": n.get("net_positioning_bias"),
                "positioning_regime": n.get("positioning_regime_label") or n.get("positioning_regime"),
                "positioning_confidence": n.get("positioning_confidence"),
                "crowding_risk": n.get("crowding_risk"),
                "long_squeeze_edge": n.get("long_squeeze_edge"),
                "short_flush_risk": n.get("short_flush_risk"),
                "oi_change_15m_pct": n.get("oi_change_15m_pct"),
                "oi_change_1h_pct": n.get("oi_change_1h_pct"),
                "funding_rate": n.get("funding_rate"),
                "funding_bps": n.get("funding_bps"),
                "basis_pct": n.get("basis_pct"),
                "top_position_skew": n.get("top_position_skew"),
                "global_account_skew": n.get("global_account_skew"),
                "taker_flow_skew": n.get("taker_flow_skew"),
                "positioning_alignment": n.get("positioning_alignment"),
                "positioning_source": n.get("source"),
                "positioning_data_available": n.get("data_available"),
            })
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue()
    except Exception:
        return base_text

# ---------------------------------------------------------------------------
# v6.5.1 PATCH: Bayesian Decision Fusion + Microstructure Reliability Guards
# ---------------------------------------------------------------------------
# This patch addresses the quant-review findings shipped with the Colab notebook:
# - hard vetoes are replaced by probabilistic log-odds fusion, except true data
#   integrity/execution-failure gates;
# - snapshot-only orderbook wall/asymmetry is no longer treated as real spoofing;
# - missing orderbook/order-flow data is marked explicitly instead of silently
#   injecting neutral 50 scores;
# - thresholds become regime-conditional;
# - Wyckoff phase labels are made structure-aware so strong markup/reaccumulation
#   is not mislabelled as Distribution C merely because price is high.

VERSION = "v6.5.1-bayesian-fusion"
try:
    HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.5.1-bayesian-fusion/1.0"
except Exception:
    pass

_ASTRO_V651_ORIG_COMPUTE_WYCKOFF = compute_wyckoff_features
_ASTRO_V651_ORIG_WYCKOFF_PROXY = wyckoff_proxy_from_row
_ASTRO_V651_ORIG_MTF = multi_timeframe_harmony_from_features
_ASTRO_V651_ORIG_PARSE_ORDERBOOK = parse_orderbook_metrics
_ASTRO_V651_ORIG_ENSURE_DEFAULTS = ensure_v64_feature_defaults
_ASTRO_V651_ORIG_ENRICH_ADVANCED = enrich_advanced_quant_fields
_ASTRO_V651_ORIG_LIQUIDITY_GATE = liquidity_gate
_ASTRO_V651_ORIG_FINAL_SCORE = final_score
_ASTRO_V651_ORIG_CONFIDENCE = bayesian_confidence
_ASTRO_V651_ORIG_EXPECTANCY = expectancy_from_row
_ASTRO_V651_ORIG_EXPLAINABILITY = explainability
_ASTRO_V651_ORIG_DECIDE_STATUS = decide_status
_ASTRO_V651_ORIG_NO_TRADE_REASONS = no_trade_reasons
_ASTRO_V651_ORIG_BUILD_CANDIDATE = build_candidate
_ASTRO_V651_ORIG_BUILD_ADVANCED = build_advanced_quant_intelligence
_ASTRO_V651_ORIG_CANDIDATES_TO_CSV = candidates_to_csv


def _ag_v651_logit(p: float) -> float:
    p = clamp(safe_float(p, 0.50), 0.001, 0.999)
    return math.log(p / max(1.0 - p, 1e-12))


def _ag_v651_status_from_probability(prob: float, ready_label: str, playbook_key: str, gates: Dict[str, Any]) -> str:
    ready_threshold = safe_float(gates.get("ready_probability"), 0.65)
    wait_threshold = safe_float(gates.get("wait_probability"), 0.40)
    if playbook_key == "no_trade" or bool(gates.get("hard_block", False)):
        return "UZAK DUR"
    if playbook_key == "watch_only" and prob >= wait_threshold:
        return "TEYİT BEKLE"
    if prob >= ready_threshold:
        return ready_label
    if prob >= wait_threshold:
        return "TEYİT BEKLE"
    return "UZAK DUR"


def _ag_v651_orderbook_available(row: Dict[str, Any]) -> bool:
    if row.get("orderbook_unavailable") or row.get("orderbook_error"):
        return False
    keys = ("book_ok", "depth_bid_1pct_usdt", "depth_ask_1pct_usdt", "spread_bps", "wall_ratio", "book_imbalance")
    return any(k in row and row.get(k) is not None for k in keys)


def _ag_v651_history_spoof_available(row: Dict[str, Any]) -> bool:
    return any(k in row and row.get(k) is not None for k in ("orderbook_history_spoofing_intensity", "spoofing_intensity", "spoofy_event_ratio"))


def _ag_v651_extract_history_spoof(row: Dict[str, Any]) -> Optional[float]:
    for key in ("orderbook_history_spoofing_intensity", "spoofing_intensity", "spoofy_event_ratio"):
        if row.get(key) is not None:
            val = safe_float(row.get(key), 0.0)
            return clamp(val * 100.0 if val <= 1.0 else val, 0, 100)
    return None


def _ag_v651_liquidity_skew(row: Dict[str, Any]) -> float:
    imbalance = abs(safe_float(row.get("book_imbalance"), 0.0))
    wall_ratio = safe_float(row.get("wall_ratio"), 1.0)
    wall_score = clamp((wall_ratio - 1.0) * 11.0, 0, 100)
    graph = safe_float(row.get("graph_spoofing_risk"), 0.0)
    return round(clamp(max(imbalance, wall_score, graph * 0.65), 0, 100), 2)


def _ag_v651_normalize_microstructure(row: Dict[str, Any], raw_keys: Optional[set] = None) -> Dict[str, Any]:
    """Make microstructure availability explicit and demote snapshot spoofing.

    A single LOB snapshot can describe liquidity skew/asymmetry but cannot prove
    spoofing because spoofing requires order lifecycle time-series evidence.  If
    no history-derived spoof intensity is present, enhanced_spoofing_score is set
    to None for missing books, or converted to a soft snapshot-asymmetry proxy.
    """
    out = dict(row)
    raw_keys = raw_keys or set(row.keys())
    has_book = _ag_v651_orderbook_available(out)
    has_history = _ag_v651_history_spoof_available(out)
    hist_spoof = _ag_v651_extract_history_spoof(out)
    raw_spoof = out.get("enhanced_spoofing_score")
    snapshot_score = safe_float(raw_spoof, safe_float(out.get("graph_spoofing_risk"), 25.0))
    out["orderbook_available"] = bool(has_book)
    out["orderbook_time_series_available"] = bool(has_history)
    out["microstructure_reliable"] = bool(has_book)
    out["microstructure_weight"] = 1.0 if has_history else 0.35 if has_book else 0.0
    if not has_book:
        out["orderbook_unavailable"] = True
        out["microstructure_quality"] = "limited_no_orderbook"
        out["microstructure_warning"] = "Orderbook yok; mikro yapı skorları karar füzyonunda veto olarak kullanılmadı."
        out["liquidity_score_source"] = out.get("liquidity_score_source") or "volume_proxy"
        if "liquidity_score" not in raw_keys or out.get("liquidity_score") is None:
            out["liquidity_score"] = round(infer_liquidity_from_volume(out), 2)
        had_delta = any(k in raw_keys for k in ("order_flow_imbalance_score", "cumulative_delta_score", "aggressive_delta_score", "passive_delta_score"))
        out["order_flow_source"] = "candle_proxy" if had_delta else "unavailable"
        if not had_delta:
            for k in ("order_flow_imbalance_score", "cumulative_delta_score", "aggressive_delta_score", "passive_delta_score", "delta_price_divergence_score"):
                out[k] = None
        out["snapshot_spoofing_proxy_score"] = None
        out["liquidity_skew_score"] = None
        out["enhanced_spoofing_score"] = hist_spoof if hist_spoof is not None else None
        if hist_spoof is None:
            out["graph_spoofing_risk"] = None
            out["gnn_spoofing_risk"] = None
        out["spoofing_detection_mode"] = "unavailable_without_lob_history"
        return out
    out["microstructure_quality"] = "orderbook_history" if has_history else "snapshot_only"
    out["order_flow_source"] = "orderbook_snapshot_proxy"
    skew = _ag_v651_liquidity_skew(out)
    out["liquidity_skew_score"] = skew
    out["snapshot_spoofing_proxy_score"] = round(snapshot_score, 2)
    if has_history and hist_spoof is not None:
        out["enhanced_spoofing_score"] = round(hist_spoof, 2)
        out["spoofing_detection_mode"] = "orderbook_time_series"
    else:
        # Snapshot asymmetry is information, not a veto.  Keep a soft risk only
        # so large walls slightly reduce posterior probability without killing a
        # strong trend/expectancy/playbook setup.
        soft_spoof = clamp(18.0 + max(0.0, snapshot_score - 45.0) * 0.23 + max(0.0, skew - 70.0) * 0.10, 15.0, 55.0)
        out["enhanced_spoofing_score"] = round(soft_spoof, 2)
        out["spoofing_detection_mode"] = "snapshot_liquidity_skew_soft_only"
        out["spoofing_time_series_required"] = True
        if out.get("graph_spoofing_risk") is not None:
            out["graph_spoofing_risk"] = round(clamp(min(safe_float(out.get("graph_spoofing_risk"), soft_spoof), max(soft_spoof, 42.0)), 0, 58), 2)
        if out.get("gnn_spoofing_risk") is not None:
            out["gnn_spoofing_risk"] = round(clamp(min(safe_float(out.get("gnn_spoofing_risk"), soft_spoof), max(soft_spoof, 42.0)), 0, 58), 2)
    return out


def compute_wyckoff_features(df: pd.DataFrame) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V651_ORIG_COMPUTE_WYCKOFF(df)
    try:
        if not isinstance(df, pd.DataFrame) or len(df) < 60:
            return out
        close = pd.to_numeric(df["close"], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        high = pd.to_numeric(df["high"], errors="coerce").astype(float).reindex(close.index).ffill().bfill()
        low = pd.to_numeric(df["low"], errors="coerce").astype(float).reindex(close.index).ffill().bfill()
        if len(close) < 60:
            return out
        last = safe_float(close.iloc[-1])
        if last <= 0:
            return out
        ema21 = close.ewm(span=21, adjust=False).mean()
        ema55 = close.ewm(span=55, adjust=False).mean()
        slope21 = linreg_slope_pct(close, min(21, len(close)))
        slope55 = linreg_slope_pct(close, min(55, len(close)))
        recent_high = safe_float(high.tail(24).max(), last)
        prev_high = safe_float(high.iloc[max(0, len(high)-120):max(1, len(high)-24)].max(), recent_high)
        drawdown_from_high = max(0.0, (recent_high / max(last, 1e-9) - 1.0) * 100.0)
        ret12 = (last / max(safe_float(close.iloc[-12], last), 1e-9) - 1.0) * 100.0 if len(close) > 12 else 0.0
        above_ema = last > safe_float(ema21.iloc[-1], last) and safe_float(ema21.iloc[-1], last) >= safe_float(ema55.iloc[-1], last) * 0.995
        strong_markup = bool(above_ema and slope21 > 0.08 and slope55 > -0.03 and drawdown_from_high < 4.8 and ret12 > -1.2)
        upthrust_then_reject = bool(
            recent_high > prev_high * 1.0025
            and (last < prev_high * 0.998 or drawdown_from_high >= 2.2)
            and (slope21 < 0.04 or ret12 < -0.8)
        )
        lookback_high_90 = safe_float(high.tail(min(90, len(high))).max(), recent_high)
        markdown_from_90h = max(0.0, (lookback_high_90 / max(last, 1e-9) - 1.0) * 100.0)
        sow_confirmed = safe_float(out.get("sow_strength"), 0.0) >= 58.0 and (last < safe_float(ema21.iloc[-1], last) or ret12 < -1.0)
        markdown_confirmed = bool(markdown_from_90h >= 5.0 and safe_float(out.get("sow_strength"), 0.0) >= 60.0 and (slope21 < -0.03 or ret12 < -1.0))
        distribution_confirmed = bool((upthrust_then_reject or markdown_confirmed) and (sow_confirmed or safe_float(out.get("negative_divergence"), 0.0) >= 62.0))
        if strong_markup and not distribution_confirmed:
            old_dist = safe_float(out.get("wyckoff_distribution_score"), 0.0)
            old_utad = safe_float(out.get("utad_strength"), 0.0)
            new_dist = min(old_dist, clamp(old_dist * 0.58, 0, 54))
            out["wyckoff_distribution_score"] = round(new_dist, 2)
            out["utad_strength"] = round(min(old_utad, clamp(old_utad * 0.62, 0, 58)), 2)
            out["sow_strength"] = round(min(safe_float(out.get("sow_strength"), 0.0), 55.0), 2)
            reacc = clamp(max(safe_float(out.get("reacc_strength"), 0.0), 58.0 + 0.22 * safe_float(out.get("sos_strength"), 0.0) + 0.18 * max(slope21, 0.0) * 10.0), 0, 100)
            out["reacc_strength"] = round(reacc, 2)
            out["wyckoff_strength_score"] = round(max(safe_float(out.get("accumulation_spring_score"), 0.0), safe_float(out.get("wyckoff_accumulation_score"), 0.0), reacc, new_dist), 2)
            out["current_wyckoff_phase"] = "Wyckoff Reaccumulation / Markup Continuation"
            events = [e for e in list(out.get("wyckoff_events") or []) if e not in {"UT/UTAD", "SOW/LPSY"}]
            if "SOS/LPS" not in events and safe_float(out.get("sos_strength"), 0.0) >= 56:
                events.append("SOS/LPS")
            if "Markup" not in events:
                events.append("Markup")
            out["wyckoff_events"] = events[:6]
            out["utad_detected"] = False
            out["sow_detected"] = bool(safe_float(out.get("sow_strength"), 0.0) >= 62.0)
            out["wyckoff_structure_guard"] = "distribution_suppressed_by_confirmed_markup"
        elif distribution_confirmed:
            out["current_wyckoff_phase"] = "Distribution Phase C/D - UTAD + SOW Confirmed"
            out["wyckoff_distribution_score"] = round(clamp(max(safe_float(out.get("wyckoff_distribution_score"), 0.0), 68.0 + min(drawdown_from_high, 8.0) * 2.0), 0, 100), 2)
            out["utad_detected"] = True
            out["sow_detected"] = True
            events = list(dict.fromkeys(list(out.get("wyckoff_events") or []) + ["UT/UTAD", "SOW/LPSY"]))
            out["wyckoff_events"] = events[:6]
            out["wyckoff_structure_guard"] = "distribution_requires_rejection_and_sow"
        else:
            out["wyckoff_structure_guard"] = "neutral_structure_check"
    except Exception as exc:
        out["wyckoff_v651_error"] = str(exc)[:180]
    return out


def wyckoff_proxy_from_row(row: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V651_ORIG_WYCKOFF_PROXY(row)
    try:
        trend = safe_float(row.get("trend_quality"), 50.0)
        hazard = safe_float(row.get("hazard_score"), 50.0)
        momentum = safe_float(row.get("momentum_score"), safe_float(row.get("signal_score"), 50.0))
        ret_12 = safe_float(row.get("ret_12_pct"), 0.0)
        dist = safe_float(out.get("wyckoff_distribution_score"), 0.0)
        if trend >= 63.0 and momentum >= 55.0 and hazard <= 58.0 and ret_12 > -1.5:
            out["wyckoff_distribution_score"] = round(min(dist, 52.0), 2)
            out["utad_strength"] = round(min(safe_float(out.get("utad_strength"), 0.0), 56.0), 2)
            out["reacc_strength"] = round(max(safe_float(out.get("reacc_strength"), 0.0), 66.0), 2)
            out["current_wyckoff_phase"] = "Wyckoff Reaccumulation / Markup Continuation"
            out["wyckoff_structure_guard"] = "proxy_distribution_suppressed_by_trend"
            out["wyckoff_events"] = [e for e in list(out.get("wyckoff_events") or []) if e not in {"UT/UTAD", "SOW/LPSY"}][:5]
    except Exception as exc:
        out["wyckoff_proxy_v651_error"] = str(exc)[:160]
    return out


def multi_timeframe_harmony_from_features(features_by_tf: Sequence[Dict[str, Any]]) -> Dict[str, Any]:  # type: ignore[override]
    base = _ASTRO_V651_ORIG_MTF(features_by_tf)
    try:
        ordered = [f for f in features_by_tf or [] if isinstance(f, dict)]
        if not ordered:
            return base
        detail_by_tf: Dict[str, Dict[str, Any]] = {}
        for f in ordered:
            tf = str(f.get("timeframe") or "?")
            trend = safe_float(f.get("trend_quality"), 50.0)
            mom = safe_float(f.get("momentum_score"), safe_float(f.get("signal_score"), 50.0))
            signal = safe_float(f.get("signal_score"), 50.0)
            hazard = safe_float(f.get("hazard_score"), 50.0)
            breakout = safe_float(f.get("breakout_score"), 50.0)
            bull = clamp(0.30 * trend + 0.22 * mom + 0.16 * signal + 0.12 * breakout + 0.10 * safe_float(f.get("hmm_bull_prob"), 25.0) + 0.10 * (100.0 - hazard), 0, 100)
            bear = clamp(0.34 * hazard + 0.22 * safe_float(f.get("wyckoff_distribution_score"), 0.0) + 0.16 * safe_float(f.get("downtrend_risk"), hazard) + 0.14 * safe_float(f.get("hmm_crash_prob"), 12.0) + 0.14 * safe_float(f.get("sow_strength"), 0.0), 0, 100)
            detail_by_tf[tf] = {"bull_score": bull, "bear_score": bear, "timeframe": tf}
        tf_weights = {"15m": 0.75, "1h": 1.00, "4h": 1.35, "1d": 1.55}
        def weighted_geom(side: str) -> float:
            vals = []
            total = 0.0
            for tf, d in detail_by_tf.items():
                w = tf_weights.get(tf, 1.0)
                v = clamp(safe_float(d.get(f"{side}_score"), 50.0), 1.0, 99.0) / 100.0
                vals.append((v, w))
                total += w
            if not vals or total <= 0:
                return 50.0
            return round(100.0 * math.exp(sum(w * math.log(v) for v, w in vals) / total), 2)
        long_h = weighted_geom("bull")
        short_h = weighted_geom("bear")
        upper_tfs = [detail_by_tf[t] for t in ("4h", "1d") if t in detail_by_tf]
        upper_long = float(np.mean([d["bull_score"] for d in upper_tfs])) if upper_tfs else long_h
        upper_short = float(np.mean([d["bear_score"] for d in upper_tfs])) if upper_tfs else short_h
        lower_long = safe_float(detail_by_tf.get("15m", {}).get("bull_score"), long_h)
        lower_short = safe_float(detail_by_tf.get("15m", {}).get("bear_score"), short_h)
        conflict_penalty = 0.0
        if upper_long - upper_short >= 8 and lower_short - lower_long >= 10:
            conflict_penalty = 10.0
        elif upper_short - upper_long >= 8 and lower_long - lower_short >= 10:
            conflict_penalty = 10.0
        directional = max(long_h, short_h)
        hierarchy_score = clamp(0.62 * directional + 0.22 * max(upper_long, upper_short) + 0.16 * max(lower_long, lower_short) - conflict_penalty, 0, 100)
        flat = dict(base.get("flat") or {})
        flat["mtf_hierarchy_score"] = round(hierarchy_score, 2)
        flat["mtf_long_score"] = round(long_h, 2)
        flat["mtf_short_score"] = round(short_h, 2)
        flat["mtf_mixed_penalty"] = round(conflict_penalty, 2)
        flat["mtf_harmony_score"] = round(clamp(0.66 * hierarchy_score + 0.34 * safe_float(flat.get("mtf_strategy_fit_score"), safe_float(base.get("mtf_strategy_fit_score"), 50.0)), 0, 100), 2)
        flat["mtf_confluence_count"] = float(sum(1 for d in detail_by_tf.values() if abs(d["bull_score"] - d["bear_score"]) >= 6 and max(d["bull_score"], d["bear_score"]) >= 55))
        flat["mtf_available_count"] = float(len(detail_by_tf))
        flat["mtf_required_count"] = float(min(3, max(1, len(detail_by_tf))))
        flat["mtf_pass"] = bool(flat["mtf_confluence_count"] >= min(flat["mtf_required_count"], flat["mtf_available_count"]))
        base.update(flat)
        base["flat"] = flat
        base["hierarchy"] = {"method": "weighted_geometric_top_down", "upper_long": round(upper_long, 2), "upper_short": round(upper_short, 2), "lower_long": round(lower_long, 2), "lower_short": round(lower_short, 2), "conflict_penalty": round(conflict_penalty, 2)}
        # Nudge strategy scores with hierarchy instead of replacing their own logic.
        strategy_scores = dict(base.get("strategy_scores") or {})
        for key, val in list(strategy_scores.items()):
            if not isinstance(val, dict):
                continue
            old = safe_float(val.get("score"), 50.0)
            directional_fit = long_h if key != "wyckoff_distribution" else short_h
            val["score"] = round(clamp(0.72 * old + 0.28 * directional_fit - conflict_penalty * 0.35, 0, 100), 2)
            val["hierarchical"] = True
        base["strategy_scores"] = strategy_scores
    except Exception as exc:
        base["mtf_v651_error"] = str(exc)[:180]
    return base


def parse_orderbook_metrics(book: Dict[str, Any], last_price: float, quote_size_usdt: float = 100.0) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V651_ORIG_PARSE_ORDERBOOK(book, last_price, quote_size_usdt)
    out["orderbook_available"] = True
    out["orderbook_snapshot_levels"] = int(len(book.get("bids") or []) + len(book.get("asks") or [])) if isinstance(book, dict) else 0
    out["liquidity_score_source"] = "orderbook_snapshot_plus_volume"
    return _ag_v651_normalize_microstructure(out, set(out.keys()))


def ensure_v64_feature_defaults(row: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    raw_keys = set((row or {}).keys())
    out = _ASTRO_V651_ORIG_ENSURE_DEFAULTS(row)
    out = _ag_v651_normalize_microstructure(out, raw_keys)
    out.setdefault("hmm_method", "heuristic_latent_regime_proxy_not_true_hmm")
    out.setdefault("hmm_regime_stability_score", round(clamp(100.0 - abs(safe_float(out.get("hmm_bull_prob"), 33.0) - safe_float(out.get("hmm_crash_prob"), 18.0)) * 0.60, 0, 100), 2))
    out.setdefault("hmm_trend_drift_pct_v64", round(safe_float(out.get("ret_12_pct"), 0.0), 3))
    return out


def enrich_advanced_quant_fields(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V651_ORIG_ENRICH_ADVANCED(row, regime, settings)
    return _ag_v651_normalize_microstructure(out, set((row or {}).keys()))


def liquidity_gate(row: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    r = ensure_v64_feature_defaults(row)
    liquidity = clamp(safe_float(r.get("liquidity_score"), infer_liquidity_from_volume(r)), 0, 100)
    spread = safe_float(r.get("spread_bps"), 0.0)
    slippage = safe_float(r.get("expected_slippage_bps_100usdt"), 0.0)
    depth_1 = safe_float(r.get("depth_bid_1pct_usdt"), 0.0) + safe_float(r.get("depth_ask_1pct_usdt"), 0.0)
    info_edge = safe_float(r.get("information_edge_score"), 45.0)
    inventory_risk = safe_float(r.get("inventory_risk_score"), 50.0)
    entropy = safe_float(r.get("entropy_penalty"), 0.0)
    micro_available = bool(r.get("orderbook_available"))
    hard_reasons: List[str] = []
    soft_reasons: List[str] = []
    if not micro_available:
        soft_reasons.append("Orderbook yok: mikro yapı/spoofing ağırlığı 0, hacim + mum proxy kullanıldı")
    if liquidity < safe_float(settings.get("min_liquidity"), 40.0):
        soft_reasons.append(f"Likidite skoru {liquidity:.1f} < tercih eşiği {safe_float(settings.get('min_liquidity'), 40.0):.1f}; veto değil, posterior düşürücü")
    if micro_available and spread > 160.0:
        hard_reasons.append(f"Spread {spread:.1f} bps aşırı geniş")
    elif micro_available and spread > 80.0:
        soft_reasons.append(f"Spread {spread:.1f} bps geniş; posterior düşürüldü")
    if micro_available and slippage > 260.0:
        hard_reasons.append(f"100 USDT tahmini slippage {slippage:.1f} bps aşırı")
    elif micro_available and slippage > 120.0:
        soft_reasons.append(f"100 USDT tahmini slippage {slippage:.1f} bps yüksek")
    if micro_available and depth_1 and depth_1 < 1200.0:
        hard_reasons.append("1% order book derinliği kritik zayıf")
    elif micro_available and depth_1 and depth_1 < 2500.0:
        soft_reasons.append("1% order book derinliği zayıf")
    if entropy >= 43.0:
        soft_reasons.append(f"Entropy penalty yüksek: {entropy:.1f}")
    if info_edge < 20.0:
        hard_reasons.append(f"Mutual-information edge veri kalitesi çok zayıf: {info_edge:.1f}")
    elif info_edge < 28.0:
        soft_reasons.append(f"Mutual-information edge zayıf: {info_edge:.1f}")
    if inventory_risk >= 92.0:
        hard_reasons.append(f"HJB inventory risk kritik: {inventory_risk:.1f}")
    elif inventory_risk >= 82.0:
        soft_reasons.append(f"HJB inventory risk yüksek: {inventory_risk:.1f}")
    snap = r.get("snapshot_spoofing_proxy_score")
    if snap is not None and safe_float(snap) >= 78.0:
        soft_reasons.append(f"Snapshot liquidity skew yüksek ({safe_float(snap):.1f}); gerçek spoofing veto'su değil")
    if not hard_reasons and not soft_reasons:
        soft_reasons.append("Likidite/data-integrity kapısı geçti")
    return {
        "passed": not hard_reasons,
        "hard_block": bool(hard_reasons),
        "raw_liquidity_score": round(safe_float(r.get("liquidity_score"), liquidity), 2),
        "liquidity_score": round(liquidity, 2),
        "spread_bps": round(spread, 2),
        "expected_slippage_bps_100usdt": round(slippage, 2),
        "depth_1pct_usdt": round(depth_1, 2),
        "entropy_penalty": round(entropy, 2),
        "information_edge_score": round(info_edge, 2),
        "inventory_risk_score": round(inventory_risk, 2),
        "enhanced_spoofing_score": r.get("enhanced_spoofing_score"),
        "snapshot_spoofing_proxy_score": r.get("snapshot_spoofing_proxy_score"),
        "liquidity_skew_score": r.get("liquidity_skew_score"),
        "microstructure_reliable": bool(r.get("microstructure_reliable")),
        "microstructure_weight": safe_float(r.get("microstructure_weight"), 0.0),
        "orderbook_available": bool(r.get("orderbook_available")),
        "order_flow_source": r.get("order_flow_source"),
        "spoofing_detection_mode": r.get("spoofing_detection_mode"),
        "reasons": (hard_reasons + soft_reasons)[:8],
        "soft_reasons": soft_reasons[:8],
        "hard_reasons": hard_reasons[:6],
    }


def expectancy_from_row(row: Dict[str, Any], playbook: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V651_ORIG_EXPECTANCY(row, playbook, regime)
    try:
        key = str(playbook.get("key") or "")
        fit = safe_float(playbook.get("fit_score"), 50.0)
        hazard = safe_float(row.get("hazard_score"), 50.0)
        liq = safe_float(row.get("liquidity_score"), 50.0)
        if key == "wyckoff_distribution":
            structural = 0.40 * safe_float(row.get("wyckoff_distribution_score"), 0.0) + 0.30 * safe_float(row.get("sow_strength"), 0.0) + 0.20 * safe_float(row.get("utad_strength"), 0.0) + 0.10 * safe_float(row.get("hmm_bear_prob"), safe_float(row.get("hmm_crash_prob"), 25.0))
        elif key in {"wyckoff_accumulation", "accumulation_spring"}:
            structural = 0.34 * safe_float(row.get("wyckoff_accumulation_score"), 0.0) + 0.26 * safe_float(row.get("spring_strength"), 0.0) + 0.22 * safe_float(row.get("sos_strength"), 0.0) + 0.18 * safe_float(row.get("volume_dry_up"), 0.0)
        elif key == "wyckoff_reaccumulation":
            structural = 0.36 * safe_float(row.get("reacc_strength"), 0.0) + 0.26 * safe_float(row.get("trend_quality"), 50.0) + 0.20 * safe_float(row.get("sos_strength"), 0.0) + 0.18 * safe_float(row.get("mtf_harmony_score"), 50.0)
        elif key == "mean_reversion":
            structural = 0.42 * safe_float(row.get("bottom_score"), 45.0) + 0.28 * safe_float(row.get("hmm_mean_reversion_prob"), 33.0) + 0.18 * (100.0 - hazard) + 0.12 * liq
        else:
            structural = 0.36 * fit + 0.26 * safe_float(row.get("trend_quality"), 50.0) + 0.20 * safe_float(row.get("mtf_harmony_score"), 50.0) + 0.18 * liq
        adj_r = clamp((structural - 58.0) / 100.0, -0.22, 0.32)
        out["expectancy_r"] = round(safe_float(out.get("expectancy_r"), 0.0) + adj_r, 3)
        out["expectancy_score"] = round(clamp(safe_float(out.get("expectancy_score"), 50.0) + adj_r * 34.0, 0, 100), 2)
        out["playbook_specific_adjustment_r"] = round(adj_r, 3)
        out["playbook_expectancy_source"] = "quick_walk_forward_plus_playbook_specific_context" if safe_int(out.get("trades"), 0) > 0 else "playbook_specific_bayesian_proxy"
    except Exception as exc:
        out["expectancy_v651_error"] = str(exc)[:160]
    return out


def final_score(row: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any], gate: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    r = ensure_v64_feature_defaults(row)
    out = _ASTRO_V651_ORIG_FINAL_SCORE(r, playbook, expectancy, regime, gate)
    comps = dict(out.get("components") or {})
    try:
        if not bool(r.get("orderbook_available")):
            comps["microstructure_reliability"] = 0.0
            comps["snapshot_spoofing_veto_removed"] = 1.0
            # Missing orderbook should not inject a false 50 nor a false veto.
            out["risk_penalty"] = round(max(0.0, safe_float(out.get("risk_penalty"), 0.0) - 1.5), 2)
            out["score"] = round(clamp(safe_float(out.get("score"), 0.0) + 1.5, 0, 100), 2)
        else:
            comps["microstructure_reliability"] = safe_float(r.get("microstructure_weight"), 0.35)
            comps["liquidity_skew_soft_penalty"] = round(-max(0.0, safe_float(r.get("liquidity_skew_score"), 0.0) - 72.0) * 0.018, 2)
            out["score"] = round(clamp(safe_float(out.get("score"), 0.0) + comps["liquidity_skew_soft_penalty"], 0, 100), 2)
    except Exception:
        pass
    out["components"] = comps
    return out


def bayesian_confidence(row: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    r = ensure_v64_feature_defaults(row)
    out = _ASTRO_V651_ORIG_CONFIDENCE(r, playbook, expectancy, regime)
    ev = dict(out.get("evidence") or {})
    ev["microstructure_reliability"] = round(safe_float(r.get("microstructure_weight"), 0.0), 3)
    ev["spoofing_mode"] = r.get("spoofing_detection_mode")
    out["evidence"] = ev
    out["calibration"] = "v6.5.1 log-odds evidence fusion; no snapshot spoof hard-veto"
    return out


def _ag_v651_regime_context(row: Dict[str, Any], regime: Optional[Dict[str, Any]], playbook: Dict[str, Any]) -> Dict[str, Any]:
    label_blob = " ".join(str(x or "").lower() for x in [
        (regime or {}).get("mode"), (regime or {}).get("label"), (regime or {}).get("regime"),
        row.get("hidden_regime_label"), row.get("hmm_regime_label"), row.get("positioning_regime"), row.get("positioning_regime_label"),
        row.get("current_wyckoff_phase"), row.get("volatility_cluster_label"), playbook.get("key"), playbook.get("name"),
    ])
    hazard = safe_float(row.get("hazard_score"), 50.0)
    trend = safe_float(row.get("trend_quality"), 50.0)
    squeeze = safe_float(row.get("squeeze_score"), safe_float(row.get("consolidation_score"), 50.0))
    if any(k in label_blob for k in ("shock", "pump", "mania", "crash")) or hazard >= 74.0:
        bucket = "shock"
    elif any(k in label_blob for k in ("choppy", "range", "mean_reversion", "mean-reversion")) or (squeeze >= 62 and trend < 58):
        bucket = "range"
    elif any(k in label_blob for k in ("risk_on", "bull", "markup", "trend", "reaccum")) or (trend >= 62 and hazard <= 58):
        bucket = "trend"
    elif any(k in label_blob for k in ("accum", "spring")):
        bucket = "accumulation"
    elif any(k in label_blob for k in ("risk_off", "defensive", "bear", "distribution", "markdown")):
        bucket = "risk_off"
    else:
        bucket = "neutral"
    deltas = {
        "trend": {"min_score": -5.0, "max_hazard": 4.0, "ready_probability": -0.03, "logit": 0.25},
        "accumulation": {"min_score": -2.0, "max_hazard": 1.0, "ready_probability": 0.00, "logit": 0.10},
        "range": {"min_score": 3.0, "max_hazard": -2.0, "ready_probability": 0.03, "logit": -0.15},
        "shock": {"min_score": 9.0, "max_hazard": -6.0, "ready_probability": 0.10, "logit": -0.55},
        "risk_off": {"min_score": 5.0, "max_hazard": -4.0, "ready_probability": 0.05, "logit": -0.28},
        "neutral": {"min_score": 0.0, "max_hazard": 0.0, "ready_probability": 0.00, "logit": 0.0},
    }[bucket]
    if playbook.get("key") == "wyckoff_distribution" and bucket in {"risk_off", "shock"}:
        deltas = dict(deltas)
        deltas["logit"] += 0.22
        deltas["min_score"] -= 2.0
    return {"bucket": bucket, **deltas}


def _ag_v651_decision_fusion(row: Dict[str, Any], score: Dict[str, Any], confidence: Dict[str, Any], gate: Dict[str, Any], settings: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any], regime: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    r = ensure_v64_feature_defaults(row)
    key = str(playbook.get("key") or "")
    is_short = key == "wyckoff_distribution" or "short" in str(playbook.get("side") or "").lower()
    ready_label = "SHORT ADAYI" if is_short else "AL ADAYI"
    ctx = _ag_v651_regime_context(r, regime, playbook)
    base_min = safe_float(settings.get("min_score"), 67.0)
    base_hazard = safe_float(settings.get("max_hazard"), 68.0)
    dynamic_min = clamp(base_min + safe_float(ctx.get("min_score"), 0.0), 40, 95)
    dynamic_hazard = clamp(base_hazard + safe_float(ctx.get("max_hazard"), 0.0), 20, 95)
    ready_probability = clamp(0.65 + safe_float(ctx.get("ready_probability"), 0.0), 0.55, 0.82)
    wait_probability = 0.40
    priors = {
        "wyckoff_reaccumulation": 0.50, "wyckoff_accumulation": 0.49, "accumulation_spring": 0.50,
        "trend_pullback": 0.48, "momentum_continuation": 0.46, "breakout_retest": 0.46,
        "mean_reversion": 0.43, "squeeze_breakout": 0.42, "wyckoff_distribution": 0.49,
        "watch_only": 0.34, "no_trade": 0.08,
    }
    logit = _ag_v651_logit(priors.get(key, 0.40)) + safe_float(ctx.get("logit"), 0.0)
    factors: List[Dict[str, Any]] = []
    def add(label: str, effect: float, value: Any = None, note: str = "") -> None:
        nonlocal logit
        effect = clamp(safe_float(effect), -2.0, 2.0)
        logit += effect
        factors.append({"label": label, "effect": round(effect, 4), "value": value, "note": note})
    final = safe_float(score.get("score"), 0.0)
    conf = safe_float(confidence.get("posterior_pct"), 0.0)
    exp_r = safe_float(expectancy.get("expectancy_r"), 0.0)
    fit = safe_float(playbook.get("fit_score"), 50.0)
    trend = safe_float(r.get("trend_quality"), 50.0)
    liq = safe_float(gate.get("liquidity_score"), safe_float(r.get("liquidity_score"), 50.0))
    hazard = safe_float(r.get("hazard_score"), 50.0)
    mtf = safe_float(r.get("mtf_harmony_score"), 50.0)
    mtf_count = safe_float(r.get("mtf_confluence_count"), 0.0)
    mtf_required = max(1.0, safe_float(r.get("mtf_required_count"), 3.0))
    add("final_score_vs_regime_threshold", 0.82 * clamp((final - dynamic_min) / 20.0, -1.8, 1.8), final, f"dynamic_min={dynamic_min:.1f}")
    add("confidence_posterior", 0.38 * clamp((conf - 50.0) / 24.0, -1.5, 1.8), conf)
    exp_weight = 0.60 if safe_int(expectancy.get("trades"), 0) > 0 else 0.44
    add("playbook_expectancy_R", exp_weight * clamp(exp_r, -1.2, 1.7), exp_r, str(expectancy.get("playbook_expectancy_source") or expectancy.get("source") or ""))
    add("playbook_fit", 0.46 * clamp((fit - 55.0) / 25.0, -1.5, 1.8), fit)
    if is_short:
        structural = max(safe_float(r.get("wyckoff_distribution_score"), 0.0), safe_float(r.get("sow_strength"), 0.0), safe_float(r.get("utad_strength"), 0.0))
        add("short_structure", 0.48 * clamp((structural - 55.0) / 25.0, -1.4, 1.6), structural)
        add("bull_trend_against_short", -0.42 * clamp((trend - 58.0) / 25.0, 0, 1.4), trend)
    else:
        add("trend_quality", 0.42 * clamp((trend - 52.0) / 28.0, -1.2, 1.6), trend)
        wy_long = max(safe_float(r.get("wyckoff_accumulation_score"), 0.0), safe_float(r.get("reacc_strength"), 0.0), safe_float(r.get("accumulation_spring_score"), 0.0), safe_float(r.get("sos_strength"), 0.0))
        if key in WYCKOFF_STRATEGY_KEYS:
            add("wyckoff_long_structure", 0.42 * clamp((wy_long - 55.0) / 25.0, -1.2, 1.7), wy_long, str(r.get("current_wyckoff_phase") or ""))
    add("mtf_hierarchy", 0.34 * clamp((mtf - 55.0) / 25.0, -1.4, 1.5) + 0.12 * clamp((mtf_count - mtf_required) / max(mtf_required, 1.0), -1.0, 1.0), mtf, f"{mtf_count:.0f}/{mtf_required:.0f}")
    micro_w = safe_float(r.get("microstructure_weight"), 0.0)
    add("liquidity", (0.18 + 0.18 * micro_w) * clamp((liq - safe_float(settings.get("min_liquidity"), 40.0)) / 30.0, -1.2, 1.6), liq, str(r.get("liquidity_score_source") or ""))
    if not is_short:
        add("hazard_soft_penalty", -0.62 * clamp(max(0.0, hazard - dynamic_hazard) / 22.0, 0, 1.8), hazard, f"dynamic_max={dynamic_hazard:.1f}")
        if hazard < dynamic_hazard - 10.0:
            add("low_hazard_bonus", 0.14, hazard)
    else:
        add("short_hazard_context", 0.22 * clamp((hazard - 50.0) / 30.0, -1.0, 1.3), hazard)
    if bool(gate.get("hard_block")) or not bool(gate.get("passed", True)):
        add("data_integrity_gate", -1.8, gate.get("hard_reasons") or gate.get("reasons"), "hard gate")
    entropy = safe_float(r.get("entropy_penalty"), 0.0)
    add("entropy_noise", -0.26 * clamp(max(0.0, entropy - 32.0) / 18.0, 0, 1.4), entropy)
    lead_lag = safe_float(r.get("lead_lag_score"), safe_float(r.get("transfer_entropy_granger_hybrid_score"), 35.0))
    if lead_lag < 18.0:
        add("lead_lag_weak_soft", -0.15, lead_lag, "soft, no veto")
    hist_spoof = r.get("enhanced_spoofing_score")
    if hist_spoof is not None and _ag_v651_history_spoof_available(r):
        add("time_series_spoofing_intensity", -0.45 * clamp(max(0.0, safe_float(hist_spoof) - 70.0) / 30.0, 0, 1.2), hist_spoof)
    else:
        snap = r.get("snapshot_spoofing_proxy_score")
        if snap is not None:
            add("snapshot_liquidity_skew_soft", -0.10 * clamp(max(0.0, safe_float(snap) - 82.0) / 18.0, 0, 1.0), snap, "snapshot != spoof")
    if not bool(r.get("orderbook_available")):
        add("microstructure_unavailable_uncertainty", -0.04, r.get("order_flow_source"), "weight=0")
    # NPI alignment, if candidate metrics were merged back into row by wrapper.
    align = r.get("positioning_alignment")
    if align is not None:
        add("net_positioning_alignment", 0.36 * clamp(safe_float(align), -1.2, 1.2), align)
    posterior = sigmoid(logit)
    hard_block = bool(key == "no_trade" or gate.get("hard_block") or safe_float(r.get("last_price"), 1.0) <= 0 or bool(r.get("error") and safe_float(r.get("hazard_score"), 0.0) >= 95.0))
    status = _ag_v651_status_from_probability(posterior, ready_label, key, {"ready_probability": ready_probability, "wait_probability": wait_probability, "hard_block": hard_block})
    if not is_short and hazard >= dynamic_hazard + 18.0 and status == ready_label:
        status = "RİSK AZALT"
    negative = [f for f in factors if safe_float(f.get("effect"), 0.0) < -0.03]
    negative.sort(key=lambda x: safe_float(x.get("effect")))
    counterfactuals = []
    for f in negative[:4]:
        cf_logit = logit - safe_float(f.get("effect"), 0.0)
        cf_prob = sigmoid(cf_logit)
        cf_status = _ag_v651_status_from_probability(cf_prob, ready_label, key, {"ready_probability": ready_probability, "wait_probability": wait_probability, "hard_block": hard_block})
        counterfactuals.append({"if_neutralized": f.get("label"), "posterior_pct": round(cf_prob * 100.0, 2), "status": cf_status})
    return {
        "model": "v6.5.1_bayesian_log_odds_fusion",
        "status": status,
        "posterior_pct": round(posterior * 100.0, 2),
        "log_odds": round(logit, 4),
        "ready_probability_pct": round(ready_probability * 100.0, 2),
        "wait_probability_pct": round(wait_probability * 100.0, 2),
        "dynamic_min_score": round(dynamic_min, 2),
        "dynamic_max_hazard": round(dynamic_hazard, 2),
        "regime_bucket": ctx.get("bucket"),
        "ready_label": ready_label,
        "hard_block": hard_block,
        "factors": factors,
        "counterfactuals": counterfactuals,
    }


def decide_status(row: Dict[str, Any], score: Dict[str, Any], confidence: Dict[str, Any], gate: Dict[str, Any], settings: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any]) -> str:  # type: ignore[override]
    return _ag_v651_decision_fusion(row, score, confidence, gate, settings, playbook, expectancy).get("status", "UZAK DUR")


def no_trade_reasons(row: Dict[str, Any], gate: Dict[str, Any], playbook: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> List[str]:  # type: ignore[override]
    r = ensure_v64_feature_defaults(row)
    try:
        base = list(_ASTRO_V651_ORIG_NO_TRADE_REASONS(r, gate, playbook, regime, settings))
    except Exception:
        base = []
    filtered: List[str] = []
    for reason in base:
        low = str(reason).lower()
        if "spoof" in low or "lead-lag" in low or "granger" in low:
            continue
        filtered.append(reason)
    if not bool(r.get("orderbook_available")):
        filtered.append("Orderbook yok: mikrostructure limited, veto uygulanmadı")
    snap = r.get("snapshot_spoofing_proxy_score")
    if snap is not None and safe_float(snap) >= 78.0:
        filtered.append("Snapshot liquidity skew yüksek: soft penalty, hard spoof veto değil")
    for reason in gate.get("hard_reasons") or []:
        filtered.append(str(reason))
    return list(dict.fromkeys(filtered))[:10]


def explainability(row: Dict[str, Any], score: Dict[str, Any], playbook: Dict[str, Any], gate: Dict[str, Any], expectancy: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    r = ensure_v64_feature_defaults(row)
    out = _ASTRO_V651_ORIG_EXPLAINABILITY(r, score, playbook, gate, expectancy, regime)
    pos = list(out.get("positive") or [])
    neg = list(out.get("negative") or [])
    if not bool(r.get("orderbook_available")):
        neg.append({"label": "Mikrostructure limited", "value": 0.0, "note": "Orderbook yok; sahte 50/spoof veto yerine ağırlık sıfırlandı"})
    elif r.get("snapshot_spoofing_proxy_score") is not None:
        neg.append({"label": "Liquidity skew", "value": r.get("snapshot_spoofing_proxy_score"), "note": "Snapshot wall/asimetri; gerçek spoofing kanıtı değildir"})
    out["positive"] = pos[:10]
    out["negative"] = neg[:10]
    out["summary"] = "v6.5.1: karar hard-veto zinciri yerine Bayesian log-odds fusion ile verilir; snapshot spoofing yalnızca soft liquidity-skew sinyalidir."
    return out


def build_candidate(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    candidate = _ASTRO_V651_ORIG_BUILD_CANDIDATE(row, regime, settings)
    try:
        metrics = dict(candidate.get("metrics") or {})
        merged_row = ensure_v64_feature_defaults({**dict(row or {}), **metrics})
        # Positioning metrics live on the candidate; merge for decision evidence.
        if isinstance(candidate.get("positioning"), dict):
            merged_row.update(candidate.get("positioning") or {})
        gate = dict(candidate.get("liquidity_gate") or liquidity_gate(merged_row, settings))
        # Recompute gate with normalized microstructure, then keep it in candidate.
        gate = liquidity_gate(merged_row, settings)
        score = {"score": safe_float(candidate.get("final_score"), 0.0), "components": metrics.get("score_components") or (candidate.get("score") or {}).get("components") or {}}
        confidence = candidate.get("confidence") or {}
        playbook = candidate.get("playbook") or {}
        expectancy = candidate.get("expectancy") or {}
        decision = _ag_v651_decision_fusion(merged_row, score, confidence, gate, settings, playbook, expectancy, regime)
        candidate["status_before_bayesian_fusion"] = candidate.get("status")
        candidate["status"] = decision.get("status", candidate.get("status"))
        candidate["decision_belief"] = decision
        candidate["liquidity_gate"] = gate
        metrics.update({
            "decision_posterior_pct": decision.get("posterior_pct"),
            "decision_regime_bucket": decision.get("regime_bucket"),
            "dynamic_min_score": decision.get("dynamic_min_score"),
            "dynamic_max_hazard": decision.get("dynamic_max_hazard"),
            "microstructure_reliable": merged_row.get("microstructure_reliable"),
            "microstructure_weight": merged_row.get("microstructure_weight"),
            "orderbook_available": merged_row.get("orderbook_available"),
            "order_flow_source": merged_row.get("order_flow_source"),
            "liquidity_score_source": merged_row.get("liquidity_score_source"),
            "spoofing_detection_mode": merged_row.get("spoofing_detection_mode"),
            "snapshot_spoofing_proxy_score": merged_row.get("snapshot_spoofing_proxy_score"),
            "liquidity_skew_score": merged_row.get("liquidity_skew_score"),
            "hmm_method": merged_row.get("hmm_method"),
            "hmm_regime_stability_score": merged_row.get("hmm_regime_stability_score"),
            "hmm_trend_drift_pct_v64": merged_row.get("hmm_trend_drift_pct_v64"),
            "wyckoff_structure_guard": merged_row.get("wyckoff_structure_guard"),
        })
        candidate["metrics"] = metrics
        candidate["microstructure_reliability"] = {
            "orderbook_available": merged_row.get("orderbook_available"),
            "orderbook_time_series_available": merged_row.get("orderbook_time_series_available"),
            "microstructure_weight": merged_row.get("microstructure_weight"),
            "order_flow_source": merged_row.get("order_flow_source"),
            "spoofing_detection_mode": merged_row.get("spoofing_detection_mode"),
            "warning": merged_row.get("microstructure_warning"),
        }
        exp = candidate.setdefault("explainability", {})
        exp["decision_fusion"] = {k: decision.get(k) for k in ("model", "posterior_pct", "regime_bucket", "dynamic_min_score", "dynamic_max_hazard", "ready_probability_pct", "wait_probability_pct")}
        exp["counterfactuals"] = decision.get("counterfactuals") or []
        factors = list(decision.get("factors") or [])
        exp["top_decision_factors"] = sorted(factors, key=lambda x: abs(safe_float(x.get("effect"))), reverse=True)[:8]
        reasons = list(candidate.get("no_trade_reasons") or [])
        for reason in gate.get("hard_reasons") or []:
            reasons.append(str(reason))
        if not bool(merged_row.get("orderbook_available")):
            reasons.append("Orderbook yok: mikrostructure limited, hard-veto yok")
        candidate["no_trade_reasons"] = list(dict.fromkeys(reasons))[:10]
        tags = list(candidate.get("tags") or [])
        tags.insert(0, "Bayesian Fusion")
        if not bool(merged_row.get("orderbook_available")):
            tags.append("Limited Microstructure")
        candidate["tags"] = list(dict.fromkeys([str(t) for t in tags if t]))[:8]
    except Exception as exc:
        candidate["v651_candidate_patch_error"] = str(exc)[:220]
    return candidate


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V651_ORIG_BUILD_ADVANCED(candidates, portfolio)
    out["decision_engine"] = {
        "version": VERSION,
        "method": "Bayesian log-odds fusion",
        "hard_veto_scope": "data_integrity_and_extreme_execution_only",
        "snapshot_spoofing_policy": "renamed_to_liquidity_skew_soft_penalty",
        "regime_conditional_thresholds": True,
    }
    out["note"] = (str(out.get("note") or "") + " v6.5.1 Bayesian fusion aktif; snapshot spoofing hard-veto kaldırıldı.").strip()
    return out


def candidates_to_csv(payload: Dict[str, Any]) -> str:  # type: ignore[override]
    base_text = _ASTRO_V651_ORIG_CANDIDATES_TO_CSV(payload)
    try:
        reader = csv.DictReader(io.StringIO(base_text.lstrip("\ufeff")))
        rows = list(reader)
        fields = list(reader.fieldnames or [])
        extras = [
            "decision_posterior_pct", "decision_regime_bucket", "dynamic_min_score", "dynamic_max_hazard",
            "microstructure_reliable", "orderbook_available", "order_flow_source", "spoofing_detection_mode",
            "snapshot_spoofing_proxy_score", "liquidity_skew_score", "hmm_method", "wyckoff_structure_guard",
        ]
        for e in extras:
            if e not in fields:
                fields.append(e)
        lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for bucket, items in ((payload.get("candidates") or {}).items()):
            for c in items or []:
                lookup[(str(bucket), str(c.get("pair") or ""))] = c
        for row in rows:
            c = lookup.get((str(row.get("bucket") or ""), str(row.get("pair") or ""))) or {}
            m = c.get("metrics") or {}
            d = c.get("decision_belief") or {}
            row.update({
                "decision_posterior_pct": d.get("posterior_pct") or m.get("decision_posterior_pct"),
                "decision_regime_bucket": d.get("regime_bucket") or m.get("decision_regime_bucket"),
                "dynamic_min_score": d.get("dynamic_min_score") or m.get("dynamic_min_score"),
                "dynamic_max_hazard": d.get("dynamic_max_hazard") or m.get("dynamic_max_hazard"),
                "microstructure_reliable": m.get("microstructure_reliable"),
                "orderbook_available": m.get("orderbook_available"),
                "order_flow_source": m.get("order_flow_source"),
                "spoofing_detection_mode": m.get("spoofing_detection_mode"),
                "snapshot_spoofing_proxy_score": m.get("snapshot_spoofing_proxy_score"),
                "liquidity_skew_score": m.get("liquidity_skew_score"),
                "hmm_method": m.get("hmm_method"),
                "wyckoff_structure_guard": m.get("wyckoff_structure_guard"),
            })
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return "\ufeff" + buf.getvalue()
    except Exception:
        return base_text

# ---------------------------------------------------------------------------
# v6.5.2 PATCH: Final Colab Decision-Fusion Guardrails
# ---------------------------------------------------------------------------
# Applied after v6.5.1 so these definitions are the last active definitions in
# the notebook package.  The goal is practical Colab-safe behavior:
# - no single microstructure feature can hard-veto an otherwise strong setup;
# - missing orderbook data is explicit and does not inject fake neutral scores;
# - snapshot walls/asymmetry are exposed as liquidity_skew, not real spoofing;
# - only time-series LOB spoof intensity may populate enhanced_spoofing_score;
# - regime-conditional Bayesian decision fusion remains the final status source.

VERSION = "v6.5.2-colab-decision-fusion"
try:
    HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.5.2-colab-decision-fusion/1.0"
except Exception:
    pass

_ASTRO_V652_PRE_PARSE_ORDERBOOK = parse_orderbook_metrics
_ASTRO_V652_PRE_ENSURE_DEFAULTS = ensure_v64_feature_defaults
_ASTRO_V652_PRE_ENRICH_ADVANCED = enrich_advanced_quant_fields
_ASTRO_V652_PRE_LIQUIDITY_GATE = liquidity_gate
_ASTRO_V652_PRE_BUILD_CANDIDATE = build_candidate
_ASTRO_V652_PRE_BUILD_ADVANCED = build_advanced_quant_intelligence
_ASTRO_V652_PRE_CANDIDATES_TO_CSV = candidates_to_csv


def _ag_v652_history_spoof(row: Dict[str, Any]) -> Optional[float]:
    for key in ("orderbook_history_spoofing_intensity", "spoofing_intensity", "spoofy_event_ratio", "lob_spoofing_intensity"):
        if row.get(key) is not None:
            val = safe_float(row.get(key), 0.0)
            return round(clamp(val * 100.0 if val <= 1.0 else val, 0.0, 100.0), 2)
    return None


def _ag_v652_has_real_orderbook(row: Dict[str, Any], raw_keys: Optional[set] = None) -> bool:
    raw_keys = raw_keys or set(row.keys())
    if row.get("orderbook_unavailable") or row.get("orderbook_error"):
        return False
    if "book_ok" in raw_keys and not bool(row.get("book_ok")):
        return False
    if "orderbook_snapshot_levels" in raw_keys:
        if safe_int(row.get("orderbook_snapshot_levels"), 0) <= 0:
            return False
    depth_bid_raw = "depth_bid_1pct_usdt" in raw_keys or "depth_bid_05pct_usdt" in raw_keys
    depth_ask_raw = "depth_ask_1pct_usdt" in raw_keys or "depth_ask_05pct_usdt" in raw_keys
    depth_total = (
        safe_float(row.get("depth_bid_1pct_usdt"), 0.0)
        + safe_float(row.get("depth_ask_1pct_usdt"), 0.0)
        + safe_float(row.get("depth_bid_05pct_usdt"), 0.0)
        + safe_float(row.get("depth_ask_05pct_usdt"), 0.0)
    )
    if depth_bid_raw and depth_ask_raw and depth_total > 0.0:
        return True
    if "orderbook_snapshot_levels" in raw_keys and safe_int(row.get("orderbook_snapshot_levels"), 0) > 0:
        return True
    # Do not trust default-filled book_imbalance/spread fields alone.  They are
    # often created by fallback code and were the source of false availability.
    explicit_true = "orderbook_available" in raw_keys and bool(row.get("orderbook_available"))
    explicit_book_fields = any(k in raw_keys for k in ("bids", "asks", "best_bid", "best_ask", "book_imbalance", "wall_ratio"))
    if explicit_true and explicit_book_fields and not ("book_ok" in raw_keys and not bool(row.get("book_ok"))):
        return True
    return False


def _ag_v652_snapshot_skew(row: Dict[str, Any]) -> Optional[float]:
    parts: List[float] = []
    if row.get("book_imbalance") is not None:
        parts.append(abs(safe_float(row.get("book_imbalance"), 0.0)))
    if row.get("wall_ratio") is not None:
        parts.append(clamp((safe_float(row.get("wall_ratio"), 1.0) - 1.0) * 11.0, 0.0, 100.0))
    for key in ("graph_spoofing_risk", "gnn_spoofing_risk", "enhanced_spoofing_score"):
        if row.get(key) is not None:
            parts.append(clamp(safe_float(row.get(key), 0.0), 0.0, 100.0))
    if not parts:
        return None
    return round(clamp(max(parts), 0.0, 100.0), 2)


def _ag_v652_normalize_microstructure(row: Dict[str, Any], raw_keys: Optional[set] = None) -> Dict[str, Any]:
    out = dict(row or {})
    raw_keys = raw_keys or set(out.keys())
    has_book = _ag_v652_has_real_orderbook(out, raw_keys)
    hist_spoof = _ag_v652_history_spoof(out)
    has_history = hist_spoof is not None

    out["orderbook_available"] = bool(has_book)
    out["microstructure_available"] = bool(has_book)
    out["orderbook_time_series_available"] = bool(has_history)
    out["microstructure_reliable"] = bool(has_book and has_history)
    out["microstructure_weight"] = 1.0 if has_history else (0.35 if has_book else 0.0)

    if not has_book:
        out["orderbook_unavailable"] = True
        out["orderbook_snapshot_levels"] = 0
        out["microstructure_quality"] = "unavailable"
        out["microstructure_warning"] = "Orderbook yok veya gecersiz; mikro yapı, spoofing ve order-flow metrikleri unavailable. Kararda hard-veto uygulanmadı."
        out["liquidity_score_source"] = "volume_proxy_limited_microstructure"
        out["orderbook_liquidity_score"] = None
        # Keep a volume-derived liquidity value only for coarse tradability.  It
        # is not treated as an orderbook microstructure score.
        if out.get("liquidity_score") is None or "liquidity_score" not in raw_keys:
            out["liquidity_score"] = round(infer_liquidity_from_volume(out), 2)
        for k in (
            "order_flow_imbalance_score", "aggressive_delta_score", "passive_delta_score",
            "cumulative_delta_score", "delta_price_divergence_score", "snapshot_wall_risk_score",
            "snapshot_spoofing_proxy_score", "liquidity_skew_score", "orderbook_asymmetry_score",
        ):
            out[k] = None
        out["enhanced_spoofing_score"] = hist_spoof if has_history else None
        if not has_history:
            out["graph_spoofing_risk"] = None
            out["gnn_spoofing_risk"] = None
        out["order_flow_source"] = "unavailable"
        out["spoofing_detection_mode"] = "disabled_without_lob_history"
        out["spoofing_time_series_required"] = True
        return out

    skew = _ag_v652_snapshot_skew(out)
    out["microstructure_quality"] = "lob_history" if has_history else "snapshot_only"
    out["liquidity_score_source"] = out.get("liquidity_score_source") or "orderbook_snapshot_plus_volume"
    out["order_flow_source"] = "orderbook_snapshot_proxy"
    out["orderbook_asymmetry_score"] = skew
    out["liquidity_skew_score"] = skew
    out["snapshot_wall_risk_score"] = skew
    out["snapshot_spoofing_proxy_score"] = skew
    if has_history:
        out["enhanced_spoofing_score"] = hist_spoof
        out["spoofing_detection_mode"] = "orderbook_time_series"
        out["microstructure_reliable"] = True
    else:
        out["enhanced_spoofing_score"] = None
        out["spoofing_detection_mode"] = "snapshot_liquidity_skew_only_no_spoof_claim"
        out["spoofing_time_series_required"] = True
        out["microstructure_reliable"] = False
        # Legacy graph/GNN spoof fields may still exist in reports, but are
        # capped as soft skew proxies so older displays cannot re-create a veto.
        if out.get("graph_spoofing_risk") is not None:
            out["graph_spoofing_risk"] = round(clamp(safe_float(out.get("graph_spoofing_risk"), 0.0), 0.0, 55.0), 2)
        if out.get("gnn_spoofing_risk") is not None:
            out["gnn_spoofing_risk"] = round(clamp(safe_float(out.get("gnn_spoofing_risk"), 0.0), 0.0, 55.0), 2)
    return out


def parse_orderbook_metrics(book: Dict[str, Any], last_price: float, quote_size_usdt: float = 100.0) -> Dict[str, Any]:  # type: ignore[override]
    raw_levels = 0
    try:
        raw_levels = int(len((book or {}).get("bids") or []) + len((book or {}).get("asks") or [])) if isinstance(book, dict) else 0
    except Exception:
        raw_levels = 0
    try:
        out = _ASTRO_V652_PRE_PARSE_ORDERBOOK(book, last_price, quote_size_usdt)
    except Exception as exc:
        out = {"book_ok": False, "orderbook_error": str(exc)[:160]}
    out["orderbook_snapshot_levels"] = raw_levels
    if raw_levels <= 0:
        out["book_ok"] = False
        out["orderbook_unavailable"] = True
    else:
        out.setdefault("book_ok", True)
    return _ag_v652_normalize_microstructure(out, set(out.keys()))


def ensure_v64_feature_defaults(row: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    raw_keys = set((row or {}).keys())
    out = _ASTRO_V652_PRE_ENSURE_DEFAULTS(row)
    out = _ag_v652_normalize_microstructure(out, raw_keys)
    out.setdefault("hmm_method", "heuristic_latent_regime_proxy_not_true_hmm")
    out.setdefault("hmm_regime_stability_score", round(clamp(100.0 - abs(safe_float(out.get("hmm_bull_prob"), 33.0) - safe_float(out.get("hmm_crash_prob"), 18.0)) * 0.60, 0, 100), 2))
    out.setdefault("hmm_trend_drift_pct_v64", round(safe_float(out.get("ret_12_pct"), 0.0), 3))
    out["decision_engine_version"] = VERSION
    return out


def enrich_advanced_quant_fields(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V652_PRE_ENRICH_ADVANCED(row, regime, settings)
    return _ag_v652_normalize_microstructure(out, set((row or {}).keys()))


def liquidity_gate(row: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    r = ensure_v64_feature_defaults(row)
    liquidity = clamp(safe_float(r.get("liquidity_score"), infer_liquidity_from_volume(r)), 0, 100)
    spread = safe_float(r.get("spread_bps"), 0.0)
    slippage = safe_float(r.get("expected_slippage_bps_100usdt"), 0.0)
    depth_1 = safe_float(r.get("depth_bid_1pct_usdt"), 0.0) + safe_float(r.get("depth_ask_1pct_usdt"), 0.0)
    info_edge = safe_float(r.get("information_edge_score"), 45.0)
    inventory_risk = safe_float(r.get("inventory_risk_score"), 50.0)
    entropy = safe_float(r.get("entropy_penalty"), 0.0)
    micro_available = bool(r.get("orderbook_available"))
    hard_reasons: List[str] = []
    soft_reasons: List[str] = []

    if not micro_available:
        soft_reasons.append("Orderbook unavailable: microstructure/spoofing weight=0; hard-veto yok")
    if liquidity < safe_float(settings.get("min_liquidity"), 40.0):
        soft_reasons.append(f"Likidite {liquidity:.1f} < tercih eşiği {safe_float(settings.get('min_liquidity'), 40.0):.1f}; posterior penalty")
    if micro_available and spread > 180.0:
        hard_reasons.append(f"Execution data-integrity: spread {spread:.1f} bps asiri genis")
    elif micro_available and spread > 80.0:
        soft_reasons.append(f"Spread {spread:.1f} bps genis")
    if micro_available and slippage > 300.0:
        hard_reasons.append(f"Execution data-integrity: 100 USDT slippage {slippage:.1f} bps asiri")
    elif micro_available and slippage > 120.0:
        soft_reasons.append(f"100 USDT slippage {slippage:.1f} bps yuksek")
    if micro_available and depth_1 > 0 and depth_1 < 900.0:
        hard_reasons.append("Execution data-integrity: 1% orderbook depth kritik zayif")
    elif micro_available and depth_1 > 0 and depth_1 < 2500.0:
        soft_reasons.append("1% orderbook depth zayif")
    if entropy >= 43.0:
        soft_reasons.append(f"Entropy penalty yuksek: {entropy:.1f}")
    if info_edge < 28.0:
        soft_reasons.append(f"Mutual-information/lead-lag edge zayif: {info_edge:.1f}; veto degil")
    if inventory_risk >= 92.0:
        soft_reasons.append(f"HJB inventory risk kritik: {inventory_risk:.1f}; posterior penalty")
    elif inventory_risk >= 82.0:
        soft_reasons.append(f"HJB inventory risk yuksek: {inventory_risk:.1f}")
    snap = r.get("snapshot_spoofing_proxy_score")
    if snap is not None and safe_float(snap) >= 78.0:
        soft_reasons.append(f"Snapshot liquidity skew {safe_float(snap):.1f}; spoofing kaniti degil, soft penalty")
    hist = r.get("enhanced_spoofing_score")
    if hist is not None and bool(r.get("orderbook_time_series_available")) and safe_float(hist) >= 92.0:
        soft_reasons.append(f"LOB-history spoofing intensity {safe_float(hist):.1f}; posterior penalty")
    if not hard_reasons and not soft_reasons:
        soft_reasons.append("Likidite/data-integrity kapisi gecti")
    return {
        "passed": not hard_reasons,
        "hard_block": bool(hard_reasons),
        "raw_liquidity_score": r.get("liquidity_score"),
        "liquidity_score": round(liquidity, 2),
        "spread_bps": round(spread, 2),
        "expected_slippage_bps_100usdt": round(slippage, 2),
        "depth_1pct_usdt": round(depth_1, 2),
        "entropy_penalty": round(entropy, 2),
        "information_edge_score": round(info_edge, 2),
        "inventory_risk_score": round(inventory_risk, 2),
        "enhanced_spoofing_score": r.get("enhanced_spoofing_score"),
        "snapshot_spoofing_proxy_score": r.get("snapshot_spoofing_proxy_score"),
        "liquidity_skew_score": r.get("liquidity_skew_score"),
        "microstructure_reliable": bool(r.get("microstructure_reliable")),
        "microstructure_available": bool(r.get("microstructure_available")),
        "microstructure_weight": safe_float(r.get("microstructure_weight"), 0.0),
        "orderbook_available": bool(r.get("orderbook_available")),
        "orderbook_time_series_available": bool(r.get("orderbook_time_series_available")),
        "order_flow_source": r.get("order_flow_source"),
        "spoofing_detection_mode": r.get("spoofing_detection_mode"),
        "reasons": (hard_reasons + soft_reasons)[:8],
        "soft_reasons": soft_reasons[:8],
        "hard_reasons": hard_reasons[:6],
    }


def build_candidate(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    candidate = _ASTRO_V652_PRE_BUILD_CANDIDATE(row, regime, settings)
    try:
        metrics = dict(candidate.get("metrics") or {})
        merged_row = ensure_v64_feature_defaults({**dict(row or {}), **metrics})
        if isinstance(candidate.get("positioning"), dict):
            merged_row.update(candidate.get("positioning") or {})
        gate = liquidity_gate(merged_row, settings)
        score = candidate.get("score") if isinstance(candidate.get("score"), dict) else {}
        if not score:
            score = {"score": safe_float(candidate.get("final_score"), 0.0), "components": metrics.get("score_components") or {}}
        confidence = candidate.get("confidence") or {}
        playbook = candidate.get("playbook") or {}
        expectancy = candidate.get("expectancy") or {}
        decision = _ag_v651_decision_fusion(merged_row, score, confidence, gate, settings, playbook, expectancy, regime)
        decision["model"] = "v6.5.2_bayesian_log_odds_fusion_no_snapshot_spoof_veto"
        candidate["status_before_v652_guardrails"] = candidate.get("status")
        candidate["status"] = decision.get("status", candidate.get("status"))
        candidate["decision_belief"] = decision
        candidate["liquidity_gate"] = gate
        metrics.update({
            "decision_engine_version": VERSION,
            "decision_posterior_pct": decision.get("posterior_pct"),
            "decision_regime_bucket": decision.get("regime_bucket"),
            "dynamic_min_score": decision.get("dynamic_min_score"),
            "dynamic_max_hazard": decision.get("dynamic_max_hazard"),
            "microstructure_available": merged_row.get("microstructure_available"),
            "microstructure_reliable": merged_row.get("microstructure_reliable"),
            "microstructure_weight": merged_row.get("microstructure_weight"),
            "microstructure_warning": merged_row.get("microstructure_warning"),
            "orderbook_available": merged_row.get("orderbook_available"),
            "orderbook_time_series_available": merged_row.get("orderbook_time_series_available"),
            "order_flow_source": merged_row.get("order_flow_source"),
            "spoofing_detection_mode": merged_row.get("spoofing_detection_mode"),
            "enhanced_spoofing_score": merged_row.get("enhanced_spoofing_score"),
            "snapshot_spoofing_proxy_score": merged_row.get("snapshot_spoofing_proxy_score"),
            "liquidity_skew_score": merged_row.get("liquidity_skew_score"),
            "orderbook_asymmetry_score": merged_row.get("orderbook_asymmetry_score"),
        })
        candidate["metrics"] = metrics
        candidate["microstructure_reliability"] = {
            "orderbook_available": merged_row.get("orderbook_available"),
            "orderbook_time_series_available": merged_row.get("orderbook_time_series_available"),
            "microstructure_available": merged_row.get("microstructure_available"),
            "microstructure_reliable": merged_row.get("microstructure_reliable"),
            "microstructure_weight": merged_row.get("microstructure_weight"),
            "order_flow_source": merged_row.get("order_flow_source"),
            "spoofing_detection_mode": merged_row.get("spoofing_detection_mode"),
            "warning": merged_row.get("microstructure_warning"),
        }
        exp = candidate.setdefault("explainability", {})
        exp["decision_fusion"] = {k: decision.get(k) for k in ("model", "posterior_pct", "regime_bucket", "dynamic_min_score", "dynamic_max_hazard", "ready_probability_pct", "wait_probability_pct")}
        exp["counterfactuals"] = decision.get("counterfactuals") or []
        exp["top_decision_factors"] = sorted(list(decision.get("factors") or []), key=lambda x: abs(safe_float(x.get("effect"))), reverse=True)[:8]
        exp["microstructure_policy"] = "Snapshot wall/asymmetry is liquidity_skew only; enhanced_spoofing_score requires LOB time-series."
        reasons = list(candidate.get("no_trade_reasons") or [])
        if not bool(merged_row.get("orderbook_available")):
            reasons.append("Orderbook unavailable: limited microstructure, spoof hard-veto disabled")
        if merged_row.get("snapshot_spoofing_proxy_score") is not None:
            reasons.append("Snapshot liquidity skew is soft evidence, not a spoofing veto")
        for reason in gate.get("hard_reasons") or []:
            reasons.append(str(reason))
        candidate["no_trade_reasons"] = list(dict.fromkeys([str(x) for x in reasons if x]))[:10]
        tags = list(candidate.get("tags") or [])
        tags.insert(0, "v6.5.2 Decision Fusion")
        if not bool(merged_row.get("orderbook_available")):
            tags.append("Limited Microstructure")
        if merged_row.get("spoofing_detection_mode"):
            tags.append(str(merged_row.get("spoofing_detection_mode")))
        candidate["tags"] = list(dict.fromkeys([str(t) for t in tags if t]))[:10]
    except Exception as exc:
        candidate["v652_candidate_patch_error"] = str(exc)[:240]
    return candidate


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V652_PRE_BUILD_ADVANCED(candidates, portfolio)
    out["decision_engine"] = {
        "version": VERSION,
        "method": "Bayesian log-odds fusion with regime-conditional thresholds",
        "hard_veto_scope": "data_integrity_and_extreme_execution_only",
        "snapshot_spoofing_policy": "disabled_as_spoofing; reported as liquidity_skew soft evidence",
        "missing_orderbook_policy": "explicit unavailable flag + zero microstructure weight",
        "counterfactual_explainability": True,
    }
    out["note"] = (str(out.get("note") or "") + " v6.5.2 aktif: hard-veto zinciri kaldirildi, snapshot spoofing veto degil.").strip()
    return out


def candidates_to_csv(payload: Dict[str, Any]) -> str:  # type: ignore[override]
    base_text = _ASTRO_V652_PRE_CANDIDATES_TO_CSV(payload)
    try:
        reader = csv.DictReader(io.StringIO(base_text.lstrip("\ufeff")))
        rows = list(reader)
        fields = list(reader.fieldnames or [])
        extras = [
            "decision_engine_version", "decision_posterior_pct", "decision_regime_bucket", "dynamic_min_score", "dynamic_max_hazard",
            "microstructure_available", "microstructure_reliable", "microstructure_weight", "microstructure_warning",
            "orderbook_available", "orderbook_time_series_available", "order_flow_source", "spoofing_detection_mode",
            "enhanced_spoofing_score", "snapshot_spoofing_proxy_score", "liquidity_skew_score", "orderbook_asymmetry_score",
        ]
        for e in extras:
            if e not in fields:
                fields.append(e)
        lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for bucket, items in ((payload.get("candidates") or {}).items()):
            for c in items or []:
                lookup[(str(bucket), str(c.get("pair") or ""))] = c
        for row in rows:
            c = lookup.get((str(row.get("bucket") or ""), str(row.get("pair") or ""))) or {}
            m = c.get("metrics") or {}
            d = c.get("decision_belief") or {}
            for key in extras:
                row[key] = d.get(key) if key in d else m.get(key)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return "\ufeff" + buf.getvalue()
    except Exception:
        return base_text

# ---------------------------------------------------------------------------
# v6.6.0 PATCH: Full USDT Market Scan + LOB Time-Series Spoofing + Wyckoff v2
# ---------------------------------------------------------------------------
# This patch is appended last so it overrides the active v6.5.2 definitions.
# Goals:
# - Add OKX spot public REST as an additional non-Binance-TR data source.
# - Let Quant v6 direct scan cover the full USDT market when max_pairs <= 0.
# - Exclude leveraged / ETF token pairs (BULL, BEAR, 2L/2S/3L/3S/5L/5S, UP/DOWN, ETF).
# - Collect short LOB snapshot time-series in Colab and derive spoofing intensity
#   only from order lifecycle disappearance patterns, never from a single snapshot.
# - Remove snapshot liquidity-skew penalty from the decision posterior entirely.
# - Improve Wyckoff from brittle price-level rules to a sequence-structure
#   probabilistic classifier with a supervised-model hook note.
# - Add playbook-specific quick backtests and feed their expectancy into decisions.

VERSION = "v6.6.1-okx-visible-full-usdt-market"
try:
    HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.6.0-lob-market-wyckoff/1.0"
except Exception:
    pass

_ASTRO_V660_PRE_NORMALIZE_DIRECT_EXCHANGE = normalize_direct_exchange
_ASTRO_V660_PRE_DEFAULT_TRADE_URL = default_trade_url
_ASTRO_V660_PRE_MAKE_PUBLIC_CLIENT = make_public_client
_ASTRO_V660_PRE_BUILD_UNIVERSE = build_universe
_ASTRO_V660_PRE_PARSE_ORDERBOOK = parse_orderbook_metrics
_ASTRO_V660_PRE_COMPUTE_WYCKOFF = compute_wyckoff_features
_ASTRO_V660_PRE_COMPUTE_CANDLE_FEATURES = compute_candle_features
_ASTRO_V660_PRE_EXPECTANCY_FROM_ROW = expectancy_from_row
_ASTRO_V660_PRE_REGIME_CONTEXT = _ag_v651_regime_context
_ASTRO_V660_PRE_DECISION_FUSION = _ag_v651_decision_fusion
_ASTRO_V660_PRE_DECIDE_STATUS = decide_status
_ASTRO_V660_PRE_BUILD_ADVANCED = build_advanced_quant_intelligence
_ASTRO_V660_PRE_CANDIDATES_TO_CSV = candidates_to_csv
_ASTRO_V660_PRE_RUN_DIRECT_SCAN = run_direct_quant_scan
try:
    _ASTRO_V660_ORIG_GATE_FETCH_ORDER_BOOK = GatePublicClient.fetch_order_book
except Exception:
    _ASTRO_V660_ORIG_GATE_FETCH_ORDER_BOOK = None
try:
    _ASTRO_V660_ORIG_BINANCE_TR_FETCH_ORDER_BOOK = BinanceTRPublicClient.fetch_order_book
except Exception:
    _ASTRO_V660_ORIG_BINANCE_TR_FETCH_ORDER_BOOK = None

LEVERAGED_PAIR_RE = re.compile(
    r"(?:^|[_\-])(?:2L|2S|3L|3S|5L|5S)(?:$|[_\-])|"
    r"(?:2L|2S|3L|3S|5L|5S|BULL|BEAR|UP|DOWN|HALF|HEDGE|MOON|ETF)$",
    re.IGNORECASE,
)


def normalize_direct_exchange(exchange: Any = "gateio") -> str:  # type: ignore[override]
    value = str(exchange or "gateio").strip().lower().replace(".", "").replace("-", "_").replace(" ", "_")
    if value in {"auto", "fallback", "best", "multi"}:
        return "auto"
    if value in {"okx", "okex", "okx_spot", "okxspot"}:
        return "okx"
    if value in {"binance_tr", "trbinance", "tr_binance", "binancetr", "binancetrcom", "trbinancecom", "binancetrcomtr"}:
        return "binance_tr"
    if value in {"gate", "gateio", "gate_io"}:
        return "gateio"
    return "gateio"


def default_trade_url(pair: Any, exchange: Any = "gateio") -> str:  # type: ignore[override]
    exchange_id = normalize_direct_exchange(exchange)
    pair_norm = normalize_pair_symbol(pair, exchange="gateio" if exchange_id == "auto" else exchange_id)
    if not pair_norm:
        return ""
    if exchange_id == "binance_tr":
        return f"https://www.binance.tr/trade/{pair_norm}"
    if exchange_id == "okx":
        return f"https://www.okx.com/trade-spot/{pair_norm.replace('_', '-').lower()}"
    return f"https://www.gate.io/trade/{pair_norm}"


def _ag_v660_okx_inst(pair: Any) -> str:
    return normalize_pair_symbol(pair, exchange="gateio").replace("_", "-").upper()


class OKXPublicClient:
    """OKX spot public REST client; no API key is used."""

    def __init__(self, bases: Optional[Sequence[str]] = None, timeout: int = 15, budget: Optional[GateApiBudget] = None):
        self.bases = [str(x).rstrip("/") for x in (bases or ["https://www.okx.com"]) if str(x or "").strip()]
        self.timeout = int(timeout)
        self.budget = budget or GateApiBudget(market_rps=5.0, candle_rps=4.0, book_rps=2.0)
        self.active_base = self.bases[0] if self.bases else "https://www.okx.com"
        self.session = requests.Session()
        self.session.trust_env = True
        retry = Retry(
            total=2,
            connect=2,
            read=2,
            status=2,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
            backoff_factor=0.35,
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def get(self, path: str, params: Optional[Dict[str, Any]] = None, bucket: str = "market") -> Any:
        last_error = ""
        for base in self.bases:
            url = base + path
            try:
                self.budget.acquire(bucket)
                resp = self.session.get(url, params=params or {}, headers=HEADERS, timeout=self.timeout)
                if resp.status_code >= 400:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:220]}"
                    continue
                payload = resp.json()
                if isinstance(payload, dict) and str(payload.get("code", "0")) not in {"0", ""}:
                    last_error = f"OKX code={payload.get('code')} msg={payload.get('msg')}"
                    continue
                self.active_base = base
                return payload
            except Exception as exc:
                last_error = str(exc)
        raise RuntimeError(f"OKX public endpoint failed: {last_error}")

    def fetch_currency_pairs(self) -> List[Dict[str, Any]]:
        payload = self.get("/api/v5/public/instruments", params={"instType": "SPOT"}, bucket="market")
        data = payload.get("data") if isinstance(payload, dict) else payload
        rows: List[Dict[str, Any]] = []
        for item in data or []:
            if not isinstance(item, dict):
                continue
            inst = str(item.get("instId") or "").upper()
            base = str(item.get("baseCcy") or "").upper()
            quote = str(item.get("quoteCcy") or "").upper()
            state = str(item.get("state") or "live").lower()
            if not inst or not base or not quote or state not in {"live", "tradable", "trading"}:
                continue
            pair = inst.replace("-", "_")
            rows.append({
                "currency_pair": pair,
                "symbol": pair,
                "base": base,
                "quote": quote,
                "baseAsset": base,
                "quoteAsset": quote,
                "base_name": base,
                "type": "normal",
                "trade_status": "tradable",
                "exchange": "okx",
                "trade_url": default_trade_url(pair, "okx"),
                "instId": inst,
            })
        return rows

    def _transform_ticker(self, item: Dict[str, Any]) -> Dict[str, Any]:
        inst = str(item.get("instId") or "").upper()
        pair = inst.replace("-", "_")
        base, quote = (pair.split("_", 1) + [""])[:2] if "_" in pair else (pair, "")
        last = safe_float(item.get("last"), 0.0)
        open24 = safe_float(item.get("open24h"), 0.0)
        chg = ((last / open24) - 1.0) * 100.0 if last > 0 and open24 > 0 else 0.0
        base_vol = safe_float(item.get("vol24h"), 0.0)
        quote_vol = safe_float(item.get("volCcy24h") or item.get("volCcyQuote24h"), 0.0)
        if quote_vol <= 0 and base_vol > 0 and last > 0:
            quote_vol = base_vol * last
        return {
            "currency_pair": pair,
            "symbol": pair,
            "base": base,
            "quote": quote,
            "baseAsset": base,
            "quoteAsset": quote,
            "last": last,
            "close": last,
            "quote_volume": quote_vol,
            "quoteVolume": quote_vol,
            "change_percentage": chg,
            "high_24h": safe_float(item.get("high24h"), last),
            "low_24h": safe_float(item.get("low24h"), last),
            "highest_bid": safe_float(item.get("bidPx"), 0.0),
            "lowest_ask": safe_float(item.get("askPx"), 0.0),
            "exchange": "okx",
            "trade_url": default_trade_url(pair, "okx"),
        }

    def fetch_tickers(self) -> List[Dict[str, Any]]:
        payload = self.get("/api/v5/market/tickers", params={"instType": "SPOT"}, bucket="market")
        data = payload.get("data") if isinstance(payload, dict) else payload
        return [self._transform_ticker(x) for x in (data or []) if isinstance(x, dict)]

    def fetch_ticker_for_pair(self, pair: str) -> Dict[str, Any]:
        inst = _ag_v660_okx_inst(pair)
        payload = self.get("/api/v5/market/ticker", params={"instId": inst}, bucket="market")
        data = payload.get("data") if isinstance(payload, dict) else payload
        if isinstance(data, list) and data:
            return self._transform_ticker(data[0])
        raise RuntimeError(f"OKX ticker not found: {pair}")

    def fetch_candles(self, pair: str, interval: str = "1h", limit: int = 180) -> pd.DataFrame:
        inst = _ag_v660_okx_inst(pair)
        bar = {"15m": "15m", "1h": "1H", "4h": "4H", "1d": "1D"}.get(str(interval), "1H")
        lim = int(clamp(safe_float(limit, 180), 20, 300))
        payload = None
        last_error = ""
        for path in ("/api/v5/market/candles", "/api/v5/market/history-candles"):
            try:
                payload = self.get(path, params={"instId": inst, "bar": bar, "limit": lim}, bucket="candle")
                break
            except Exception as exc:
                last_error = str(exc)
                payload = None
        if payload is None:
            raise RuntimeError(f"OKX candles failed: {last_error}")
        data = payload.get("data") if isinstance(payload, dict) else payload
        rows = []
        for r in data or []:
            if not isinstance(r, (list, tuple)) or len(r) < 6:
                continue
            ts = safe_int(r[0], 0)
            quote_vol = safe_float(r[7], 0.0) if len(r) > 7 else 0.0
            if quote_vol <= 0:
                quote_vol = safe_float(r[6], 0.0) if len(r) > 6 else 0.0
            rows.append({
                "timestamp": int(ts // 1000 if ts > 10_000_000_000 else ts),
                "open": safe_float(r[1]),
                "high": safe_float(r[2]),
                "low": safe_float(r[3]),
                "close": safe_float(r[4]),
                "volume": safe_float(r[5]),
                "quote_volume": quote_vol,
            })
        df = pd.DataFrame(rows)
        if df.empty:
            raise RuntimeError(f"OKX candles empty: {pair} {interval}")
        df = df.sort_values("timestamp").drop_duplicates("timestamp").tail(lim).reset_index(drop=True)
        return df

    def _fetch_order_book_once(self, pair: str, limit: int = 50) -> Dict[str, Any]:
        inst = _ag_v660_okx_inst(pair)
        sz = int(clamp(safe_float(limit, 50), 1, 400))
        payload = self.get("/api/v5/market/books", params={"instId": inst, "sz": sz}, bucket="book")
        data = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(data, list) or not data:
            raise RuntimeError(f"OKX order book empty: {pair}")
        item = data[0]
        return {"bids": item.get("bids") or [], "asks": item.get("asks") or [], "ts": item.get("ts"), "exchange": "okx"}

    def fetch_order_book(self, pair: str, limit: int = 50) -> Dict[str, Any]:
        return _ag_v660_collect_lob_snapshots(lambda: self._fetch_order_book_once(pair, limit=limit), pair=pair, limit=limit)

    def fetch_lowcap_tokens(self) -> List[str]:
        return []


def make_public_client(exchange: Any = "gateio", timeout: int = 15) -> Any:  # type: ignore[override]
    exchange_id = normalize_direct_exchange(exchange)
    if exchange_id == "okx":
        return OKXPublicClient(timeout=timeout)
    if exchange_id == "auto":
        return GatePublicClient(timeout=timeout)
    return _ASTRO_V660_PRE_MAKE_PUBLIC_CLIENT(exchange_id, timeout=timeout)


def _ag_v660_is_leveraged_or_etf(base: Any, pair: Any = "", meta: Optional[Dict[str, Any]] = None) -> bool:
    base_u = str(base or "").upper().replace("-", "_").replace("/", "_")
    pair_u = str(pair or base_u).upper().replace("-", "_").replace("/", "_")
    meta = meta or {}
    type_blob = " ".join(str(meta.get(k, "")) for k in ("type", "product_type", "lever", "category", "label", "tags", "name", "base_name")).upper()
    if LEVERAGED_PAIR_RE.search(base_u) or LEVERAGED_PAIR_RE.search(pair_u):
        return True
    suffixes = ("2L", "2S", "3L", "3S", "5L", "5S", "BULL", "BEAR", "UP", "DOWN", "HALF", "HEDGE", "MOON", "ETF")
    if base_u.endswith(suffixes):
        return True
    if any(term in type_blob for term in ("LEVER", "ETF", "BULL", "BEAR", "3L", "3S", "5L", "5S", "2L", "2S")):
        return True
    return False


def build_universe(  # type: ignore[override]
    tickers: Sequence[Dict[str, Any]],
    meta: Optional[Dict[str, Dict[str, Any]]] = None,
    lowcap_tokens: Optional[Sequence[str]] = None,
    min_quote_volume: float = 150_000.0,
    limit: int = 120,
    quote_assets: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    meta = meta or {}
    quote_whitelist = {str(x).upper() for x in (quote_assets or ("USDT",)) if str(x or "").strip()}
    lowcap = {str(x).upper() for x in (lowcap_tokens or [])}
    rows: List[Dict[str, Any]] = []
    seen: set = set()
    for t in tickers or []:
        pair = str(t.get("currency_pair") or t.get("symbol") or t.get("instId") or "").upper().strip().replace("-", "_").replace("/", "_")
        if "_" not in pair:
            base_hint = str(t.get("base") or t.get("baseAsset") or t.get("baseCcy") or "").upper()
            quote_hint = str(t.get("quote") or t.get("quoteAsset") or t.get("quoteCcy") or "").upper()
            if base_hint and quote_hint:
                pair = f"{base_hint}_{quote_hint}"
            else:
                compact = pair_to_compact_symbol(pair)
                found = next((p for p in meta if pair_to_compact_symbol(p) == compact), "")
                pair = found or normalize_pair_symbol(pair, default_quote=next(iter(quote_whitelist or {"USDT"})), exchange=t.get("exchange") or "gateio")
        if "_" not in pair:
            continue
        base, quote = pair.rsplit("_", 1)
        if quote_whitelist and quote not in quote_whitelist:
            continue
        m = meta.get(pair, {})
        exchange = normalize_direct_exchange(t.get("exchange") or m.get("exchange") or "gateio")
        if base in STABLE_BASES:
            continue
        if _ag_v660_is_leveraged_or_etf(base, pair, m):
            continue
        trade_status = str(m.get("trade_status") or m.get("state") or "tradable").lower()
        if trade_status not in {"tradable", "trading", "enabled", "live"}:
            continue
        if safe_int(m.get("st_tag"), 0) == 1 or safe_int(m.get("delisting_time"), 0) > 0:
            continue
        quote_vol = safe_float(t.get("quote_volume") or t.get("quoteVolume") or t.get("quote_volume_24h") or t.get("volCcy24h"), 0.0)
        last = safe_float(t.get("last") or t.get("lastPrice") or t.get("close"), 0.0)
        if quote_vol <= 0 and safe_float(t.get("volume") or t.get("vol24h"), 0.0) > 0 and last > 0:
            quote_vol = safe_float(t.get("volume") or t.get("vol24h"), 0.0) * last
        if safe_float(min_quote_volume, 0.0) > 0 and quote_vol < safe_float(min_quote_volume):
            continue
        if last <= 0:
            continue
        if pair in seen:
            continue
        seen.add(pair)
        chg = safe_float(t.get("change_percentage") or t.get("priceChangePercent") or t.get("change_pct_24h"), 0.0)
        high24 = safe_float(t.get("high_24h") or t.get("highPrice"), last)
        low24 = safe_float(t.get("low_24h") or t.get("lowPrice"), last)
        highest_bid = safe_float(t.get("highest_bid") or t.get("bidPrice"), 0.0)
        lowest_ask = safe_float(t.get("lowest_ask") or t.get("askPrice"), 0.0)
        spread_proxy = 0.0
        if highest_bid > 0 and lowest_ask > 0:
            spread_proxy = (lowest_ask - highest_bid) / ((lowest_ask + highest_bid) / 2.0) * 10_000.0
        rows.append({
            "exchange": exchange,
            "pair": pair,
            "quote_asset": quote,
            "base": base,
            "base_name": m.get("base_name") or m.get("base") or base,
            "last_price": last,
            "quote_volume_24h": quote_vol,
            "change_pct_24h": chg,
            "high_24h": high24,
            "low_24h": low24,
            "spread_proxy_bps": round(max(0.0, spread_proxy), 3),
            "lowcap_flag": base in lowcap,
            "leveraged_or_etf_excluded": False,
            "trade_url": t.get("trade_url") or m.get("trade_url") or default_trade_url(pair, exchange),
        })
    rows.sort(key=lambda r: (-safe_float(r.get("quote_volume_24h"), 0.0), -abs(safe_float(r.get("change_pct_24h"), 0.0))))
    lim = int(safe_float(limit, 0.0))
    if lim <= 0:
        return rows
    return rows[:max(1, lim)]


def _ag_v660_lob_history_settings() -> Tuple[bool, int, float]:
    enabled = _env_bool("ASTROGATE_LOB_HISTORY_ENABLED", True) if "_env_bool" in globals() else str(os.environ.get("ASTROGATE_LOB_HISTORY_ENABLED", "1")).lower() not in {"0", "false", "no"}
    snapshots = int(clamp(safe_float(os.environ.get("ASTROGATE_LOB_HISTORY_SNAPSHOTS"), 4), 1, 12))
    interval = float(clamp(safe_float(os.environ.get("ASTROGATE_LOB_HISTORY_INTERVAL_SEC"), 0.35), 0.05, 3.0))
    return bool(enabled), snapshots, interval


def _ag_v660_collect_lob_snapshots(fetch_once, pair: str = "", limit: int = 50) -> Dict[str, Any]:
    enabled, snapshots, interval = _ag_v660_lob_history_settings()
    n = snapshots if enabled else 1
    books: List[Dict[str, Any]] = []
    last_error = ""
    for i in range(max(1, n)):
        try:
            book = fetch_once()
            if not isinstance(book, dict):
                book = {"bids": [], "asks": [], "raw_book": book}
            book = dict(book)
            book.setdefault("bids", [])
            book.setdefault("asks", [])
            book["_snapshot_ts"] = time.time()
            book["_snapshot_index"] = i
            books.append(book)
        except Exception as exc:
            last_error = str(exc)
            if not books:
                raise
        if i < n - 1:
            time.sleep(interval)
    latest = dict(books[-1]) if books else {"bids": [], "asks": [], "orderbook_error": last_error}
    latest["orderbook_snapshots"] = [
        {"ts": safe_float(b.get("_snapshot_ts"), time.time()), "bids": b.get("bids") or [], "asks": b.get("asks") or []}
        for b in books
    ]
    latest["lob_history_enabled"] = bool(enabled)
    latest["lob_history_requested_snapshots"] = int(n)
    latest["lob_history_collected_snapshots"] = int(len(books))
    latest["lob_history_pair"] = str(pair or "")
    if last_error:
        latest["lob_history_partial_error"] = last_error[:180]
    return latest


if _ASTRO_V660_ORIG_GATE_FETCH_ORDER_BOOK is not None:
    def _ag_v660_gate_fetch_order_book(self, pair: str, limit: int = 50) -> Dict[str, Any]:
        return _ag_v660_collect_lob_snapshots(lambda: _ASTRO_V660_ORIG_GATE_FETCH_ORDER_BOOK(self, pair, limit=limit), pair=pair, limit=limit)
    GatePublicClient.fetch_order_book = _ag_v660_gate_fetch_order_book  # type: ignore[assignment]

if _ASTRO_V660_ORIG_BINANCE_TR_FETCH_ORDER_BOOK is not None:
    def _ag_v660_binance_tr_fetch_order_book(self, pair: str, limit: int = 50) -> Dict[str, Any]:
        return _ag_v660_collect_lob_snapshots(lambda: _ASTRO_V660_ORIG_BINANCE_TR_FETCH_ORDER_BOOK(self, pair, limit=limit), pair=pair, limit=limit)
    BinanceTRPublicClient.fetch_order_book = _ag_v660_binance_tr_fetch_order_book  # type: ignore[assignment]


def _ag_v660_parse_side_levels(levels: Any) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for level in levels or []:
        try:
            if isinstance(level, dict):
                price = safe_float(level.get("price") or level.get("p") or level.get("px"), 0.0)
                amount = safe_float(level.get("amount") or level.get("size") or level.get("qty") or level.get("sz"), 0.0)
            elif isinstance(level, (list, tuple)) and len(level) >= 2:
                price = safe_float(level[0], 0.0)
                amount = safe_float(level[1], 0.0)
            else:
                continue
            if price > 0 and amount > 0:
                out.append((price, amount))
        except Exception:
            continue
    return out


def _ag_v660_lob_history_spoof_features(book: Dict[str, Any], last_price: float = 0.0) -> Dict[str, Any]:
    snapshots_raw = (book or {}).get("orderbook_snapshots") or []
    snapshots: List[Dict[str, Any]] = []
    for snap in snapshots_raw:
        if not isinstance(snap, dict):
            continue
        bids = _ag_v660_parse_side_levels(snap.get("bids"))[:24]
        asks = _ag_v660_parse_side_levels(snap.get("asks"))[:24]
        if bids or asks:
            snapshots.append({"ts": safe_float(snap.get("ts"), time.time()), "bids": bids, "asks": asks})
    if len(snapshots) < 2:
        return {
            "orderbook_time_series_available": False,
            "lob_history_snapshots": len(snapshots),
            "lob_spoofing_method": "disabled_less_than_2_snapshots",
        }
    first_ts = safe_float(snapshots[0].get("ts"), 0.0)
    last_ts = safe_float(snapshots[-1].get("ts"), first_ts)
    obs_seconds = max(0.0, last_ts - first_ts)
    all_quotes: List[float] = []
    records: Dict[Tuple[str, int], Dict[str, Any]] = {}
    total_levels = 0
    vanished_levels = 0
    prev_keys: set = set()
    for idx, snap in enumerate(snapshots):
        bids = snap["bids"]
        asks = snap["asks"]
        best_bid = bids[0][0] if bids else 0.0
        best_ask = asks[0][0] if asks else 0.0
        mid = (best_bid + best_ask) / 2.0 if best_bid > 0 and best_ask > 0 else safe_float(last_price, 0.0)
        current_keys: set = set()
        for side, levels in (("bid", bids), ("ask", asks)):
            for price, amount in levels:
                quote = price * amount
                if quote <= 0:
                    continue
                all_quotes.append(quote)
                total_levels += 1
                if mid > 0:
                    bucket = int(round(((price / mid) - 1.0) * 10_000.0))
                else:
                    bucket = int(round(price * 1_000_000.0))
                key = (side, bucket)
                current_keys.add(key)
                rec = records.setdefault(key, {"side": side, "first": idx, "last": idx, "quotes": [], "times": []})
                rec["last"] = idx
                rec["quotes"].append(quote)
                rec["times"].append(safe_float(snap.get("ts"), first_ts))
        if idx > 0:
            vanished_levels += len(prev_keys - current_keys)
        prev_keys = current_keys
    median_quote = float(np.median(all_quotes)) if all_quotes else 0.0
    p90_quote = float(np.percentile(all_quotes, 90)) if len(all_quotes) >= 10 else median_quote
    large_threshold = max(median_quote * 3.0, p90_quote * 1.15, 50.0)
    large_records = 0
    spoof_events = 0
    event_examples: List[Dict[str, Any]] = []
    last_index = len(snapshots) - 1
    for key, rec in records.items():
        quotes = list(rec.get("quotes") or [])
        if not quotes:
            continue
        max_quote = max(quotes)
        if max_quote < large_threshold:
            continue
        large_records += 1
        first_i = safe_int(rec.get("first"), 0)
        last_i = safe_int(rec.get("last"), first_i)
        times = list(rec.get("times") or [])
        lifetime = (max(times) - min(times)) if len(times) >= 2 else obs_seconds / max(1, len(snapshots) - 1)
        disappeared_before_end = last_i < last_index
        short_lived = lifetime <= 3.0 or (last_i - first_i) <= max(1, int(len(snapshots) / 3))
        size_multiple = max_quote / max(median_quote, 1e-9)
        if disappeared_before_end and short_lived and size_multiple >= 3.0:
            spoof_events += 1
            if len(event_examples) < 5:
                event_examples.append({
                    "side": rec.get("side"),
                    "bucket_bps": key[1],
                    "max_quote_usdt": round(max_quote, 2),
                    "size_multiple": round(size_multiple, 2),
                    "lifetime_sec": round(lifetime, 3),
                })
    event_ratio = spoof_events / max(1, large_records)
    churn_ratio = vanished_levels / max(1, total_levels)
    intensity = clamp(100.0 * (0.82 * event_ratio + 0.18 * min(churn_ratio * 2.5, 1.0)), 0.0, 100.0)
    return {
        "orderbook_time_series_available": True,
        "lob_history_snapshots": len(snapshots),
        "lob_history_seconds": round(obs_seconds, 3),
        "lob_large_level_count": int(large_records),
        "lob_spoofy_event_count": int(spoof_events),
        "lob_level_churn_ratio": round(churn_ratio, 4),
        "lob_spoofy_event_ratio": round(event_ratio, 4),
        "orderbook_history_spoofing_intensity": round(intensity, 2),
        "lob_spoofing_intensity": round(intensity, 2),
        "spoofy_event_ratio": round(event_ratio, 4),
        "lob_large_quote_threshold_usdt": round(large_threshold, 2),
        "lob_spoofing_method": "top24_lob_lifecycle_short_lived_large_level_vanish_detector",
        "lob_spoofing_limitations": "Orderbook time-series only; trade-print confirmation is not available in this Colab REST sampler.",
        "lob_spoofing_examples": event_examples,
    }


def parse_orderbook_metrics(book: Dict[str, Any], last_price: float, quote_size_usdt: float = 100.0) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V660_PRE_PARSE_ORDERBOOK(book, last_price, quote_size_usdt)
    try:
        hist = _ag_v660_lob_history_spoof_features(book or {}, last_price=last_price)
        out.update(hist)
        out["lob_history_enabled"] = bool((book or {}).get("lob_history_enabled", False))
        out["lob_history_requested_snapshots"] = safe_int((book or {}).get("lob_history_requested_snapshots"), safe_int(out.get("lob_history_snapshots"), 0))
        out["lob_history_collected_snapshots"] = safe_int((book or {}).get("lob_history_collected_snapshots"), safe_int(out.get("lob_history_snapshots"), 0))
        out["lob_history_pair"] = (book or {}).get("lob_history_pair")
    except Exception as exc:
        out["lob_history_error"] = str(exc)[:180]
    try:
        out = _ag_v652_normalize_microstructure(out, set(out.keys()))
    except Exception:
        pass
    return out


def _ag_v660_softmax(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    vals = np.array([safe_float(v, 0.0) for v in scores.values()], dtype=float)
    vals = vals - float(np.max(vals))
    exps = np.exp(vals)
    denom = float(exps.sum()) or 1.0
    return {k: float(v / denom) for k, v in zip(scores.keys(), exps)}


def _ag_v660_wyckoff_sequence_probabilities(df: pd.DataFrame) -> Dict[str, Any]:
    try:
        close = pd.to_numeric(df["close"], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        high = pd.to_numeric(df["high"], errors="coerce").astype(float).reindex(close.index).ffill().bfill()
        low = pd.to_numeric(df["low"], errors="coerce").astype(float).reindex(close.index).ffill().bfill()
        quote_vol = pd.to_numeric(df.get("quote_volume", pd.Series([0] * len(df))), errors="coerce").fillna(0.0).reindex(close.index).fillna(0.0)
        if len(close) < 80:
            return {"probabilities": {}, "label": "insufficient_sequence", "confidence": 0.0}
        last = safe_float(close.iloc[-1], 0.0)
        ema21 = close.ewm(span=21, adjust=False).mean()
        ema55 = close.ewm(span=55, adjust=False).mean()
        ema144 = close.ewm(span=min(144, max(21, len(close) // 2)), adjust=False).mean()
        rsi14 = rsi(close, 14)
        atr_series = atr_pct(df, 14)
        bb = bollinger_width_pct(close, 20)
        slope21 = linreg_slope_pct(close, 21)
        slope55 = linreg_slope_pct(close, 55)
        ret12 = (last / max(safe_float(close.iloc[-12], last), 1e-9) - 1.0) * 100.0
        ret36 = (last / max(safe_float(close.iloc[-36], last), 1e-9) - 1.0) * 100.0
        h90 = safe_float(high.tail(90).max(), last)
        l90 = safe_float(low.tail(90).min(), last)
        h30 = safe_float(high.tail(30).max(), last)
        l30 = safe_float(low.tail(30).min(), last)
        range_width = (h90 / max(l90, 1e-9) - 1.0) * 100.0
        pos90 = (last - l90) / max(h90 - l90, 1e-9)
        drawdown = (h90 / max(last, 1e-9) - 1.0) * 100.0
        breakout = last > safe_float(high.iloc[-60:-1].max(), h90) * 0.998 if len(high) > 65 else False
        spring = safe_float(low.tail(12).min(), last) < safe_float(low.iloc[-90:-12].min(), l90) * 0.995 if len(low) > 100 else False
        spring_recovery = bool(spring and pos90 > 0.38 and ret12 > -0.8)
        new_high_then_reject = bool(h30 >= safe_float(high.iloc[-120:-30].max(), h30) * 1.002 and drawdown > 1.6 and ret12 < 0.4) if len(high) > 130 else False
        below_ema = last < safe_float(ema21.iloc[-1], last) and safe_float(ema21.iloc[-1], last) < safe_float(ema55.iloc[-1], last) * 1.01
        above_stack = last > safe_float(ema21.iloc[-1], last) >= safe_float(ema55.iloc[-1], last) * 0.995
        vol_med = safe_float(quote_vol.tail(50).median(), 0.0)
        vol_ratio = safe_float(quote_vol.iloc[-1], 0.0) / max(vol_med, 1e-9) if vol_med > 0 else 1.0
        low_vol_range = safe_float(bb.tail(30).median(), 0.0) < safe_float(bb.tail(120).median(), safe_float(bb.tail(30).median(), 0.0)) * 0.88 if len(bb) > 130 else False
        scores = {
            "accumulation": 0.55 * sigmoid((12.0 - range_width) / 4.0) + 0.80 * float(spring_recovery) + 0.36 * sigmoid((pos90 - 0.35) / 0.12) + 0.24 * sigmoid((45.0 - safe_float(rsi14.iloc[-1], 50.0)) / 10.0),
            "reaccumulation_markup": 0.70 * float(above_stack) + 0.55 * sigmoid((slope21 - 0.04) / 0.08) + 0.42 * sigmoid((slope55 + 0.02) / 0.08) + 0.34 * sigmoid((ret36 - 1.8) / 3.0) + 0.22 * float(low_vol_range or breakout),
            "distribution": 0.70 * float(new_high_then_reject) + 0.42 * sigmoid((drawdown - 2.0) / 2.0) + 0.35 * sigmoid((safe_float(rsi14.iloc[-1], 50.0) - 62.0) / 8.0) + 0.30 * sigmoid((vol_ratio - 1.4) / 0.8) + 0.38 * float(below_ema and ret12 < 0),
            "markdown": 0.72 * float(below_ema) + 0.55 * sigmoid((-slope21 - 0.05) / 0.08) + 0.45 * sigmoid((-ret36 - 2.0) / 3.0) + 0.32 * sigmoid((drawdown - 6.0) / 4.0),
            "range": 0.62 * sigmoid((9.0 - range_width) / 4.0) + 0.40 * sigmoid((0.08 - abs(slope55)) / 0.08) + 0.25 * float(low_vol_range) + 0.18 * sigmoid((60.0 - safe_float(atr_series.iloc[-1], 0.0)) / 25.0),
        }
        probs = _ag_v660_softmax(scores)
        label = max(probs, key=probs.get) if probs else "unknown"
        conf = max(probs.values()) * 100.0 if probs else 0.0
        return {
            "probabilities": {k: round(v * 100.0, 2) for k, v in probs.items()},
            "raw_scores": {k: round(v, 4) for k, v in scores.items()},
            "label": label,
            "confidence": round(conf, 2),
            "range_width_pct_v660": round(range_width, 3),
            "position_in_range_v660": round(pos90, 3),
            "sequence_flags": {
                "above_stack": bool(above_stack),
                "spring_recovery": bool(spring_recovery),
                "new_high_then_reject": bool(new_high_then_reject),
                "below_ema": bool(below_ema),
                "low_vol_range": bool(low_vol_range),
            },
        }
    except Exception as exc:
        return {"probabilities": {}, "label": "error", "confidence": 0.0, "error": str(exc)[:180]}


def compute_wyckoff_features(df: pd.DataFrame) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V660_PRE_COMPUTE_WYCKOFF(df)
    seq = _ag_v660_wyckoff_sequence_probabilities(df)
    probs = seq.get("probabilities") or {}
    label = str(seq.get("label") or "unknown")
    out["wyckoff_classifier_mode"] = "v6.6_sequence_probabilistic_supervised_ready"
    out["wyckoff_supervised_model_loaded"] = False
    out["wyckoff_classifier_note"] = "No labelled supervised model is bundled; v6.6 uses sequence-structure probabilities and exposes a supervised-ready contract."
    out["wyckoff_ai_label"] = label
    out["wyckoff_ai_confidence"] = safe_float(seq.get("confidence"), 0.0)
    for k, v in probs.items():
        out[f"wyckoff_prob_{k}"] = v
    out["wyckoff_sequence_flags"] = seq.get("sequence_flags") or {}
    dist_p = safe_float(probs.get("distribution"), 0.0)
    mark_p = safe_float(probs.get("reaccumulation_markup"), 0.0)
    acc_p = safe_float(probs.get("accumulation"), 0.0)
    markdown_p = safe_float(probs.get("markdown"), 0.0)
    range_p = safe_float(probs.get("range"), 0.0)
    flags = seq.get("sequence_flags") or {}
    # Bull trend / markup should not be mis-labelled as UTAD distribution unless
    # rejection or markdown evidence dominates the sequence.
    if mark_p >= max(dist_p + 6.0, acc_p - 2.0, 30.0) and not flags.get("new_high_then_reject"):
        out["wyckoff_distribution_score"] = round(min(safe_float(out.get("wyckoff_distribution_score"), 0.0), 54.0), 2)
        out["utad_strength"] = round(min(safe_float(out.get("utad_strength"), 0.0), 56.0), 2)
        out["sow_strength"] = round(min(safe_float(out.get("sow_strength"), 0.0), 56.0), 2)
        out["reacc_strength"] = round(max(safe_float(out.get("reacc_strength"), 0.0), 54.0 + 0.42 * mark_p), 2)
        out["wyckoff_strength_score"] = round(max(safe_float(out.get("wyckoff_strength_score"), 0.0), out["reacc_strength"]), 2)
        out["current_wyckoff_phase"] = "Wyckoff Reaccumulation / Markup Continuation (v6.6 sequence)"
        events = list(out.get("wyckoff_events") or [])
        if "Markup/Reaccumulation" not in events:
            events.append("Markup/Reaccumulation")
        out["wyckoff_events"] = events[:7]
    elif dist_p >= max(mark_p + 8.0, acc_p + 8.0, 34.0) and (flags.get("new_high_then_reject") or markdown_p >= 24.0):
        out["wyckoff_distribution_score"] = round(max(safe_float(out.get("wyckoff_distribution_score"), 0.0), 50.0 + 0.46 * dist_p + 0.12 * markdown_p), 2)
        out["utad_strength"] = round(max(safe_float(out.get("utad_strength"), 0.0), 42.0 + 0.38 * dist_p), 2)
        out["sow_strength"] = round(max(safe_float(out.get("sow_strength"), 0.0), 38.0 + 0.34 * markdown_p), 2)
        out["current_wyckoff_phase"] = "Wyckoff Distribution / UTAD-SOW Confirmed (v6.6 sequence)"
    elif acc_p >= max(dist_p + 4.0, mark_p - 2.0, 30.0):
        out["wyckoff_accumulation_score"] = round(max(safe_float(out.get("wyckoff_accumulation_score"), 0.0), 48.0 + 0.48 * acc_p), 2)
        out["accumulation_spring_score"] = round(max(safe_float(out.get("accumulation_spring_score"), 0.0), 40.0 + 0.38 * acc_p), 2)
        out["current_wyckoff_phase"] = "Wyckoff Accumulation / Spring-SOS Candidate (v6.6 sequence)"
    elif markdown_p >= max(mark_p + 10.0, acc_p + 10.0, 36.0):
        out["wyckoff_distribution_score"] = round(max(safe_float(out.get("wyckoff_distribution_score"), 0.0), 48.0 + 0.28 * markdown_p), 2)
        out["sow_strength"] = round(max(safe_float(out.get("sow_strength"), 0.0), 46.0 + 0.36 * markdown_p), 2)
        out["current_wyckoff_phase"] = "Markdown / Distribution Phase E Risk (v6.6 sequence)"
    elif range_p >= 34.0:
        out["current_wyckoff_phase"] = "Wyckoff Range / Cause Building (v6.6 sequence)"
    out["wyckoff_phase_score"] = round(max(
        safe_float(out.get("wyckoff_phase_score"), 0.0),
        safe_float(out.get("wyckoff_prob_accumulation"), 0.0),
        safe_float(out.get("wyckoff_prob_reaccumulation_markup"), 0.0),
        safe_float(out.get("wyckoff_prob_distribution"), 0.0),
    ), 2)
    out["wyckoff_structure_guard"] = "sequence_probabilities_cap_false_distribution_in_markup"
    return out


def _ag_v660_backtest_stats(rets: List[float], mae: List[float], mfe: List[float], note: str, side: str) -> Dict[str, Any]:
    if not rets:
        return {"trades": 0, "win_rate": 0.0, "avg_return_pct": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0, "max_adverse_pct": 0.0, "max_favorable_pct": 0.0, "side": side, "note": "No similar historical setup"}
    arr = np.array(rets, dtype=float)
    wins = arr[arr > 0]
    losses = -arr[arr <= 0]
    win_rate = float((arr > 0).mean() * 100.0)
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 1.0
    profit_factor = float(wins.sum() / max(losses.sum(), 1e-9)) if len(losses) else float(wins.sum())
    expectancy_r = (win_rate / 100.0) * (avg_win / max(avg_loss, 1e-9)) - (1.0 - win_rate / 100.0)
    return {
        "trades": int(len(arr)),
        "win_rate": round(win_rate, 2),
        "avg_return_pct": round(float(arr.mean()), 3),
        "profit_factor": round(profit_factor, 3),
        "expectancy_r": round(float(expectancy_r), 3),
        "max_adverse_pct": round(float(np.mean(mae)), 3) if mae else 0.0,
        "max_favorable_pct": round(float(np.mean(mfe)), 3) if mfe else 0.0,
        "side": side,
        "note": note,
    }


def _ag_v660_run_signal_backtest(df: pd.DataFrame, signal_func, side: str = "long", horizon: int = 6, fee_bps: float = 10.0, slippage_bps: float = 20.0, note: str = "") -> Dict[str, Any]:
    if len(df) < 90:
        return {"trades": 0, "win_rate": 0.0, "avg_return_pct": 0.0, "profit_factor": 0.0, "expectancy_r": 0.0, "max_adverse_pct": 0.0, "max_favorable_pct": 0.0, "side": side, "note": "Insufficient candles"}
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    high = pd.to_numeric(df["high"], errors="coerce").astype(float)
    low = pd.to_numeric(df["low"], errors="coerce").astype(float)
    cost_pct = (fee_bps + slippage_bps) / 100.0
    rets: List[float] = []
    mae: List[float] = []
    mfe: List[float] = []
    for i in range(70, len(df) - horizon):
        try:
            if not signal_func(i):
                continue
            price = safe_float(close.iloc[i], 0.0)
            if price <= 0:
                continue
            exit_price = safe_float(close.iloc[i + horizon], price)
            low_path = safe_float(low.iloc[i + 1:i + horizon + 1].min(), price)
            high_path = safe_float(high.iloc[i + 1:i + horizon + 1].max(), price)
            if side == "short":
                ret = (price / max(exit_price, 1e-9) - 1.0) * 100.0 - cost_pct
                adverse = (high_path / price - 1.0) * -100.0
                favorable = (low_path / price - 1.0) * -100.0
            else:
                ret = (exit_price / price - 1.0) * 100.0 - cost_pct
                adverse = (low_path / price - 1.0) * 100.0
                favorable = (high_path / price - 1.0) * 100.0
            rets.append(ret)
            mae.append(adverse)
            mfe.append(favorable)
        except Exception:
            continue
    return _ag_v660_backtest_stats(rets, mae, mfe, note=note, side=side)


def playbook_specific_backtests(df: pd.DataFrame, horizon: int = 6) -> Dict[str, Dict[str, Any]]:
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    high = pd.to_numeric(df["high"], errors="coerce").astype(float)
    low = pd.to_numeric(df["low"], errors="coerce").astype(float)
    quote_vol = pd.to_numeric(df.get("quote_volume", pd.Series([0] * len(df))), errors="coerce").fillna(0.0)
    ema21 = _ema(close, 21)
    ema55 = _ema(close, 55)
    rsi14 = rsi(close, 14)
    atr_series = atr_pct(df, 14)
    bb_width = bollinger_width_pct(close, 20)
    vol_med = quote_vol.rolling(30).median().replace(0, np.nan)
    vol_ratio = (quote_vol / vol_med).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    roll_high20 = high.rolling(20).max().shift(1)
    roll_low20 = low.rolling(20).min().shift(1)
    roll_high60 = high.rolling(60).max().shift(1)
    roll_low60 = low.rolling(60).min().shift(1)
    def trend_pullback(i: int) -> bool:
        return bool(close.iloc[i] > ema21.iloc[i] > ema55.iloc[i] and 48 <= rsi14.iloc[i] <= 72 and close.iloc[i] <= ema21.iloc[i] * 1.035 and atr_series.iloc[i] < 12)
    def breakout(i: int) -> bool:
        return bool(close.iloc[i] > roll_high20.iloc[i] * 0.998 and vol_ratio.iloc[i] >= 1.05 and rsi14.iloc[i] < 78 and close.iloc[i] > ema21.iloc[i])
    def squeeze(i: int) -> bool:
        bw_med = safe_float(bb_width.iloc[max(0, i-80):i].median(), safe_float(bb_width.iloc[i], 0.0))
        return bool(bb_width.iloc[i] <= bw_med * 0.85 and close.iloc[i] > ema21.iloc[i] and vol_ratio.iloc[i] >= 0.75)
    def mean_rev(i: int) -> bool:
        return bool(rsi14.iloc[i] <= 38 and close.iloc[i] <= ema21.iloc[i] * 0.965 and atr_series.iloc[i] < 16)
    def accumulation(i: int) -> bool:
        return bool(low.iloc[i] <= roll_low60.iloc[i] * 1.004 and close.iloc[i] > roll_low20.iloc[i] * 1.006 and rsi14.iloc[i] >= 35 and vol_ratio.iloc[i] >= 0.65)
    def reaccumulation(i: int) -> bool:
        return bool(close.iloc[i] > ema21.iloc[i] >= ema55.iloc[i] * 0.995 and low.iloc[i] >= ema55.iloc[i] * 0.965 and rsi14.iloc[i] >= 48 and close.iloc[i] >= roll_high20.iloc[i] * 0.985)
    def distribution_short(i: int) -> bool:
        reject_high = high.iloc[i] >= roll_high60.iloc[i] * 0.995 and close.iloc[i] < ema21.iloc[i]
        breakdown = close.iloc[i] < roll_low20.iloc[i] * 1.003 and ema21.iloc[i] <= ema55.iloc[i] * 1.01
        return bool((reject_high or breakdown) and rsi14.iloc[i] <= 58 and vol_ratio.iloc[i] >= 0.75)
    return {
        "trend_pullback": _ag_v660_run_signal_backtest(df, trend_pullback, "long", horizon, note="playbook-specific trend pullback"),
        "momentum_continuation": _ag_v660_run_signal_backtest(df, breakout, "long", horizon, note="playbook-specific momentum/breakout"),
        "breakout_retest": _ag_v660_run_signal_backtest(df, breakout, "long", horizon, note="playbook-specific breakout/retest"),
        "squeeze_breakout": _ag_v660_run_signal_backtest(df, squeeze, "long", horizon, note="playbook-specific squeeze"),
        "mean_reversion": _ag_v660_run_signal_backtest(df, mean_rev, "long", horizon, note="playbook-specific mean reversion"),
        "accumulation_spring": _ag_v660_run_signal_backtest(df, accumulation, "long", horizon, note="playbook-specific spring/accumulation"),
        "wyckoff_accumulation": _ag_v660_run_signal_backtest(df, accumulation, "long", horizon, note="playbook-specific Wyckoff accumulation"),
        "wyckoff_reaccumulation": _ag_v660_run_signal_backtest(df, reaccumulation, "long", horizon, note="playbook-specific Wyckoff reaccumulation"),
        "wyckoff_distribution": _ag_v660_run_signal_backtest(df, distribution_short, "short", horizon, note="playbook-specific Wyckoff distribution short bias"),
    }


def compute_candle_features(df: pd.DataFrame) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V660_PRE_COMPUTE_CANDLE_FEATURES(df)
    try:
        pb = playbook_specific_backtests(df)
        bt = dict(out.get("backtest") or {})
        bt["playbook_backtests"] = pb
        bt["playbook_specific"] = True
        bt["playbook_specific_note"] = "Each major playbook has its own quick historical signal filter; not one generic EMA/RSI filter."
        out["backtest"] = bt
        out["playbook_backtests"] = pb
    except Exception as exc:
        bt = dict(out.get("backtest") or {})
        bt["playbook_specific_error"] = str(exc)[:180]
        out["backtest"] = bt
    return out


def expectancy_from_row(row: Dict[str, Any], playbook: Dict[str, Any], regime: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    base = _ASTRO_V660_PRE_EXPECTANCY_FROM_ROW(row, playbook, regime)
    try:
        key = str(playbook.get("key") or "")
        bt = row.get("playbook_backtests") or (row.get("backtest") or {}).get("playbook_backtests") or {}
        aliases = {
            "breakout_retest": ["breakout_retest", "momentum_continuation"],
            "momentum_continuation": ["momentum_continuation", "breakout_retest"],
            "accumulation_spring": ["accumulation_spring", "wyckoff_accumulation"],
            "wyckoff_accumulation": ["wyckoff_accumulation", "accumulation_spring"],
        }
        pb = None
        for k in aliases.get(key, [key]):
            if isinstance(bt, dict) and isinstance(bt.get(k), dict):
                pb = bt.get(k)
                break
        if not pb:
            return base
        trades = safe_int(pb.get("trades"), 0)
        if trades <= 0:
            base["playbook_expectancy_source"] = "playbook_specific_no_matches_fallback_generic"
            return base
        old_trades = safe_int(base.get("trades"), 0)
        pb_exp = safe_float(pb.get("expectancy_r"), 0.0)
        base_exp = safe_float(base.get("expectancy_r"), 0.0)
        weight = 0.72 if trades >= 8 else 0.55
        blended = weight * pb_exp + (1.0 - weight) * base_exp
        out = dict(base)
        out.update({
            "trades": max(trades, old_trades),
            "win_rate": pb.get("win_rate", base.get("win_rate")),
            "avg_return_pct": pb.get("avg_return_pct", base.get("avg_return_pct")),
            "profit_factor": pb.get("profit_factor", base.get("profit_factor")),
            "expectancy_r": round(blended, 3),
            "playbook_expectancy_r_raw": pb.get("expectancy_r"),
            "playbook_expectancy_source": f"v6.6_playbook_specific_{key}",
            "playbook_backtest_trades": trades,
            "playbook_backtest_note": pb.get("note"),
        })
        return out
    except Exception as exc:
        base["playbook_expectancy_error"] = str(exc)[:180]
        return base


def _ag_v651_regime_context(row: Dict[str, Any], regime: Optional[Dict[str, Any]], playbook: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    ctx = dict(_ASTRO_V660_PRE_REGIME_CONTEXT(row, regime, playbook))
    bucket = str(ctx.get("bucket") or "neutral")
    key = str(playbook.get("key") or "")
    # Make regime conditioning slightly stronger so trend/accumulation setups are
    # not starved, while shock/risk-off markets remain selective.
    if bucket == "trend" and key != "wyckoff_distribution":
        ctx["min_score"] = safe_float(ctx.get("min_score"), 0.0) - 2.0
        ctx["ready_probability"] = safe_float(ctx.get("ready_probability"), 0.0) - 0.02
        ctx["logit"] = safe_float(ctx.get("logit"), 0.0) + 0.10
    elif bucket == "accumulation" and key in {"wyckoff_accumulation", "accumulation_spring", "wyckoff_reaccumulation"}:
        ctx["min_score"] = safe_float(ctx.get("min_score"), 0.0) - 1.5
        ctx["logit"] = safe_float(ctx.get("logit"), 0.0) + 0.08
    elif bucket == "shock" and key != "wyckoff_distribution":
        ctx["min_score"] = safe_float(ctx.get("min_score"), 0.0) + 2.0
        ctx["ready_probability"] = safe_float(ctx.get("ready_probability"), 0.0) + 0.03
        ctx["logit"] = safe_float(ctx.get("logit"), 0.0) - 0.12
    elif bucket == "range" and key in {"breakout_retest", "momentum_continuation", "squeeze_breakout"}:
        ctx["ready_probability"] = safe_float(ctx.get("ready_probability"), 0.0) + 0.02
        ctx["logit"] = safe_float(ctx.get("logit"), 0.0) - 0.08
    ctx["v660_regime_conditioning"] = True
    return ctx


def _ag_v651_decision_fusion(row: Dict[str, Any], score: Dict[str, Any], confidence: Dict[str, Any], gate: Dict[str, Any], settings: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any], regime: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    decision = _ASTRO_V660_PRE_DECISION_FUSION(row, score, confidence, gate, settings, playbook, expectancy, regime)
    try:
        factors = list(decision.get("factors") or [])
        removed_effect = 0.0
        kept: List[Dict[str, Any]] = []
        snapshot_value = None
        for f in factors:
            if str(f.get("label")) == "snapshot_liquidity_skew_soft":
                removed_effect += safe_float(f.get("effect"), 0.0)
                snapshot_value = f.get("value")
            else:
                kept.append(f)
        if snapshot_value is not None:
            kept.append({"label": "snapshot_liquidity_skew_observed", "effect": 0.0, "value": snapshot_value, "note": "reported only; no penalty and no spoofing claim"})
        if abs(removed_effect) > 1e-12:
            new_logit = safe_float(decision.get("log_odds"), 0.0) - removed_effect
            posterior = sigmoid(new_logit)
            ready_label = str(decision.get("ready_label") or ("SHORT ADAYI" if str((playbook or {}).get("key")) == "wyckoff_distribution" else "AL ADAYI"))
            ready_probability = safe_float(decision.get("ready_probability_pct"), 65.0) / 100.0
            wait_probability = safe_float(decision.get("wait_probability_pct"), 40.0) / 100.0
            hard_block = bool(decision.get("hard_block"))
            status = _ag_v651_status_from_probability(posterior, ready_label, str(playbook.get("key") or ""), {"ready_probability": ready_probability, "wait_probability": wait_probability, "hard_block": hard_block})
            decision["log_odds"] = round(new_logit, 4)
            decision["posterior_pct"] = round(posterior * 100.0, 2)
            decision["status"] = status
        decision["factors"] = kept
        decision["model"] = "v6.6.1_bayesian_log_odds_no_snapshot_spoof_penalty_lob_history_only"
        decision["snapshot_policy"] = "liquidity_skew_report_only_no_penalty"
        decision["lob_spoofing_policy"] = "penalize_only_orderbook_time_series_spoofing_intensity"
        # Rebuild counterfactuals from current factor set.
        logit_now = safe_float(decision.get("log_odds"), 0.0)
        ready_label = str(decision.get("ready_label") or "AL ADAYI")
        ready_probability = safe_float(decision.get("ready_probability_pct"), 65.0) / 100.0
        wait_probability = safe_float(decision.get("wait_probability_pct"), 40.0) / 100.0
        hard_block = bool(decision.get("hard_block"))
        negative = [f for f in kept if safe_float(f.get("effect"), 0.0) < -0.03]
        negative.sort(key=lambda x: safe_float(x.get("effect"), 0.0))
        cfs = []
        for f in negative[:5]:
            cf_logit = logit_now - safe_float(f.get("effect"), 0.0)
            cf_prob = sigmoid(cf_logit)
            cfs.append({"if_neutralized": f.get("label"), "posterior_pct": round(cf_prob * 100.0, 2), "status": _ag_v651_status_from_probability(cf_prob, ready_label, str(playbook.get("key") or ""), {"ready_probability": ready_probability, "wait_probability": wait_probability, "hard_block": hard_block})})
        decision["counterfactuals"] = cfs
    except Exception as exc:
        decision["v660_decision_patch_error"] = str(exc)[:180]
    return decision


def decide_status(row: Dict[str, Any], score: Dict[str, Any], confidence: Dict[str, Any], gate: Dict[str, Any], settings: Dict[str, Any], playbook: Dict[str, Any], expectancy: Dict[str, Any]) -> str:  # type: ignore[override]
    return _ag_v651_decision_fusion(row, score, confidence, gate, settings, playbook, expectancy).get("status", "UZAK DUR")


def run_direct_quant_scan(  # type: ignore[override]
    max_pairs: int = 0,
    deep_limit: int = 60,
    min_quote_volume: float = 0.0,
    risk_profile: str = "balanced",
    min_score: Optional[float] = None,
    max_hazard: Optional[float] = None,
    min_liquidity: Optional[float] = None,
    intervals: Sequence[str] = ("15m", "1h", "4h", "1d"),
    candle_limit: int = 220,
    include_orderbook: bool = True,
    workers: int = 8,
    exchange: str = "gateio",
    quote_assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    exchange_id = normalize_direct_exchange(exchange)
    q_assets = normalize_quote_assets(quote_assets, exchange_id)
    if exchange_id == "auto":
        errors: List[str] = []
        for ex in ("gateio", "okx", "binance_tr"):
            try:
                qa = q_assets if ex != "binance_tr" else normalize_quote_assets(q_assets or ["USDT"], ex)
                payload = _ASTRO_V660_PRE_RUN_DIRECT_SCAN(
                    max_pairs=max_pairs,
                    deep_limit=deep_limit,
                    min_quote_volume=min_quote_volume,
                    risk_profile=risk_profile,
                    min_score=min_score,
                    max_hazard=max_hazard,
                    min_liquidity=min_liquidity,
                    intervals=intervals,
                    candle_limit=candle_limit,
                    include_orderbook=include_orderbook,
                    workers=workers,
                    exchange=ex,
                    quote_assets=qa,
                )
                ds = payload.setdefault("direct_scan", {})
                if safe_int(ds.get("tickers_received"), 0) > 0:
                    ds["auto_exchange_requested"] = True
                    ds["auto_exchange_selected"] = ex
                    ds["auto_exchange_errors_before_success"] = errors
                    payload["source"] = f"direct_{ex}_public_rest_auto"
                    return payload
                errors.append(f"{ex}: no tickers")
            except Exception as exc:
                errors.append(f"{ex}: {str(exc)[:180]}")
        raise RuntimeError("Auto exchange fallback failed: " + " | ".join(errors))
    payload = _ASTRO_V660_PRE_RUN_DIRECT_SCAN(
        max_pairs=max_pairs,
        deep_limit=deep_limit,
        min_quote_volume=min_quote_volume,
        risk_profile=risk_profile,
        min_score=min_score,
        max_hazard=max_hazard,
        min_liquidity=min_liquidity,
        intervals=intervals,
        candle_limit=candle_limit,
        include_orderbook=include_orderbook,
        workers=workers,
        exchange=exchange_id,
        quote_assets=q_assets,
    )
    try:
        ds = payload.setdefault("direct_scan", {})
        ds["full_market_usdt_mode"] = bool(int(safe_float(max_pairs, 0)) <= 0 and list(q_assets) == ["USDT"])
        ds["leveraged_etf_filter"] = "exclude BULL/BEAR/2L/2S/3L/3S/5L/5S/UP/DOWN/HALF/HEDGE/MOON/ETF bases"
        ds["lob_history_enabled"] = bool(_ag_v660_lob_history_settings()[0])
        ds["lob_history_snapshots_per_deep_pair"] = int(_ag_v660_lob_history_settings()[1])
        ds["lob_history_interval_sec"] = float(_ag_v660_lob_history_settings()[2])
        ds["market_data_sources_available"] = ["gateio", "okx", "binance_tr"]
    except Exception:
        pass
    return payload


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V660_PRE_BUILD_ADVANCED(candidates, portfolio)
    out["decision_engine"] = {
        "version": VERSION,
        "method": "Bayesian log-odds fusion with stronger regime conditioning",
        "hard_veto_scope": "data_integrity_and_extreme_execution_only",
        "snapshot_spoofing_policy": "report_only_no_penalty",
        "lob_spoofing_policy": "orderbook_time_series_lifecycle_detector_only",
        "wyckoff_classifier": "sequence_probabilistic_supervised_ready",
        "playbook_backtests": "playbook_specific_quick_filters",
        "market_sources": ["gateio", "okx", "binance_tr"],
    }
    out["note"] = (str(out.get("note") or "") + " v6.6 aktif: OKX eklendi, full USDT market modu, LOB history spoof detector, snapshot penalty yok, Wyckoff sequence classifier ve playbook-specific backtest.").strip()
    return out


def candidates_to_csv(payload: Dict[str, Any]) -> str:  # type: ignore[override]
    base_text = _ASTRO_V660_PRE_CANDIDATES_TO_CSV(payload)
    try:
        reader = csv.DictReader(io.StringIO(base_text.lstrip("\ufeff")))
        rows = list(reader)
        fields = list(reader.fieldnames or [])
        extras = [
            "lob_spoofing_intensity", "lob_history_snapshots", "lob_history_seconds", "lob_spoofy_event_count",
            "wyckoff_classifier_mode", "wyckoff_ai_label", "wyckoff_ai_confidence",
            "wyckoff_prob_accumulation", "wyckoff_prob_reaccumulation_markup", "wyckoff_prob_distribution", "wyckoff_prob_markdown", "wyckoff_prob_range",
            "playbook_expectancy_source", "playbook_backtest_trades", "playbook_expectancy_r_raw",
            "snapshot_policy", "lob_spoofing_policy",
        ]
        for e in extras:
            if e not in fields:
                fields.append(e)
        lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for bucket, items in ((payload.get("candidates") or {}).items()):
            for c in items or []:
                lookup[(str(bucket), str(c.get("pair") or ""))] = c
        for row in rows:
            c = lookup.get((str(row.get("bucket") or ""), str(row.get("pair") or ""))) or {}
            m = c.get("metrics") or {}
            e = c.get("expectancy") or {}
            d = c.get("decision_belief") or {}
            row.update({
                "lob_spoofing_intensity": m.get("lob_spoofing_intensity") or m.get("orderbook_history_spoofing_intensity"),
                "lob_history_snapshots": m.get("lob_history_snapshots"),
                "lob_history_seconds": m.get("lob_history_seconds"),
                "lob_spoofy_event_count": m.get("lob_spoofy_event_count"),
                "wyckoff_classifier_mode": m.get("wyckoff_classifier_mode"),
                "wyckoff_ai_label": m.get("wyckoff_ai_label"),
                "wyckoff_ai_confidence": m.get("wyckoff_ai_confidence"),
                "wyckoff_prob_accumulation": m.get("wyckoff_prob_accumulation"),
                "wyckoff_prob_reaccumulation_markup": m.get("wyckoff_prob_reaccumulation_markup"),
                "wyckoff_prob_distribution": m.get("wyckoff_prob_distribution"),
                "wyckoff_prob_markdown": m.get("wyckoff_prob_markdown"),
                "wyckoff_prob_range": m.get("wyckoff_prob_range"),
                "playbook_expectancy_source": e.get("playbook_expectancy_source"),
                "playbook_backtest_trades": e.get("playbook_backtest_trades"),
                "playbook_expectancy_r_raw": e.get("playbook_expectancy_r_raw"),
                "snapshot_policy": d.get("snapshot_policy"),
                "lob_spoofing_policy": d.get("lob_spoofing_policy"),
            })
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return "\ufeff" + buf.getvalue()
    except Exception:
        return base_text

# v6.6.0 micro-fix: availability is distinct from execution quality.  A book
# with wide spread or shallow depth is still a real orderbook; it should be
# visible to the LOB time-series detector and then penalized as execution risk.
def _ag_v652_has_real_orderbook(row: Dict[str, Any], raw_keys: Optional[set] = None) -> bool:  # type: ignore[override]
    raw_keys = raw_keys or set((row or {}).keys())
    if row.get("orderbook_error"):
        return False
    if row.get("orderbook_unavailable") and safe_int(row.get("orderbook_snapshot_levels"), 0) <= 0:
        return False
    if "orderbook_snapshot_levels" in raw_keys and safe_int(row.get("orderbook_snapshot_levels"), 0) > 0:
        return True
    depth_bid_raw = "depth_bid_1pct_usdt" in raw_keys or "depth_bid_0_5pct_usdt" in raw_keys or "depth_bid_05pct_usdt" in raw_keys
    depth_ask_raw = "depth_ask_1pct_usdt" in raw_keys or "depth_ask_0_5pct_usdt" in raw_keys or "depth_ask_05pct_usdt" in raw_keys
    depth_total = (
        safe_float(row.get("depth_bid_1pct_usdt"), 0.0)
        + safe_float(row.get("depth_ask_1pct_usdt"), 0.0)
        + safe_float(row.get("depth_bid_0_5pct_usdt"), 0.0)
        + safe_float(row.get("depth_ask_0_5pct_usdt"), 0.0)
        + safe_float(row.get("depth_bid_05pct_usdt"), 0.0)
        + safe_float(row.get("depth_ask_05pct_usdt"), 0.0)
    )
    if depth_bid_raw and depth_ask_raw and depth_total > 0.0:
        return True
    if row.get("bids") or row.get("asks"):
        return True
    explicit_true = "orderbook_available" in raw_keys and bool(row.get("orderbook_available"))
    explicit_book_fields = any(k in raw_keys for k in ("best_bid", "best_ask", "book_imbalance", "wall_ratio"))
    return bool(explicit_true and explicit_book_fields)

# v6.6.0 micro-fix: detect transient large size that shrinks away even if the
# price level itself remains in the book.
def _ag_v660_lob_history_spoof_features(book: Dict[str, Any], last_price: float = 0.0) -> Dict[str, Any]:  # type: ignore[override]
    snapshots_raw = (book or {}).get("orderbook_snapshots") or []
    snapshots: List[Dict[str, Any]] = []
    for snap in snapshots_raw:
        if not isinstance(snap, dict):
            continue
        bids = _ag_v660_parse_side_levels(snap.get("bids"))[:24]
        asks = _ag_v660_parse_side_levels(snap.get("asks"))[:24]
        if bids or asks:
            snapshots.append({"ts": safe_float(snap.get("ts"), time.time()), "bids": bids, "asks": asks})
    if len(snapshots) < 2:
        return {"orderbook_time_series_available": False, "lob_history_snapshots": len(snapshots), "lob_spoofing_method": "disabled_less_than_2_snapshots"}
    first_ts = safe_float(snapshots[0].get("ts"), 0.0)
    last_ts = safe_float(snapshots[-1].get("ts"), first_ts)
    obs_seconds = max(0.0, last_ts - first_ts)
    all_quotes: List[float] = []
    records: Dict[Tuple[str, int], Dict[str, Any]] = {}
    total_levels = 0
    vanished_levels = 0
    prev_keys: set = set()
    for idx, snap in enumerate(snapshots):
        bids = snap["bids"]
        asks = snap["asks"]
        best_bid = bids[0][0] if bids else 0.0
        best_ask = asks[0][0] if asks else 0.0
        mid = (best_bid + best_ask) / 2.0 if best_bid > 0 and best_ask > 0 else safe_float(last_price, 0.0)
        current_keys: set = set()
        for side, levels in (("bid", bids), ("ask", asks)):
            for price, amount in levels:
                quote = price * amount
                if quote <= 0:
                    continue
                all_quotes.append(quote)
                total_levels += 1
                bucket = int(round(((price / mid) - 1.0) * 10_000.0)) if mid > 0 else int(round(price * 1_000_000.0))
                key = (side, bucket)
                current_keys.add(key)
                rec = records.setdefault(key, {"side": side, "first": idx, "last": idx, "quotes_by_index": {}, "times_by_index": {}})
                rec["last"] = idx
                rec["quotes_by_index"][idx] = max(safe_float(rec["quotes_by_index"].get(idx), 0.0), quote)
                rec["times_by_index"][idx] = safe_float(snap.get("ts"), first_ts)
        if idx > 0:
            vanished_levels += len(prev_keys - current_keys)
        prev_keys = current_keys
    median_quote = float(np.median(all_quotes)) if all_quotes else 0.0
    p90_quote = float(np.percentile(all_quotes, 90)) if len(all_quotes) >= 10 else median_quote
    large_threshold = max(median_quote * 3.0, p90_quote * 1.15, 50.0)
    large_records = 0
    spoof_events = 0
    event_examples: List[Dict[str, Any]] = []
    last_index = len(snapshots) - 1
    for key, rec in records.items():
        q_by_i: Dict[int, float] = dict(rec.get("quotes_by_index") or {})
        if not q_by_i:
            continue
        max_i = max(q_by_i, key=lambda i: q_by_i[i])
        max_quote = q_by_i[max_i]
        if max_quote < large_threshold:
            continue
        large_records += 1
        before_quote = q_by_i.get(max_i - 1, 0.0)
        after_quotes = [q_by_i.get(j, 0.0) for j in range(max_i + 1, last_index + 1)]
        after_min = min(after_quotes) if after_quotes else q_by_i.get(max_i, 0.0)
        appeared_large = max_quote >= max(before_quote * 3.0, large_threshold)
        shrank_or_vanished = after_min <= max_quote / 3.0 and max_i < last_index
        disappeared_before_end = safe_int(rec.get("last"), max_i) < last_index
        t_by_i: Dict[int, float] = dict(rec.get("times_by_index") or {})
        vanish_i = next((j for j in range(max_i + 1, last_index + 1) if q_by_i.get(j, 0.0) <= max_quote / 3.0), None)
        lifetime = safe_float(t_by_i.get(vanish_i), last_ts) - safe_float(t_by_i.get(max_i), first_ts) if vanish_i is not None else obs_seconds
        size_multiple = max_quote / max(median_quote, 1e-9)
        if size_multiple >= 3.0 and (disappeared_before_end or (appeared_large and shrank_or_vanished)) and lifetime <= 3.0:
            spoof_events += 1
            if len(event_examples) < 5:
                event_examples.append({"side": rec.get("side"), "bucket_bps": key[1], "max_quote_usdt": round(max_quote, 2), "size_multiple": round(size_multiple, 2), "lifetime_sec": round(lifetime, 3), "pattern": "large_size_shrank_or_vanished"})
    event_ratio = spoof_events / max(1, large_records)
    churn_ratio = vanished_levels / max(1, total_levels)
    intensity = clamp(100.0 * (0.84 * event_ratio + 0.16 * min(churn_ratio * 2.5, 1.0)), 0.0, 100.0)
    return {
        "orderbook_time_series_available": True,
        "lob_history_snapshots": len(snapshots),
        "lob_history_seconds": round(obs_seconds, 3),
        "lob_large_level_count": int(large_records),
        "lob_spoofy_event_count": int(spoof_events),
        "lob_level_churn_ratio": round(churn_ratio, 4),
        "lob_spoofy_event_ratio": round(event_ratio, 4),
        "orderbook_history_spoofing_intensity": round(intensity, 2),
        "lob_spoofing_intensity": round(intensity, 2),
        "spoofy_event_ratio": round(event_ratio, 4),
        "lob_large_quote_threshold_usdt": round(large_threshold, 2),
        "lob_spoofing_method": "top24_lob_lifecycle_transient_large_size_detector",
        "lob_spoofing_limitations": "Orderbook time-series only; trade-print confirmation is not available in this Colab REST sampler.",
        "lob_spoofing_examples": event_examples,
    }

_ASTRO_V660_PRE_BUILD_CANDIDATE = build_candidate

def build_candidate(row: Dict[str, Any], regime: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[override]
    c = _ASTRO_V660_PRE_BUILD_CANDIDATE(row, regime, settings)
    try:
        metrics = dict(c.get("metrics") or {})
        merged = {**dict(row or {}), **metrics}
        decision = dict(c.get("decision_belief") or {})
        decision["model"] = "v6.6.1_bayesian_log_odds_no_snapshot_spoof_penalty_lob_history_only"
        decision.setdefault("snapshot_policy", "liquidity_skew_report_only_no_penalty")
        decision.setdefault("lob_spoofing_policy", "penalize_only_orderbook_time_series_spoofing_intensity")
        c["decision_belief"] = decision
        for key in (
            "lob_spoofing_intensity", "orderbook_history_spoofing_intensity", "lob_history_snapshots", "lob_history_seconds",
            "lob_large_level_count", "lob_spoofy_event_count", "lob_level_churn_ratio", "lob_spoofy_event_ratio",
            "lob_spoofing_method", "lob_spoofing_limitations", "lob_history_enabled", "lob_history_collected_snapshots",
            "wyckoff_classifier_mode", "wyckoff_ai_label", "wyckoff_ai_confidence", "wyckoff_supervised_model_loaded",
            "wyckoff_prob_accumulation", "wyckoff_prob_reaccumulation_markup", "wyckoff_prob_distribution", "wyckoff_prob_markdown", "wyckoff_prob_range",
            "wyckoff_structure_guard",
        ):
            if key in merged:
                metrics[key] = merged.get(key)
        metrics["decision_engine_version"] = VERSION
        c["metrics"] = metrics
        exp = c.setdefault("explainability", {})
        exp["v660_policy"] = {
            "snapshot_spoofing": "report_only_no_penalty",
            "real_spoofing": "requires LOB time-series intensity",
            "wyckoff": "sequence probabilistic classifier; supervised hook ready",
            "playbook_backtest": "playbook-specific expectancy if enough historical matches",
        }
        tags = list(c.get("tags") or [])
        tags.insert(0, "v6.6 LOB+Market")
        if metrics.get("lob_history_snapshots"):
            tags.append("LOB history")
        if metrics.get("wyckoff_classifier_mode"):
            tags.append("Wyckoff v2")
        c["tags"] = list(dict.fromkeys([str(t) for t in tags if t]))[:12]
    except Exception as exc:
        c["v660_candidate_patch_error"] = str(exc)[:220]
    return c

# ---------------------------------------------------------------------------
# v6.6.1 PATCH: OKX visible in portal menu + explicit full-market radar
# ---------------------------------------------------------------------------
# The v6.6.0 backend already had OKX client support, but the portal defaults
# and rendered menu still made the source selection easy to miss.  This patch
# makes market-source availability explicit, keeps Gate.io as default, and adds
# a market_radar bucket so users can verify that the whole USDT universe was
# scanned even when only a few pairs qualify as READY/WATCH candidates.

VERSION = "v6.6.1-menu-full-market-okx"
try:
    HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.6.1-menu-full-market-okx/1.0"
except Exception:
    pass

_ASTRO_V661_PRE_BUILD_TERMINAL = build_quant_terminal
_ASTRO_V661_PRE_RUN_DIRECT_SCAN = run_direct_quant_scan
_ASTRO_V661_PRE_BUILD_ADVANCED = build_advanced_quant_intelligence
_ASTRO_V661_PRE_CANDIDATES_TO_CSV = candidates_to_csv


def _ag_v661_candidate_sort_key(c: Dict[str, Any]) -> Tuple[float, float, float, float]:
    m = c.get("metrics") or {}
    conf = c.get("confidence") or {}
    return (
        -safe_float(c.get("meta_rank_score") or m.get("meta_rank_score"), 0.0),
        -safe_float(c.get("final_score"), 0.0),
        -safe_float(conf.get("posterior_pct"), 0.0),
        safe_float(m.get("hazard_score"), 100.0),
    )


def _ag_v661_add_market_radar(payload: Dict[str, Any], radar_limit: Optional[int] = None) -> Dict[str, Any]:
    try:
        buckets = payload.setdefault("candidates", {})
        # Prefer top_candidates because it is already globally sorted by the
        # meta-reranker/portfolio layer.  Fall back to bucket union.
        radar: List[Dict[str, Any]] = []
        seen: set = set()
        for c in list(payload.get("top_candidates") or []):
            pair = str(c.get("pair") or "")
            if pair and pair not in seen:
                seen.add(pair)
                radar.append(c)
        for group in ("ready", "watch", "risk", "avoid"):
            for c in list((buckets.get(group) or [])):
                pair = str(c.get("pair") or "")
                if pair and pair not in seen:
                    seen.add(pair)
                    radar.append(c)
        radar.sort(key=_ag_v661_candidate_sort_key)
        if radar_limit is None:
            radar_limit = int(clamp(safe_float(os.environ.get("ASTROGATE_MARKET_RADAR_LIMIT"), 120), 24, 240))
        buckets["market_radar"] = radar[: max(1, int(radar_limit))]
        payload["market_radar"] = {
            "enabled": True,
            "note": "READY/WATCH sayısı filtrelenmiş karar sonucudur; market_radar, taranan evrenden meta-rank/final skor ile en iyi gözlem listesidir.",
            "displayed": len(buckets.get("market_radar") or []),
            "source": "top_candidates_plus_candidate_buckets",
            "sorted_by": "meta_rank_score, final_score, posterior, hazard",
        }
    except Exception as exc:
        payload.setdefault("market_radar", {})["error"] = str(exc)[:180]
    return payload


def build_quant_terminal(summary: Optional[Dict[str, Any]] = None, health: Optional[Dict[str, Any]] = None, risk_profile: str = "balanced", min_score: Optional[float] = None, max_hazard: Optional[float] = None, min_liquidity: Optional[float] = None, limit: int = 18, **_ignored: Any) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V661_PRE_BUILD_TERMINAL(summary, health, risk_profile=risk_profile, min_score=min_score, max_hazard=max_hazard, min_liquidity=min_liquidity, limit=limit, **_ignored)
    out["version"] = VERSION
    return _ag_v661_add_market_radar(out)


def run_direct_quant_scan(  # type: ignore[override]
    max_pairs: int = 0,
    deep_limit: int = 72,
    min_quote_volume: float = 0.0,
    risk_profile: str = "balanced",
    min_score: Optional[float] = None,
    max_hazard: Optional[float] = None,
    min_liquidity: Optional[float] = None,
    intervals: Sequence[str] = ("15m", "1h", "4h", "1d"),
    candle_limit: int = 220,
    include_orderbook: bool = True,
    workers: int = 8,
    exchange: str = "gateio",
    quote_assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    exchange_id = normalize_direct_exchange(exchange)
    q_assets = normalize_quote_assets(quote_assets, exchange_id)
    payload = _ASTRO_V661_PRE_RUN_DIRECT_SCAN(
        max_pairs=max_pairs,
        deep_limit=deep_limit,
        min_quote_volume=min_quote_volume,
        risk_profile=risk_profile,
        min_score=min_score,
        max_hazard=max_hazard,
        min_liquidity=min_liquidity,
        intervals=intervals,
        candle_limit=candle_limit,
        include_orderbook=include_orderbook,
        workers=workers,
        exchange=exchange_id,
        quote_assets=q_assets,
    )
    payload["version"] = VERSION
    _ag_v661_add_market_radar(payload)
    try:
        ds = payload.setdefault("direct_scan", {})
        ds["market_data_sources_available"] = ["gateio", "okx", "auto", "binance_tr"]
        ds["default_market_source"] = "gateio"
        ds["okx_selectable_in_portal"] = True
        ds["main_menu_control_anchor"] = "#controls"
        ds["requested_scope"] = "full_usdt_spot_market" if int(safe_float(max_pairs, 0)) <= 0 and list(q_assets) == ["USDT"] else "limited_or_non_usdt_scope"
        ds["full_market_usdt_mode"] = bool(ds.get("requested_scope") == "full_usdt_spot_market")
        stage1 = safe_int(ds.get("stage1_universe_passed"), 0)
        stage2 = safe_int(ds.get("stage2_fast_analyzed"), 0)
        tickers = safe_int(ds.get("tickers_received"), 0)
        ds["full_market_scan_verified"] = bool(ds.get("full_market_usdt_mode") and tickers > 0 and stage2 >= max(1, min(stage1, tickers)))
        ds["market_radar_displayed"] = len(((payload.get("candidates") or {}).get("market_radar") or []))
        ds["candidate_count_note"] = "READY/WATCH/RISK/AVOID karar filtreleridir; marketin taranıp taranmadığını stage1_universe_passed ve stage2_fast_analyzed alanlarından kontrol et."
    except Exception as exc:
        payload.setdefault("direct_scan", {})["v661_market_scope_error"] = str(exc)[:180]
    return payload


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V661_PRE_BUILD_ADVANCED(candidates, portfolio)
    de = out.setdefault("decision_engine", {})
    de.update({
        "version": VERSION,
        "market_sources": ["gateio", "okx", "auto", "binance_tr"],
        "portal_okx_menu": "visible_under_controls_and_sidebar",
        "full_market_scan_mode": "max_pairs<=0 scans all eligible quote-matched spot tickers before candidate filtering",
        "market_radar": "top scanned universe list separate from READY/WATCH decision buckets",
    })
    out["note"] = (str(out.get("note") or "") + " v6.6.1: OKX ana menü görünürlüğü ve tam-market doğrulama/radar katmanı aktif.").strip()
    return out


def candidates_to_csv(payload: Dict[str, Any]) -> str:  # type: ignore[override]
    text = _ASTRO_V661_PRE_CANDIDATES_TO_CSV(payload)
    try:
        # Ensure market_radar rows are exportable even if the older CSV helper
        # only iterates the classical four buckets.
        if "market_radar" in ((payload.get("candidates") or {})) and "market_radar" in text:
            return text
        reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
        rows = list(reader)
        fields = list(reader.fieldnames or [])
        extra_fields = ["bucket", "pair", "status", "final_score", "meta_rank_score", "exchange", "quote_asset", "market_radar_note"]
        for f in extra_fields:
            if f not in fields:
                fields.append(f)
        existing = {(str(r.get("bucket") or ""), str(r.get("pair") or "")) for r in rows}
        for c in ((payload.get("candidates") or {}).get("market_radar") or []):
            pair = str(c.get("pair") or "")
            key = ("market_radar", pair)
            if not pair or key in existing:
                continue
            m = c.get("metrics") or {}
            rows.append({
                "bucket": "market_radar",
                "pair": pair,
                "status": c.get("status"),
                "final_score": c.get("final_score"),
                "meta_rank_score": c.get("meta_rank_score") or m.get("meta_rank_score"),
                "exchange": c.get("exchange") or m.get("exchange"),
                "quote_asset": c.get("quote_asset") or m.get("quote_asset"),
                "market_radar_note": "scanned-universe-observation-not-ready-signal",
            })
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue()
    except Exception:
        return text


# ---------------------------------------------------------------------------
# v6.6.2 PATCH: Hard Full-Market Scan Engine + OKX Main Menu Verification
# ---------------------------------------------------------------------------
# v6.6.1 made OKX visible and clarified max_pairs=0.  This final override also
# changes the direct scanner implementation so Stage 2 retains every eligible
# USDT spot pair, even if its opportunity_score is 0.  Ready/watch counts remain
# strict decision buckets; market_scan_candidates/CSV is the full analyzed set.

VERSION = "v6.6.2-okx-fullmarket-hard-scan"
try:
    HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.6.2-okx-fullmarket-hard-scan/1.0"
except Exception:
    pass

_ASTRO_V662_PRE_BUILD_TERMINAL = build_quant_terminal
_ASTRO_V662_PRE_CANDIDATES_TO_CSV = candidates_to_csv
_ASTRO_V662_PRE_BUILD_ADVANCED = build_advanced_quant_intelligence


def _ag_v662_sort_candidate(c: Dict[str, Any]) -> Tuple[float, float, float, float]:
    m = c.get("metrics") or {}
    conf = c.get("confidence") or {}
    return (
        -safe_float(c.get("meta_rank_score") or m.get("meta_rank_score"), 0.0),
        -safe_float(c.get("final_score"), 0.0),
        -safe_float(conf.get("posterior_pct") or m.get("decision_posterior_pct"), 0.0),
        safe_float(m.get("hazard_score"), 100.0),
    )


def _ag_v662_bucket(status: Any) -> str:
    s = str(status or "")
    if s in {"AL ADAYI", "SHORT ADAYI"}:
        return "ready"
    if s in {"TEYİT BEKLE", "TEYIT BEKLE", "İZLE", "IZLE", "NÖTR", "NOTR"}:
        return "watch"
    if s in {"RİSK AZALT", "RISK AZALT"}:
        return "risk"
    return "avoid"


def _ag_v662_compact_candidate(c: Dict[str, Any]) -> Dict[str, Any]:
    m = c.get("metrics") or {}
    liq = c.get("liquidity_gate") or {}
    conf = c.get("confidence") or {}
    exp = c.get("expectancy") or {}
    pb = c.get("playbook") or {}
    pos = c.get("positioning") or {}
    return {
        "bucket": _ag_v662_bucket(c.get("status")),
        "pair": c.get("pair"),
        "exchange": c.get("exchange") or m.get("exchange"),
        "quote_asset": c.get("quote_asset") or m.get("quote_asset"),
        "status": c.get("status"),
        "final_score": c.get("final_score"),
        "meta_rank_score": c.get("meta_rank_score") or m.get("meta_rank_score"),
        "posterior_pct": conf.get("posterior_pct") or m.get("decision_posterior_pct"),
        "playbook_key": pb.get("key"),
        "playbook_name": pb.get("name"),
        "playbook_side": pb.get("side"),
        "liquidity_score": liq.get("liquidity_score") or m.get("liquidity_score"),
        "hazard_score": m.get("hazard_score"),
        "mtf_harmony_score": m.get("mtf_harmony_score"),
        "mtf_confluence_count": m.get("mtf_confluence_count"),
        "mtf_required_count": m.get("mtf_required_count"),
        "expectancy_r": exp.get("expectancy_r"),
        "profit_factor": exp.get("profit_factor"),
        "wyckoff_ai_label": m.get("wyckoff_ai_label"),
        "wyckoff_ai_confidence": m.get("wyckoff_ai_confidence"),
        "hmm_regime_label": m.get("hmm_regime_label"),
        "lob_spoofing_intensity": m.get("lob_spoofing_intensity") or m.get("orderbook_history_spoofing_intensity"),
        "microstructure_reliable": m.get("microstructure_reliable"),
        "orderbook_available": m.get("orderbook_available"),
        "positioning_bias": pos.get("net_positioning_bias") or m.get("net_positioning_bias"),
        "crowding_risk": pos.get("crowding_risk") or m.get("crowding_risk"),
        "trade_url": c.get("trade_url") or m.get("trade_url"),
    }


def _ag_v662_merge_direct_features(item: Dict[str, Any], features_by_tf: List[Dict[str, Any]], intervals: Sequence[str], quality_flags: List[float], tf_errors: Optional[List[str]] = None) -> Dict[str, Any]:
    merged = dict(item or {})
    tf_errors = tf_errors or []
    if not features_by_tf:
        merged.update({
            "opportunity_score": 0.0,
            "research_score": 0.0,
            "consensus_score": 0.0,
            "consensus_label": "VERİ HATASI" if tf_errors else "VERİ YOK",
            "data_quality": {"score": 0.0, "timeframes": list(intervals), "errors": tf_errors[:6]},
        })
        return merged
    weights = []
    for feat in features_by_tf:
        tf = str(feat.get("timeframe"))
        weights.append({"15m": 0.80, "1h": 1.00, "4h": 1.20, "1d": 1.35}.get(tf, 1.0))
    total_w = sum(weights) or 1.0
    numeric_keys = [
        "trend_quality", "momentum_score", "signal_score", "breakout_score", "bottom_score", "squeeze_score",
        "hazard_score", "pump_risk", "downtrend_risk", "stability_score", "resilience_score", "q_prob",
        "opportunity_score", "atr_pct", "bb_width_pct", "volatility_regime", "consolidation_score", "rsi", "adx",
        "ret_1_pct", "ret_4_pct", "ret_12_pct", "ret_24_pct", "volume_ratio",
        *WYCKOFF_NUMERIC_KEYS,
        *ADVANCED_NUMERIC_KEYS,
    ]
    for key in numeric_keys:
        merged[key] = round(sum(safe_float(f.get(key), 0.0) * w for f, w in zip(features_by_tf, weights)) / total_w, 3)
    last_feat = features_by_tf[-1]
    merged["backtest"] = last_feat.get("backtest") or {}
    merged["current_wyckoff_phase"] = last_feat.get("current_wyckoff_phase", "Wyckoff Neutral / Watch")
    merged["wyckoff_events"] = list(last_feat.get("wyckoff_events") or [])[:6]
    merged["spring_detected"] = bool(last_feat.get("spring_detected"))
    merged["sos_detected"] = bool(last_feat.get("sos_detected"))
    merged["utad_detected"] = bool(last_feat.get("utad_detected"))
    merged["sow_detected"] = bool(last_feat.get("sow_detected"))
    harmony = multi_timeframe_harmony_from_features(features_by_tf)
    merged.update(harmony.get("flat", {}))
    merged["timeframe_harmony"] = harmony
    merged["strategy_mtf_scores"] = harmony.get("strategy_scores", {})
    merged["data_quality"] = {
        "score": round(sum(quality_flags) / max(1, len(quality_flags)), 2),
        "timeframes": list(intervals),
        "mtf_harmony_score": merged.get("mtf_harmony_score"),
        "mtf_confluence_count": merged.get("mtf_confluence_count"),
        "errors": tf_errors[:6],
    }
    merged["research_score"] = merged.get("opportunity_score", 0.0)
    merged["consensus_score"] = merged.get("opportunity_score", 0.0)
    merged["consensus_label"] = label_from_features(merged)
    return merged


def build_quant_terminal(summary: Optional[Dict[str, Any]] = None, health: Optional[Dict[str, Any]] = None, risk_profile: str = "balanced", min_score: Optional[float] = None, max_hazard: Optional[float] = None, min_liquidity: Optional[float] = None, limit: int = 18, **_ignored: Any) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V662_PRE_BUILD_TERMINAL(summary, health, risk_profile=risk_profile, min_score=min_score, max_hazard=max_hazard, min_liquidity=min_liquidity, limit=limit, **_ignored)
    out["version"] = VERSION
    return out


def run_direct_quant_scan(  # type: ignore[override]
    max_pairs: int = 0,
    deep_limit: int = 120,
    min_quote_volume: float = 0.0,
    risk_profile: str = "balanced",
    min_score: Optional[float] = None,
    max_hazard: Optional[float] = None,
    min_liquidity: Optional[float] = None,
    intervals: Sequence[str] = ("15m", "1h", "4h", "1d"),
    candle_limit: int = 220,
    include_orderbook: bool = True,
    workers: int = 8,
    exchange: str = "gateio",
    quote_assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    started = time.time()
    exchange_id = normalize_direct_exchange(exchange)
    q_assets = normalize_quote_assets(quote_assets, exchange_id)
    if exchange_id == "auto":
        errors: List[str] = []
        for ex in ("gateio", "okx", "binance_tr"):
            try:
                payload = run_direct_quant_scan(
                    max_pairs=max_pairs,
                    deep_limit=deep_limit,
                    min_quote_volume=min_quote_volume,
                    risk_profile=risk_profile,
                    min_score=min_score,
                    max_hazard=max_hazard,
                    min_liquidity=min_liquidity,
                    intervals=intervals,
                    candle_limit=candle_limit,
                    include_orderbook=include_orderbook,
                    workers=workers,
                    exchange=ex,
                    quote_assets=(q_assets if ex == "binance_tr" else ("USDT",)),
                )
                ds = payload.setdefault("direct_scan", {})
                if safe_int(ds.get("tickers_received"), 0) > 0:
                    ds["auto_exchange_requested"] = True
                    ds["auto_exchange_selected"] = ex
                    ds["auto_exchange_errors_before_success"] = errors
                    payload["source"] = f"direct_{ex}_public_rest_auto"
                    return payload
                errors.append(f"{ex}: no tickers")
            except Exception as exc:
                errors.append(f"{ex}: {str(exc)[:180]}")
        raise RuntimeError("Auto exchange fallback failed: " + " | ".join(errors))

    # Gate/OKX replacement sources are USDT spot scanners in this notebook.
    if exchange_id in {"gateio", "okx"}:
        q_assets = ("USDT",)
    full_market_mode = bool(exchange_id in {"gateio", "okx"} and tuple(q_assets) == ("USDT",) and safe_int(max_pairs, 0) <= 0)
    if full_market_mode:
        min_quote_volume = 0.0
    settings = profile_settings(risk_profile, min_score, max_hazard, min_liquidity)
    timeout_env = "ASTROGATE_BINANCE_TR_TIMEOUT" if exchange_id == "binance_tr" else "ASTROGATE_GATE_TIMEOUT"
    client = make_public_client(exchange_id, timeout=safe_int(os.environ.get(timeout_env), 8 if exchange_id == "binance_tr" else 15))
    scan_warnings: List[str] = []

    try:
        if exchange_id == "binance_tr":
            if full_market_mode:
                probe_limit = 0
            else:
                probe_limit = min(max(int(max_pairs) * 2, int(max_pairs) + 20), 120)
            tickers = client.fetch_tickers(quote_assets=q_assets, max_symbols=probe_limit, workers=int(min(max(1, int(workers)), 6)))
        else:
            tickers = client.fetch_tickers()
    except Exception as exc:
        tickers = []
        scan_warnings.append(f"ticker_fetch_failed: {str(exc)[:240]}")
    if exchange_id == "binance_tr" and not tickers:
        reason = getattr(client, "last_market_data_error", "") or getattr(client, "last_symbol_error", "") or "Binance TR public market-data yanıtı boş döndü"
        scan_warnings.append(f"no_binance_tr_tickers: {str(reason)[:240]}")
    try:
        meta = normalize_pair_meta(client.fetch_currency_pairs())
    except Exception as exc:
        meta = normalize_pair_meta(make_binance_tr_fallback_symbols(q_assets)) if exchange_id == "binance_tr" else {}
        scan_warnings.append(f"symbol_fetch_failed: {str(exc)[:240]}")
    try:
        lowcap = client.fetch_lowcap_tokens()
    except Exception as exc:
        lowcap = []
        scan_warnings.append(f"lowcap_fetch_failed: {str(exc)[:240]}")

    universe_limit = 0 if full_market_mode else max(1, int(max_pairs))
    universe = build_universe(tickers, meta, lowcap, min_quote_volume=min_quote_volume, limit=universe_limit, quote_assets=q_assets)
    stage1_count = len(universe)
    rows: List[Dict[str, Any]] = []

    def fetch_features(item: Dict[str, Any]) -> Dict[str, Any]:
        pair = item["pair"]
        features_by_tf: List[Dict[str, Any]] = []
        quality_flags: List[float] = []
        tf_errors: List[str] = []
        for interval in intervals:
            try:
                df = client.fetch_candles(pair, interval=interval, limit=candle_limit)
                quality_flags.append(data_quality_report(df).get("score", 0.0))
                feat = compute_candle_features(df)
                feat["timeframe"] = interval
                features_by_tf.append(feat)
            except Exception as exc:
                tf_errors.append(f"{interval}: {str(exc)[:120]}")
        merged = _ag_v662_merge_direct_features(item, features_by_tf, intervals, quality_flags, tf_errors)
        if tf_errors and not features_by_tf:
            merged["error"] = "; ".join(tf_errors[:4])
            merged["hazard_score"] = 100.0
            merged["liquidity_score"] = infer_liquidity_from_volume(item)
        return merged

    max_workers = max(1, int(clamp(safe_float(workers, 8), 1, 12)))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(fetch_features, item): item for item in universe}
        for fut in as_completed(futures):
            item = futures[fut]
            try:
                rows.append(fut.result())
            except Exception as exc:
                rows.append({
                    **item,
                    "error": str(exc)[:240],
                    "hazard_score": 100.0,
                    "liquidity_score": infer_liquidity_from_volume(item),
                    "opportunity_score": 0.0,
                    "consensus_label": "VERİ HATASI",
                    "research_score": 0.0,
                })

    rows.sort(key=lambda r: (-safe_float(r.get("opportunity_score"), 0.0), safe_float(r.get("hazard_score"), 100.0), -safe_float(r.get("quote_volume_24h"), 0.0)))
    deep_rows = rows[: max(0, min(len(rows), int(deep_limit)))]
    if include_orderbook:
        for row in deep_rows:
            try:
                book = client.fetch_order_book(str(row.get("pair")), limit=50)
                candle_information_edge = safe_float(row.get("information_edge_score"), 45.0)
                candle_entropy_penalty = safe_float(row.get("entropy_penalty"), 12.0)
                row.update(parse_orderbook_metrics(book, safe_float(row.get("last_price"), 0.0)))
                if "book_information_edge_score" in row:
                    row["information_edge_score"] = round(clamp(0.62 * candle_information_edge + 0.38 * safe_float(row.get("book_information_edge_score"), 45.0), 0, 100), 2)
                    row["entropy_penalty"] = round(clamp(max(candle_entropy_penalty, safe_float(row.get("book_entropy_penalty"), 12.0)), 0, 55), 2)
                book_liq = safe_float(row.get("liquidity_score"), infer_liquidity_from_volume(row))
                volume_liq = infer_liquidity_from_volume(row)
                row["liquidity_score"] = round(clamp(0.58 * book_liq + 0.42 * volume_liq, 0, 100), 2)
            except Exception as exc:
                row["orderbook_error"] = str(exc)[:200]
                row["liquidity_score"] = infer_liquidity_from_volume(row)

    npi_limit = int(clamp(safe_float(os.environ.get("ASTROGATE_NPI_DEEP_LIMIT", min(len(deep_rows), 12)), min(len(deep_rows), 12)), 0, max(0, len(deep_rows))))
    for row in deep_rows[:npi_limit]:
        try:
            if "attach_positioning_snapshot" in globals():
                attach_positioning_snapshot(row, exchange_id=exchange_id, quote_asset=row.get("quote_asset"), deep=True)
        except Exception as exc:
            row["positioning_error"] = str(exc)[:220]

    for row in rows:
        if "liquidity_score" not in row:
            row["liquidity_score"] = infer_liquidity_from_volume(row)

    synthetic_summary = {
        "consensus": rows,
        "consensus_count": len(rows),
        "universe_count": len(tickers),
        "eligible_pairs": stage1_count,
        "market_regime": market_regime_from_rows(rows),
    }
    health = {"summary_ready": True, "data_age_sec": 0, "last_success_scan": utc_now_iso()}
    payload = build_quant_terminal(
        synthetic_summary,
        health,
        risk_profile=risk_profile,
        min_score=settings["min_score"],
        max_hazard=settings["max_hazard"],
        min_liquidity=settings["min_liquidity"],
        limit=max(8, int(deep_limit)),
    )
    payload["source"] = f"direct_{exchange_id}_public_rest" + ("_full_usdt" if full_market_mode else "")

    # Full market export and radar built from every retained Stage 2 row.
    try:
        regime = payload.get("regime") or market_regime_from_context(synthetic_summary, health)
        all_candidates = [build_candidate(row, regime, settings) for row in rows]
        all_candidates.sort(key=_ag_v662_sort_candidate)
        radar_limit = int(clamp(safe_float(os.environ.get("ASTROGATE_MARKET_RADAR_LIMIT"), 120), 24, 240))
        payload.setdefault("candidates", {})["market_radar"] = all_candidates[:radar_limit]
        payload["market_scan_candidates"] = [_ag_v662_compact_candidate(c) for c in all_candidates]
        payload["market_radar"] = {
            "enabled": True,
            "displayed": len(payload["candidates"].get("market_radar") or []),
            "source": "all_stage2_analyzed_candidates",
            "note": "Ready/watch strict karar kovalaridir; Market Radar tum taranan evrenden en iyi skorlanan genis listedir.",
        }
    except Exception as exc:
        payload["market_scan_candidates_error"] = str(exc)[:240]
        payload.setdefault("market_scan_candidates", [])

    if full_market_mode and stage1_count != len(rows):
        scan_warnings.append(f"full_market_stage_mismatch: eligible={stage1_count} analyzed={len(rows)}")
    if full_market_mode and stage1_count == len(rows):
        scan_warnings.append("full_market_ok: every eligible USDT spot pair was carried through Stage 2 accounting; portal buckets display only top decision candidates.")

    payload["direct_scan"] = {
        "exchange": exchange_id,
        "quote_assets": list(q_assets),
        "api_base": getattr(client, "active_base", ""),
        "site_base": getattr(client, "active_site_base", None),
        "started_at": utc_now_iso(),
        "duration_sec": round(time.time() - started, 2),
        "tickers_received": len(tickers),
        "stage1_universe_passed": stage1_count,
        "stage2_fast_analyzed": len(rows),
        "stage2_rows_retained_even_if_no_opportunity": True,
        "stage3_orderbook_analyzed": len(deep_rows) if include_orderbook else 0,
        "lowcap_tokens_received": len(lowcap),
        "max_pairs": int(max_pairs),
        "universe_limit_applied": None if full_market_mode else int(max_pairs),
        "deep_limit": int(deep_limit),
        "intervals": list(intervals),
        "paper_only": True,
        "warnings": list(dict.fromkeys([str(w) for w in scan_warnings if w])),
        "symbol_fallback_used": bool(getattr(client, "last_symbol_fallback", False)),
        "full_market_usdt_mode": full_market_mode,
        "full_market_scope": "all eligible spot pairs quoted in USDT from selected exchange; excludes leveraged and ETF-style tokens",
        "candidate_buckets_are_top_display_only": True,
        "ready_watch_is_not_market_coverage": True,
        "full_market_export_rows": len(payload.get("market_scan_candidates") or []),
        "leveraged_etf_filter": "exclude BULL/BEAR/2L/2S/3L/3S/5L/5S/UP/DOWN/HALF/HEDGE/MOON/ETF bases",
        "lob_history_enabled": bool(_ag_v660_lob_history_settings()[0]) if "_ag_v660_lob_history_settings" in globals() else False,
        "lob_history_snapshots_per_deep_pair": int(_ag_v660_lob_history_settings()[1]) if "_ag_v660_lob_history_settings" in globals() else 0,
        "lob_history_interval_sec": float(_ag_v660_lob_history_settings()[2]) if "_ag_v660_lob_history_settings" in globals() else 0.0,
        "market_data_sources_available": ["gateio", "okx", "auto", "binance_tr"],
        "okx_selectable_in_portal": True,
    }
    payload["all_candidates_count"] = len(rows)
    payload["full_market_scanned_pair_count"] = len(rows)
    payload["full_market_eligible_pair_count"] = stage1_count
    payload["market_coverage"] = {
        "tickers_received": len(tickers),
        "eligible_usdt_after_filters": stage1_count,
        "fast_candle_analyzed": len(rows),
        "deep_orderbook_analyzed": len(deep_rows) if include_orderbook else 0,
        "full_csv_rows": len(payload.get("market_scan_candidates") or []),
        "candidate_buckets_are_thresholded": True,
        "note": "Market coverage is measured by stage1/stage2/CSV rows, not ready/watch bucket counts.",
    }
    payload["version"] = VERSION
    with _CACHE_LOCK:
        _DIRECT_SCAN_CACHE["last_scan_at"] = utc_now_iso()
        _DIRECT_SCAN_CACHE["payload"] = copy.deepcopy(payload)
        _DIRECT_SCAN_CACHE["error"] = None
    return payload


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V662_PRE_BUILD_ADVANCED(candidates, portfolio)
    de = out.setdefault("decision_engine", {})
    de.update({
        "version": VERSION,
        "market_sources": ["gateio", "okx", "auto", "binance_tr"],
        "portal_okx_menu": "visible_topbar_and_control_panel",
        "full_market_scan_mode": "max_pairs<=0 retains all eligible USDT spot pairs through Stage 2 before candidate filtering",
        "market_radar": "top list from all Stage 2 candidates, separate from READY/WATCH buckets",
    })
    out["note"] = (str(out.get("note") or "") + " v6.6.2: OKX menu + hard full-market Stage-2 retention active.").strip()
    return out


def candidates_to_csv(payload: Dict[str, Any]) -> str:  # type: ignore[override]
    full_rows = payload.get("market_scan_candidates") if isinstance(payload, dict) else None
    if isinstance(full_rows, list) and full_rows:
        try:
            fields: List[str] = []
            preferred = [
                "bucket", "pair", "exchange", "quote_asset", "status", "final_score", "meta_rank_score", "posterior_pct",
                "playbook_key", "playbook_name", "playbook_side", "liquidity_score", "hazard_score", "mtf_harmony_score",
                "mtf_confluence_count", "mtf_required_count", "expectancy_r", "profit_factor", "wyckoff_ai_label",
                "wyckoff_ai_confidence", "hmm_regime_label", "lob_spoofing_intensity", "microstructure_reliable",
                "orderbook_available", "positioning_bias", "crowding_risk", "trade_url",
            ]
            for key in preferred:
                if any(isinstance(r, dict) and key in r for r in full_rows):
                    fields.append(key)
            for r in full_rows:
                if isinstance(r, dict):
                    for k in r.keys():
                        if k not in fields:
                            fields.append(k)
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for r in full_rows:
                if isinstance(r, dict):
                    writer.writerow(r)
            return "\ufeff" + buf.getvalue()
        except Exception:
            pass
    return _ASTRO_V662_PRE_CANDIDATES_TO_CSV(payload)

# ---------------------------------------------------------------------------
# ASTROGATE_COLAB_PATCH_V670_FULLMARKET_6000
# ---------------------------------------------------------------------------
# Runtime-only Colab patch. No embedded project ZIP/project package is used; this file is
# patched after the GitHub repository is cloned.  The patch makes the direct
# scanner target up to 6000 eligible USDT spot pairs and
# treats READY/WATCH counts as decision buckets, not market coverage.

VERSION = "v6.7.0-okx-6000-fullmarket-github"
try:
    HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.7.0-okx-6000-fullmarket-github/1.0"
except Exception:
    pass

_ASTRO_V670_TARGET_PAIRS = 6000
_ASTRO_V670_PRE_RUN_DIRECT_SCAN = run_direct_quant_scan
_ASTRO_V670_PRE_BUILD_ADVANCED = build_advanced_quant_intelligence
_ASTRO_V670_PRE_CANDIDATES_TO_CSV = candidates_to_csv


def run_direct_quant_scan(  # type: ignore[override]
    max_pairs: int = _ASTRO_V670_TARGET_PAIRS,
    deep_limit: int = 240,
    min_quote_volume: float = 0.0,
    risk_profile: str = "balanced",
    min_score: Optional[float] = None,
    max_hazard: Optional[float] = None,
    min_liquidity: Optional[float] = None,
    intervals: Sequence[str] = ("15m", "1h", "4h", "1d"),
    candle_limit: int = 220,
    include_orderbook: bool = True,
    workers: int = 8,
    exchange: str = "okx",
    quote_assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    target = int(clamp(safe_float(os.environ.get("ASTROGATE_FULL_MARKET_TARGET_PAIRS"), _ASTRO_V670_TARGET_PAIRS), 1, _ASTRO_V670_TARGET_PAIRS))
    requested_max = int(safe_float(max_pairs, target))
    if requested_max <= 0:
        requested_max = target
    requested_max = int(clamp(requested_max, 1, target))
    exchange_id = normalize_direct_exchange(exchange or os.environ.get("ASTROGATE_QUANT_V6_EXCHANGE") or "okx")
    if exchange_id == "auto":
        # Prefer OKX first because Binance TR is often HTTP 451 from Colab and
        # Gate.io may return a smaller public universe in some regions.
        errors: List[str] = []
        for ex in ("okx", "gateio", "binance_tr"):
            try:
                payload = run_direct_quant_scan(
                    max_pairs=requested_max,
                    deep_limit=deep_limit,
                    min_quote_volume=min_quote_volume,
                    risk_profile=risk_profile,
                    min_score=min_score,
                    max_hazard=max_hazard,
                    min_liquidity=min_liquidity,
                    intervals=intervals,
                    candle_limit=candle_limit,
                    include_orderbook=include_orderbook,
                    workers=workers,
                    exchange=ex,
                    quote_assets=(quote_assets if ex == "binance_tr" else ("USDT",)),
                )
                ds = payload.setdefault("direct_scan", {})
                if safe_int(ds.get("tickers_received"), 0) > 0:
                    ds["auto_exchange_requested"] = True
                    ds["auto_exchange_selected"] = ex
                    ds["auto_exchange_order"] = ["okx", "gateio", "binance_tr"]
                    ds["auto_exchange_errors_before_success"] = errors
                    payload["source"] = f"direct_{ex}_public_rest_auto_v670"
                    return payload
                errors.append(f"{ex}: no tickers")
            except Exception as exc:
                errors.append(f"{ex}: {str(exc)[:180]}")
        raise RuntimeError("Auto exchange fallback failed: " + " | ".join(errors))

    payload = _ASTRO_V670_PRE_RUN_DIRECT_SCAN(
        max_pairs=requested_max,
        deep_limit=deep_limit,
        min_quote_volume=min_quote_volume,
        risk_profile=risk_profile,
        min_score=min_score,
        max_hazard=max_hazard,
        min_liquidity=min_liquidity,
        intervals=intervals,
        candle_limit=candle_limit,
        include_orderbook=include_orderbook,
        workers=workers,
        exchange=exchange_id,
        quote_assets=(quote_assets if exchange_id == "binance_tr" else ("USDT",)),
    )
    try:
        ds = payload.setdefault("direct_scan", {})
        stage1 = safe_int(ds.get("stage1_universe_passed") or ds.get("universe_pairs_after_filters"), 0)
        stage2 = safe_int(ds.get("stage2_fast_analyzed") or ds.get("fast_candle_analyzed_pairs"), 0)
        tickers = safe_int(ds.get("tickers_received_before_filters") or ds.get("tickers_received"), 0)
        full_like = bool(stage1 > 0 and stage2 >= max(1, min(stage1, requested_max)))
        ds.update({
            "exchange": exchange_id,
            "exchange_selected": exchange_id,
            "quote_assets": ["USDT"] if exchange_id in {"okx", "gateio"} else list(normalize_quote_assets(quote_assets, exchange_id)),
            "requested_market_target_pairs": requested_max,
            "full_market_target_pairs": target,
            "max_pairs": requested_max,
            "universe_limit_applied": requested_max,
            "full_market_usdt_mode": bool(exchange_id in {"okx", "gateio"} and requested_max >= target),
            "target_6000_or_nearest": True,
            "target_coverage_note": f"Scanner hedefi {target} pair; borsa/filtrelerden daha az çift gelirse eldeki tüm uygun USDT spot evreni taranır.",
            "scanner_funnel_108_guard": "Original scanner auto cap bypassed by pair_scan_mode=all; Direct Scan maxPairs defaults to target.",
            "ready_watch_is_not_market_coverage": True,
            "candidate_buckets_are_top_display_only": True,
            "market_coverage_ok": bool(stage2 > 0 and stage2 >= min(stage1 or stage2, requested_max)),
        })
        payload["version"] = VERSION
        payload["all_candidates_count"] = stage2 or payload.get("all_candidates_count")
        payload["full_market_scanned_pair_count"] = stage2 or payload.get("full_market_scanned_pair_count")
        payload["full_market_eligible_pair_count"] = stage1 or payload.get("full_market_eligible_pair_count")
        payload["market_coverage"] = {
            **(payload.get("market_coverage") or {}),
            "target_pairs": target,
            "requested_pairs": requested_max,
            "tickers_received": tickers,
            "eligible_usdt_after_filters": stage1,
            "fast_candle_analyzed": stage2,
            "deep_orderbook_analyzed": safe_int(ds.get("stage3_orderbook_analyzed"), 0),
            "ready_watch_is_not_market_coverage": True,
            "note": f"Market coverage = stage1/stage2 rows. READY/WATCH only strict decision buckets. Target {target} or nearest exchange universe.",
        }
    except Exception as exc:
        payload.setdefault("direct_scan", {})["v670_coverage_patch_error"] = str(exc)[:220]
    return payload


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V670_PRE_BUILD_ADVANCED(candidates, portfolio)
    de = out.setdefault("decision_engine", {})
    de.update({
        "version": VERSION,
        "default_market_source": "OKX Spot",
        "full_market_target_pairs": _ASTRO_V670_TARGET_PAIRS,
        "original_scanner_108_guard": "DEFAULT_PAIR_SCAN_MODE=all and JS trigger sends pair_scan_mode=all",
        "lob_window_default": "20 snapshots × 0.5s = about 10s REST-observed book-pressure window",
        "embedded_project_package": False,
    })
    out["note"] = (str(out.get("note") or "") + " v6.7.0: GitHub clone + runtime patch, OKX control panel, 6000-target full-market scan.").strip()
    return out

# ---------------------------------------------------------------------------
# v6.8.0 PATCH: Resilient Full-Market Ticker Census + Non-Blocking Deep Scan Guard
# ---------------------------------------------------------------------------
# v6.7.0 still attempted a heavy synchronous scan when the portal requested
# 6000 pairs: ticker + 4 timeframe candles + orderbook/LOB history could keep a
# Colab/Cloudflare HTTP request waiting until it failed.  This patch separates
# market coverage from heavy enrichment:
#   * Full-market scan fetches the exchange ticker/instrument census first.
#   * All eligible USDT spot pairs are retained in market_scan_candidates.
#   * Candle/orderbook enrichment is optional and capped by explicit budgets.
#   * READY/WATCH remains a strict decision bucket over the best enriched subset.

VERSION = "v6.8.0-resilient-fullmarket-census"
try:
    HEADERS["User-Agent"] = "astrogate-adaptive-quant-terminal-v6.8.0-resilient-fullmarket-census/1.0"
except Exception:
    pass

_ASTRO_V680_TARGET_PAIRS = 6000
_ASTRO_V680_PRE_RUN_DIRECT_SCAN = run_direct_quant_scan
_ASTRO_V680_PRE_BUILD_ADVANCED = build_advanced_quant_intelligence
_ASTRO_V680_PRE_CANDIDATES_TO_CSV = candidates_to_csv


def _ag_v680_env_int(name: str, default: int, low: int = 0, high: int = 100000) -> int:
    return int(clamp(safe_float(os.environ.get(name), default), low, high))


def _ag_v680_env_bool(name: str, default: bool = True) -> bool:
    raw = str(os.environ.get(name, "1" if default else "0")).strip().lower()
    return raw not in {"0", "false", "no", "off", "disabled"}


def _ag_v680_score_ticker_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row or {})
    chg = safe_float(out.get("change_pct_24h"), 0.0)
    abs_chg = abs(chg)
    liq = infer_liquidity_from_volume(out)
    spread = safe_float(out.get("spread_proxy_bps"), 0.0)
    spread_quality = clamp(100.0 - min(70.0, spread * 3.0), 0.0, 100.0) if spread > 0 else 60.0
    momentum = clamp(50.0 + chg * 3.0, 0.0, 100.0)
    break_score = clamp(42.0 + max(0.0, chg) * 4.5 + sigmoid((abs_chg - 2.0) / 3.0) * 18.0, 0.0, 100.0)
    squeeze = clamp(35.0 + sigmoid((abs_chg - 5.0) / 4.0) * 40.0, 0.0, 100.0)
    hazard = clamp(22.0 + max(0.0, abs_chg - 10.0) * 3.5 + max(0.0, spread - 12.0) * 0.7 + (55.0 - min(liq, 55.0)) * 0.35, 8.0, 95.0)
    opp = clamp(0.34 * liq + 0.24 * momentum + 0.20 * break_score + 0.12 * spread_quality + 0.10 * (100.0 - hazard), 0.0, 100.0)
    out.update({
        "liquidity_score": round(liq, 2),
        "trend_quality": round(momentum, 2),
        "momentum_score": round(momentum, 2),
        "signal_score": round(opp, 2),
        "breakout_score": round(break_score, 2),
        "bottom_score": round(clamp(50.0 - chg * 1.7, 0.0, 100.0), 2),
        "squeeze_score": round(squeeze, 2),
        "hazard_score": round(hazard, 2),
        "stability_score": round(clamp(100.0 - hazard, 0.0, 100.0), 2),
        "resilience_score": round(clamp(0.55 * liq + 0.45 * (100.0 - hazard), 0.0, 100.0), 2),
        "q_prob": round(clamp(0.55 * opp + 0.45 * (100.0 - hazard), 0.0, 100.0), 2),
        "opportunity_score": round(opp, 2),
        "research_score": round(opp, 2),
        "consensus_score": round(opp, 2),
        "consensus_label": "Full Market Ticker Census",
        "current_wyckoff_phase": "Ticker-only / Data Wait",
        "wyckoff_classifier_mode": "ticker_census_only_pair_detail_for_deep_wyckoff",
        "wyckoff_ai_label": "ticker_census",
        "wyckoff_ai_confidence": 0.0,
        "microstructure_available": False,
        "microstructure_reliable": False,
        "microstructure_weight": 0.0,
        "orderbook_available": False,
        "spoofing_detection_mode": "disabled_in_fullmarket_http_scan_use_pair_detail_or_ws_collector",
        "enhanced_spoofing_score": None,
        "lob_spoofing_intensity": None,
        "data_stage": "stage2_ticker_census",
        "data_quality": {"score": 55.0, "mode": "ticker_census", "note": "Full-market HTTP scan: all eligible tickers retained; deep candle/LOB is budgeted separately."},
    })
    if "ensure_v64_feature_defaults" in globals():
        try:
            out = ensure_v64_feature_defaults(out)
        except Exception:
            pass
    return out


def _ag_v680_compact_market_row(row: Dict[str, Any]) -> Dict[str, Any]:
    pair = str(row.get("pair") or row.get("currency_pair") or row.get("symbol") or "")
    return {
        "bucket": "market",
        "pair": pair,
        "exchange": normalize_direct_exchange(row.get("exchange") or "okx"),
        "quote_asset": row.get("quote_asset") or (pair.rsplit("_", 1)[-1] if "_" in pair else "USDT"),
        "status": row.get("status") or "MARKET TICKER",
        "data_stage": row.get("data_stage") or "stage2_ticker_census",
        "last_price": row.get("last_price"),
        "quote_volume_24h": row.get("quote_volume_24h"),
        "change_pct_24h": row.get("change_pct_24h"),
        "spread_proxy_bps": row.get("spread_proxy_bps"),
        "final_score": row.get("opportunity_score"),
        "meta_rank_score": row.get("opportunity_score"),
        "posterior_pct": None,
        "playbook_key": "ticker_census",
        "playbook_name": "Full Market Ticker Census",
        "playbook_side": "watch_only",
        "liquidity_score": row.get("liquidity_score"),
        "hazard_score": row.get("hazard_score"),
        "mtf_harmony_score": row.get("mtf_harmony_score"),
        "mtf_confluence_count": row.get("mtf_confluence_count"),
        "mtf_required_count": row.get("mtf_required_count"),
        "wyckoff_ai_label": row.get("wyckoff_ai_label"),
        "wyckoff_ai_confidence": row.get("wyckoff_ai_confidence"),
        "hmm_regime_label": row.get("hmm_regime_label") or "ticker-census",
        "lob_spoofing_intensity": None,
        "microstructure_reliable": False,
        "orderbook_available": False,
        "trade_url": row.get("trade_url") or default_trade_url(pair, row.get("exchange") or "okx"),
    }


def _ag_v680_pick_enrichment_rows(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    if limit <= 0:
        return []
    ranked = sorted(
        list(rows or []),
        key=lambda r: (
            -safe_float(r.get("opportunity_score"), 0.0),
            -safe_float(r.get("quote_volume_24h"), 0.0),
            safe_float(r.get("hazard_score"), 95.0),
        ),
    )
    return ranked[: max(0, int(limit))]


def _ag_v680_enrich_rows_with_candles(
    client: Any,
    rows: List[Dict[str, Any]],
    intervals: Sequence[str],
    candle_limit: int,
    workers: int,
) -> Tuple[int, List[str]]:
    if not rows:
        return 0, []
    errors: List[str] = []
    interval_count = _ag_v680_env_int("ASTROGATE_FULLMARKET_INTERVAL_COUNT", 1, 1, 4)
    tf_list = [str(x) for x in intervals if str(x) in {"15m", "1h", "4h", "1d"}][:interval_count] or ["1h"]
    lim = int(clamp(safe_float(candle_limit, 120), 60, 180))

    def enrich_one(row: Dict[str, Any]) -> Dict[str, Any]:
        pair = str(row.get("pair") or "")
        features_by_tf: List[Dict[str, Any]] = []
        quality_flags: List[float] = []
        tf_errors: List[str] = []
        for interval in tf_list:
            try:
                df = client.fetch_candles(pair, interval=interval, limit=lim)
                quality_flags.append(data_quality_report(df).get("score", 0.0))
                feat = compute_candle_features(df)
                feat["timeframe"] = interval
                features_by_tf.append(feat)
            except Exception as exc:
                tf_errors.append(f"{interval}: {str(exc)[:90]}")
        if features_by_tf:
            merged = _ag_v662_merge_direct_features(row, features_by_tf, tf_list, quality_flags, tf_errors) if "_ag_v662_merge_direct_features" in globals() else dict(row)
            merged["data_stage"] = "stage2_ticker_plus_candle_enriched"
            merged["technical_candle_enriched"] = True
            merged["technical_timeframes_used"] = tf_list
            return merged
        row = dict(row)
        row["technical_candle_enriched"] = False
        row["technical_enrichment_error"] = "; ".join(tf_errors[:3])
        return row

    max_workers = int(clamp(safe_float(workers, 6), 1, 8))
    by_pair = {str(r.get("pair")): r for r in rows}
    enriched_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(enrich_one, r): str(r.get("pair") or "") for r in rows}
        for fut in as_completed(futures):
            pair = futures[fut]
            try:
                merged = fut.result()
                if merged.get("technical_candle_enriched"):
                    enriched_count += 1
                if pair in by_pair:
                    by_pair[pair].clear()
                    by_pair[pair].update(merged)
            except Exception as exc:
                errors.append(f"{pair}: {str(exc)[:120]}")
    return enriched_count, errors[:12]


def _ag_v680_resilient_fullmarket_scan(
    max_pairs: int = _ASTRO_V680_TARGET_PAIRS,
    deep_limit: int = 0,
    min_quote_volume: float = 0.0,
    risk_profile: str = "balanced",
    min_score: Optional[float] = None,
    max_hazard: Optional[float] = None,
    min_liquidity: Optional[float] = None,
    intervals: Sequence[str] = ("15m", "1h", "4h", "1d"),
    candle_limit: int = 120,
    include_orderbook: bool = False,
    workers: int = 6,
    exchange: str = "okx",
    quote_assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    started = time.time()
    exchange_id = normalize_direct_exchange(exchange)
    target = int(clamp(safe_float(max_pairs, _ASTRO_V680_TARGET_PAIRS), 1, _ASTRO_V680_TARGET_PAIRS))
    if exchange_id in {"okx", "gateio"}:
        q_assets = ("USDT",)
    else:
        q_assets = normalize_quote_assets(quote_assets, exchange_id)
    warnings: List[str] = []
    client = make_public_client(exchange_id, timeout=safe_int(os.environ.get("ASTROGATE_GATE_TIMEOUT"), 12))

    try:
        tickers = client.fetch_tickers()
    except Exception as exc:
        tickers = []
        warnings.append(f"ticker_fetch_failed: {str(exc)[:240]}")
    try:
        meta = normalize_pair_meta(client.fetch_currency_pairs())
    except Exception as exc:
        meta = {}
        warnings.append(f"instrument_fetch_failed: {str(exc)[:240]}")
    try:
        lowcap = client.fetch_lowcap_tokens()
    except Exception:
        lowcap = []

    if not tickers:
        raise RuntimeError("Public ticker endpoint boş döndü; OKX/Gate erişimi veya network/rate-limit kontrol edilmeli. " + " | ".join(warnings[-3:]))

    universe = build_universe(
        tickers,
        meta,
        lowcap,
        min_quote_volume=safe_float(min_quote_volume, 0.0),
        limit=target,
        quote_assets=q_assets,
    )
    rows = [_ag_v680_score_ticker_row(r) for r in universe]
    rows.sort(key=lambda r: (-safe_float(r.get("opportunity_score"), 0.0), -safe_float(r.get("quote_volume_24h"), 0.0), safe_float(r.get("hazard_score"), 95.0)))

    if not rows:
        raise RuntimeError("Ticker geldi ancak filtreye uyan USDT spot pair kalmadı; leveraged/ETF/stable filtreleri ve quote seçimi kontrol edilmeli.")

    # Optional candle enrichment is intentionally tiny for full-market HTTP scans.
    # Heavy LOB/orderbook is disabled in this mode because LOB history * deep N is
    # the primary reason for 'data waiting -> error' in Colab tunnels.
    candle_enrich_limit = _ag_v680_env_int("ASTROGATE_FULLMARKET_CANDLE_ENRICH_LIMIT", 0, 0, 240)
    enrich_rows = _ag_v680_pick_enrichment_rows(rows, candle_enrich_limit)
    enriched_count, enrich_errors = _ag_v680_enrich_rows_with_candles(client, enrich_rows, intervals, candle_limit, workers) if enrich_rows else (0, [])
    if enrich_errors:
        warnings.append("candle_enrichment_partial: " + " | ".join(enrich_errors[:3]))

    settings = profile_settings(risk_profile, min_score, max_hazard, min_liquidity)
    candidate_build_limit = _ag_v680_env_int("ASTROGATE_FULLMARKET_CANDIDATE_BUILD_LIMIT", 240, 24, 600)
    terminal_rows = rows[: min(len(rows), candidate_build_limit)]
    synthetic_summary = {
        "consensus": terminal_rows,
        "consensus_count": len(terminal_rows),
        "universe_count": len(tickers),
        "eligible_pairs": len(rows),
        "market_regime": market_regime_from_rows(terminal_rows or rows),
    }
    health = {"summary_ready": True, "data_age_sec": 0, "last_success_scan": utc_now_iso()}
    payload = build_quant_terminal(
        synthetic_summary,
        health,
        risk_profile=risk_profile,
        min_score=settings["min_score"],
        max_hazard=settings["max_hazard"],
        min_liquidity=settings["min_liquidity"],
        limit=max(12, min(60, candidate_build_limit)),
    )
    payload["source"] = f"direct_{exchange_id}_public_rest_fullmarket_census"
    payload["version"] = VERSION
    payload["market_scan_candidates"] = [_ag_v680_compact_market_row(r) for r in rows]
    payload["all_candidates_count"] = len(rows)
    payload["full_market_scanned_pair_count"] = len(rows)
    payload["full_market_eligible_pair_count"] = len(rows)
    payload["full_market_scan_note"] = "v6.8: Full-market coverage is ticker/instrument census first; candles/LOB are capped enrichment budgets to avoid Colab tunnel timeouts. READY/WATCH are not market coverage."
    payload["market_coverage"] = {
        "target_pairs": _ASTRO_V680_TARGET_PAIRS,
        "requested_pairs": target,
        "tickers_received": len(tickers),
        "eligible_usdt_after_filters": len(rows),
        "stage2_ticker_census_rows": len(rows),
        "technical_candle_enriched": enriched_count,
        "candidate_build_rows": len(terminal_rows),
        "deep_orderbook_analyzed": 0,
        "full_csv_rows": len(rows),
        "ready_watch_is_not_market_coverage": True,
        "note": "6000 hedefi borsa/filtre sonrası en yakın uygun evrendir. Ağır candle/LOB tüm markete aynı HTTP isteğinde uygulanmaz.",
    }
    payload["direct_scan"] = {
        "exchange": exchange_id,
        "exchange_selected": exchange_id,
        "quote_assets": list(q_assets),
        "api_base": getattr(client, "active_base", ""),
        "started_at": utc_now_iso(),
        "duration_sec": round(time.time() - started, 2),
        "tickers_received": len(tickers),
        "tickers_received_before_filters": len(tickers),
        "stage1_universe_passed": len(rows),
        "universe_pairs_after_filters": len(rows),
        "stage2_fast_analyzed": len(rows),
        "fast_census_analyzed_pairs": len(rows),
        "technical_candle_analyzed": enriched_count,
        "stage3_orderbook_analyzed": 0,
        "deep_orderbook_analyzed_pairs": 0,
        "max_pairs": target,
        "universe_limit_applied": target,
        "deep_limit": int(deep_limit),
        "intervals": list(intervals),
        "paper_only": True,
        "full_market_usdt_mode": True,
        "full_market_scope": "all eligible spot pairs quoted in USDT from selected exchange; excludes leveraged/ETF-style and stable bases",
        "candidate_buckets_are_top_display_only": True,
        "ready_watch_is_not_market_coverage": True,
        "full_market_export_rows": len(rows),
        "lob_disabled_for_fullmarket_http_timeout_guard": True,
        "include_orderbook_requested": bool(include_orderbook),
        "orderbook_enrichment_policy": "disabled during 6000-target full-market HTTP scan; use pair detail or lower max_pairs for LOB",
        "candle_enrichment_limit": candle_enrich_limit,
        "candidate_build_limit": candidate_build_limit,
        "market_data_sources_available": ["okx", "gateio", "auto", "binance_tr"],
        "okx_selectable_in_portal": True,
        "warnings": list(dict.fromkeys([str(w) for w in warnings if w])),
    }
    try:
        payload.setdefault("advanced_quant_intelligence", {}).setdefault("decision_engine", {}).update({
            "version": VERSION,
            "fullmarket_timeout_guard": True,
            "scan_architecture": "ticker census full universe + capped technical enrichment + per-pair deep lens",
        })
    except Exception:
        pass
    with _CACHE_LOCK:
        _DIRECT_SCAN_CACHE["last_scan_at"] = utc_now_iso()
        _DIRECT_SCAN_CACHE["payload"] = copy.deepcopy(payload)
        _DIRECT_SCAN_CACHE["error"] = None
    return payload


def run_direct_quant_scan(  # type: ignore[override]
    max_pairs: int = _ASTRO_V680_TARGET_PAIRS,
    deep_limit: int = 0,
    min_quote_volume: float = 0.0,
    risk_profile: str = "balanced",
    min_score: Optional[float] = None,
    max_hazard: Optional[float] = None,
    min_liquidity: Optional[float] = None,
    intervals: Sequence[str] = ("15m", "1h", "4h", "1d"),
    candle_limit: int = 120,
    include_orderbook: bool = False,
    workers: int = 6,
    exchange: str = "okx",
    quote_assets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    exchange_id = normalize_direct_exchange(exchange or os.environ.get("ASTROGATE_QUANT_V6_EXCHANGE") or "okx")
    target = int(clamp(safe_float(os.environ.get("ASTROGATE_FULL_MARKET_TARGET_PAIRS"), _ASTRO_V680_TARGET_PAIRS), 1, _ASTRO_V680_TARGET_PAIRS))
    requested_max = int(safe_float(max_pairs, target))
    if requested_max <= 0:
        requested_max = target
    full_market_request = bool(requested_max >= 1000 or _ag_v680_env_bool("ASTROGATE_FORCE_FULL_MARKET_SCAN", True))
    if exchange_id == "auto":
        errors: List[str] = []
        for ex in ("okx", "gateio", "binance_tr"):
            try:
                payload = run_direct_quant_scan(
                    max_pairs=requested_max,
                    deep_limit=deep_limit,
                    min_quote_volume=min_quote_volume,
                    risk_profile=risk_profile,
                    min_score=min_score,
                    max_hazard=max_hazard,
                    min_liquidity=min_liquidity,
                    intervals=intervals,
                    candle_limit=candle_limit,
                    include_orderbook=include_orderbook,
                    workers=workers,
                    exchange=ex,
                    quote_assets=(quote_assets if ex == "binance_tr" else ("USDT",)),
                )
                ds = payload.setdefault("direct_scan", {})
                if safe_int(ds.get("stage1_universe_passed") or ds.get("tickers_received"), 0) > 0:
                    ds["auto_exchange_requested"] = True
                    ds["auto_exchange_selected"] = ex
                    ds["auto_exchange_order"] = ["okx", "gateio", "binance_tr"]
                    ds["auto_exchange_errors_before_success"] = errors
                    payload["source"] = f"direct_{ex}_public_rest_auto_v680"
                    return payload
                errors.append(f"{ex}: no eligible tickers")
            except Exception as exc:
                errors.append(f"{ex}: {str(exc)[:240]}")
        raise RuntimeError("Auto exchange fallback failed: " + " | ".join(errors))

    if full_market_request and exchange_id in {"okx", "gateio", "binance_tr"}:
        return _ag_v680_resilient_fullmarket_scan(
            max_pairs=min(requested_max, target),
            deep_limit=deep_limit,
            min_quote_volume=min_quote_volume,
            risk_profile=risk_profile,
            min_score=min_score,
            max_hazard=max_hazard,
            min_liquidity=min_liquidity,
            intervals=intervals,
            candle_limit=candle_limit,
            include_orderbook=include_orderbook,
            workers=workers,
            exchange=exchange_id,
            quote_assets=quote_assets,
        )

    return _ASTRO_V680_PRE_RUN_DIRECT_SCAN(
        max_pairs=requested_max,
        deep_limit=deep_limit,
        min_quote_volume=min_quote_volume,
        risk_profile=risk_profile,
        min_score=min_score,
        max_hazard=max_hazard,
        min_liquidity=min_liquidity,
        intervals=intervals,
        candle_limit=candle_limit,
        include_orderbook=include_orderbook,
        workers=workers,
        exchange=exchange_id,
        quote_assets=quote_assets,
    )


def build_advanced_quant_intelligence(candidates: List[Dict[str, Any]], portfolio: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # type: ignore[override]
    out = _ASTRO_V680_PRE_BUILD_ADVANCED(candidates, portfolio)
    de = out.setdefault("decision_engine", {})
    de.update({
        "version": VERSION,
        "default_market_source": "OKX Spot",
        "full_market_target_pairs": _ASTRO_V680_TARGET_PAIRS,
        "fullmarket_timeout_guard": "ticker census first; candles/LOB capped separately",
        "lob_fullmarket_policy": "disabled in 6000-target HTTP scan to avoid data-wait tunnel timeout",
        "embedded_project_package": False,
    })
    out["note"] = (str(out.get("note") or "") + " v6.8.0: resilient full-market ticker census + non-blocking deep-scan guard.").strip()
    return out


def candidates_to_csv(payload: Dict[str, Any]) -> str:  # type: ignore[override]
    rows = payload.get("market_scan_candidates") if isinstance(payload, dict) else None
    if isinstance(rows, list) and rows:
        try:
            fields: List[str] = []
            preferred = [
                "bucket", "pair", "exchange", "quote_asset", "status", "data_stage", "last_price", "quote_volume_24h",
                "change_pct_24h", "spread_proxy_bps", "final_score", "meta_rank_score", "posterior_pct", "playbook_key",
                "playbook_name", "playbook_side", "liquidity_score", "hazard_score", "mtf_harmony_score", "mtf_confluence_count",
                "mtf_required_count", "wyckoff_ai_label", "wyckoff_ai_confidence", "hmm_regime_label", "lob_spoofing_intensity",
                "microstructure_reliable", "orderbook_available", "trade_url",
            ]
            for key in preferred:
                if any(isinstance(r, dict) and key in r for r in rows):
                    fields.append(key)
            for r in rows:
                if isinstance(r, dict):
                    for key in r.keys():
                        if key not in fields:
                            fields.append(key)
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                if isinstance(r, dict):
                    writer.writerow(r)
            return "\ufeff" + buf.getvalue()
        except Exception:
            pass
    return _ASTRO_V680_PRE_CANDIDATES_TO_CSV(payload)
