






import os
import re
import json
import time
import math
import copy
import hashlib
import hmac
import queue
import threading
import uuid
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from fastapi import FastAPI, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
import uvicorn


CONFIG_PATH = os.environ.get("SCANNER_CONFIG_PATH", "scanner_config.json")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

COLAB_TEST_MODE = bool(CONFIG.get("COLAB_TEST_MODE", False))
COLAB_REQUIRE_PUBLIC_TOKEN = bool(CONFIG.get("COLAB_REQUIRE_PUBLIC_TOKEN", COLAB_TEST_MODE))
COLAB_ALLOW_LIVE_TRADING = bool(CONFIG.get("COLAB_ALLOW_LIVE_TRADING", False))
COLAB_FORCE_EXECUTION_MODE = str(CONFIG.get("COLAB_FORCE_EXECUTION_MODE", "paper")).strip().lower()
if COLAB_FORCE_EXECUTION_MODE not in {"paper", "shadow"}:
    COLAB_FORCE_EXECUTION_MODE = "paper"
COLAB_ENABLE_MOCK_LLM = bool(CONFIG.get("COLAB_ENABLE_MOCK_LLM", COLAB_TEST_MODE))
COLAB_API_TOKEN = str(os.environ.get("COLAB_API_TOKEN") or CONFIG.get("COLAB_API_TOKEN") or "").strip()
if COLAB_TEST_MODE and not COLAB_API_TOKEN:
    COLAB_API_TOKEN = uuid.uuid4().hex + uuid.uuid4().hex
COLAB_MAX_PUBLIC_DATA_AGE_SEC = int(CONFIG.get("COLAB_MAX_PUBLIC_DATA_AGE_SEC", 900))
COLAB_PAPER_FEE_BPS = float(CONFIG.get("COLAB_PAPER_FEE_BPS", 10.0))
COLAB_PAPER_SLIPPAGE_BPS = float(CONFIG.get("COLAB_PAPER_SLIPPAGE_BPS", 20.0))
COLAB_MAX_ORDER_QUOTE_USDT = float(CONFIG.get("COLAB_MAX_ORDER_QUOTE_USDT", 15.0))
COLAB_MIN_BUY_LIQUIDITY_SCORE = float(CONFIG.get("COLAB_MIN_BUY_LIQUIDITY_SCORE", 35.0))
COLAB_MAX_BUY_HAZARD_SCORE = float(CONFIG.get("COLAB_MAX_BUY_HAZARD_SCORE", 72.0))

TIMEFRAME_LIMITS = CONFIG["TIMEFRAME_LIMITS"]
API_BASE_CANDIDATES = CONFIG["API_BASE_CANDIDATES"]
PREFERRED_BASE = CONFIG["PREFERRED_GATE_API_BASE"]
ENABLE_FALLBACK_BASES = bool(CONFIG["ENABLE_FALLBACK_BASES"])
CONFIG_DEFAULT_MAX_PAIRS = int(CONFIG["MAX_PAIRS"])
MAX_PAIRS = CONFIG_DEFAULT_MAX_PAIRS
DEFAULT_PAIR_SCAN_MODE = str(CONFIG.get("DEFAULT_PAIR_SCAN_MODE", "all")).strip().lower()
if DEFAULT_PAIR_SCAN_MODE not in {"auto", "manual", "all"}:
    DEFAULT_PAIR_SCAN_MODE = "manual" if CONFIG_DEFAULT_MAX_PAIRS > 0 else "auto"
DEFAULT_PAIR_SCAN_LIMIT = int(CONFIG.get("DEFAULT_PAIR_SCAN_LIMIT", 6000))
PAIR_SCAN_LIMIT_MAX = int(CONFIG.get("PAIR_SCAN_LIMIT_MAX", max(6000, DEFAULT_PAIR_SCAN_LIMIT, CONFIG_DEFAULT_MAX_PAIRS if CONFIG_DEFAULT_MAX_PAIRS > 0 else 6000)))
SETTINGS_STATE_PATH = os.path.abspath(str(CONFIG.get("SETTINGS_STATE_PATH", "runtime_settings.json")))
MIN_QUOTE_VOLUME_USDT = float(CONFIG["MIN_QUOTE_VOLUME_USDT"])
MIN_BASE_CANDLES = int(CONFIG["MIN_BASE_CANDLES"])
SCAN_INTERVAL_SECONDS = int(CONFIG["SCAN_INTERVAL_SECONDS"])
REQUEST_TIMEOUT = int(CONFIG["REQUEST_TIMEOUT"])
MAX_WORKERS = int(CONFIG["MAX_WORKERS"])
PORT = int(CONFIG["PORT"])
MAX_HTTP_RETRIES = int(CONFIG.get("MAX_HTTP_RETRIES", 4))
PUBLIC_RPS_LIMIT_CANDLES = float(CONFIG.get("PUBLIC_RPS_LIMIT_CANDLES", 16.0))
PUBLIC_RPS_LIMIT_ORDERBOOK = float(CONFIG.get("PUBLIC_RPS_LIMIT_ORDERBOOK", 12.0))
PUBLIC_RPS_LIMIT_MISC = float(CONFIG.get("PUBLIC_RPS_LIMIT_MISC", 4.0))
FILTER_ONLY_TRADABLE = bool(CONFIG.get("FILTER_ONLY_TRADABLE", True))
EXCLUDE_ST_TAG = bool(CONFIG.get("EXCLUDE_ST_TAG", False))
CONSENSUS_TOP_N = int(CONFIG.get("CONSENSUS_TOP_N", 18))
CONSENSUS_MIN_TIMEFRAMES = int(CONFIG.get("CONSENSUS_MIN_TIMEFRAMES", 3))
ENABLE_QUANT_OVERLAY = bool(CONFIG.get("ENABLE_QUANT_OVERLAY", True))
ENABLE_RESILIENCE_OVERLAY = bool(CONFIG.get("ENABLE_RESILIENCE_OVERLAY", True))
QUANT_WINDOW = int(CONFIG.get("QUANT_WINDOW", 64))
QUANT_LOW_FREQ_BINS = int(CONFIG.get("QUANT_LOW_FREQ_BINS", 8))
QUANT_TEMP = float(CONFIG.get("QUANT_TEMP", 6.0))
QUANT_SIGNAL_CUT = float(CONFIG.get("QUANT_SIGNAL_CUT", 60.0))
RESILIENCE_LOOKBACK = int(CONFIG.get("RESILIENCE_LOOKBACK", 120))
RESILIENCE_SIGNAL_CUT = float(CONFIG.get("RESILIENCE_SIGNAL_CUT", 58.0))
FACTOR_TOP_N = int(CONFIG.get("FACTOR_TOP_N", 10))
ENABLE_ORDERBOOK_ANALYSIS = bool(CONFIG.get("ENABLE_ORDERBOOK_ANALYSIS", True))
BOOTSTRAP_SKIP_ORDERBOOK = bool(CONFIG.get("BOOTSTRAP_SKIP_ORDERBOOK", True))
BOOTSTRAP_MAX_PAIRS = int(CONFIG.get("BOOTSTRAP_MAX_PAIRS", 6000))
BOOTSTRAP_TIMEFRAMES = [str(tf) for tf in (CONFIG.get("BOOTSTRAP_TIMEFRAMES") or ["15m", "1h", "4h"]) if str(tf) in TIMEFRAME_LIMITS]
if not BOOTSTRAP_TIMEFRAMES:
    BOOTSTRAP_TIMEFRAMES = [tf for tf in ("15m", "1h", "4h") if tf in TIMEFRAME_LIMITS] or list(TIMEFRAME_LIMITS.keys())[:3]
STARTUP_SCAN_TIMEOUT_SECONDS = int(CONFIG.get("STARTUP_SCAN_TIMEOUT_SECONDS", 240))
CONSENSUS_TIMEFRAME_WEIGHTS = {
    "5m": 0.08,
    "15m": 0.18,
    "1h": 0.30,
    "4h": 0.28,
    "1d": 0.16,
}
BULLISH_CATEGORIES = {"YÜKSELEN", "YÜKSELİŞE HAZIR", "DİPTEN TOPARLANAN"}
BEARISH_CATEGORIES = {"DÜŞÜŞ EĞİLİMİ", "PUMP RİSKLİ", "AVOID"}
CATEGORY_POLARITY = {
    "YÜKSELEN": 1.00,
    "YÜKSELİŞE HAZIR": 0.65,
    "DİPTEN TOPARLANAN": 0.35,
    "NÖTR": 0.00,
    "DÜŞÜŞ EĞİLİMİ": -0.65,
    "PUMP RİSKLİ": -0.35,
    "AVOID": -1.00,
}

LEVERAGED_PAIR_RE = re.compile(
    r"(?:\d+[LS]$|[235]L$|[235]S$|BULL$|BEAR$|HALF$|HEDGE$|MOON$|DOWN$|UP$)",
    re.IGNORECASE,
)
HEADERS = {
    "Accept": "application/json",
    "Content-Type": "application/json",
    "User-Agent": "gateio-colab-scanner/2.1",
}


def _cfg_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


STATE_SNAPSHOT_PATH = os.path.abspath(str(CONFIG.get("STATE_SNAPSHOT_PATH", "scanner_state_snapshot.json")))
ENABLE_STATE_SNAPSHOT = _cfg_bool(CONFIG.get("ENABLE_STATE_SNAPSHOT", True), True)
SUMMARY_PARTIAL_PUBLISH = _cfg_bool(CONFIG.get("SUMMARY_PARTIAL_PUBLISH", True), True)
JOB_HISTORY_LIMIT = max(8, int(CONFIG.get("JOB_HISTORY_LIMIT", 24)))
EVENT_QUEUE_MAXSIZE = max(8, int(CONFIG.get("EVENT_QUEUE_MAXSIZE", 32)))
EVENT_HEARTBEAT_SECONDS = max(5, int(CONFIG.get("EVENT_HEARTBEAT_SECONDS", 15)))
MANUAL_QUEUE_LIMIT = max(1, int(CONFIG.get("MANUAL_QUEUE_LIMIT", 4)))


def now_iso() -> str:
    return pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except Exception:
        return default


def safe_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def clip(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def rank_percentile(series: pd.Series, value: float) -> float:
    s = pd.Series(series).dropna()
    if len(s) < 5:
        return 0.5
    return float((s <= value).mean())


def linreg_slope_pct(series: pd.Series, window: int = 20) -> float:
    s = series.dropna().tail(window)
    if len(s) < 5:
        return 0.0
    y = np.log(s.values.astype(float))
    x = np.arange(len(y), dtype=float)
    slope = np.polyfit(x, y, 1)[0]
    return float(slope * 100.0 * len(y))


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def bollinger_width(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    ma = series.rolling(window).mean()
    sd = series.rolling(window).std(ddof=0)
    upper = ma + num_std * sd
    lower = ma - num_std * sd
    width = (upper - lower) / ma.replace(0, np.nan)
    return width.bfill().fillna(0.0)


def efficiency_ratio(series: pd.Series, window: int = 20) -> float:
    s = pd.Series(series).dropna().tail(window + 1)
    if len(s) < window + 1:
        return 0.5
    direction = abs(float(s.iloc[-1] - s.iloc[0]))
    volatility = float(s.diff().abs().sum())
    if volatility <= 1e-12:
        return 0.5
    return clip(direction / volatility, 0.0, 1.0)



def linreg_r2(series: pd.Series, window: int = 30) -> float:
    s = pd.Series(series).dropna().tail(window)
    if len(s) < 6:
        return 0.0
    y = s.values.astype(float)
    x = np.arange(len(y), dtype=float)
    try:
        coef = np.polyfit(x, y, 1)
        yp = coef[0] * x + coef[1]
        ss_res = float(np.sum((y - yp) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
        return float(max(0.0, min(1.0, 1.0 - ss_res / ss_tot)))
    except Exception:
        return 0.0


def macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, signal_period: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    fast_ema = series.ewm(span=fast, adjust=False).mean()
    slow_ema = series.ewm(span=slow, adjust=False).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    plus_dm = high.diff().clip(lower=0.0)
    minus_dm = (-low.diff()).clip(lower=0.0)
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0.0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0.0)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_s = plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    minus_s = minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * (plus_s / (atr_s + 1e-12))
    minus_di = 100.0 * (minus_s / (atr_s + 1e-12))
    dx = 100.0 * (plus_di - minus_di).abs() / ((plus_di + minus_di) + 1e-12)
    adx_val = dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return plus_di, minus_di, adx_val


def hurst_exponent_from_close(close: pd.Series) -> float:
    x = np.log(pd.to_numeric(close, errors="coerce").astype(float)).replace([np.inf, -np.inf], np.nan).dropna().values
    n = len(x)
    if n < 96:
        return 0.5
    lags = [2, 4, 8, 16, 32] if n >= 192 else [2, 4, 8, 16]
    try:
        variances = []
        for lag in lags:
            diff = x[lag:] - x[:-lag]
            v = np.nanvar(diff)
            variances.append(v if v > 0 else np.nan)
        lx = np.log(np.array(lags, dtype=float))
        ly = np.log(np.array(variances, dtype=float))
        mask = np.isfinite(ly)
        if mask.sum() < 2:
            return 0.5
        slope = float(np.polyfit(lx[mask], ly[mask], 1)[0])
        return clip(0.5 * slope, 0.0, 1.0)
    except Exception:
        return 0.5


def keltner_channels(df: pd.DataFrame, n: int = 20, mult: float = 1.5) -> Tuple[pd.Series, pd.Series, pd.Series]:
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    mid = close.ewm(span=n, adjust=False).mean()
    a = atr(df, 14).ffill().fillna(0.0)
    upper = mid + mult * a
    lower = mid - mult * a
    return upper, mid, lower


def squeeze_flags(df: pd.DataFrame, n: int = 20, k: float = 2.0, kc_mult: float = 1.5, lookback: int = 25) -> Tuple[int, int]:
    if df is None or df.empty or len(df) < max(40, lookback + 5):
        return 0, 0
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    ma = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    bb_u = ma + k * sd
    bb_l = ma - k * sd
    kc_u, _, kc_l = keltner_channels(df, n=n, mult=kc_mult)
    squeeze_on = bool((bb_u.iloc[-1] < kc_u.iloc[-1]) and (bb_l.iloc[-1] > kc_l.iloc[-1]))
    if len(close) < 22:
        return int(squeeze_on), 0
    hi20_prev = pd.to_numeric(df["high"], errors="coerce").astype(float).rolling(20).max().shift(1)
    breakout = bool(close.iloc[-1] > hi20_prev.iloc[-1]) if pd.notna(hi20_prev.iloc[-1]) else False
    momentum = close.pct_change(4).iloc[-1] if len(close) >= 5 else 0.0
    squeeze_release = int((not squeeze_on) and breakout and safe_float(momentum) > 0.0)
    return int(squeeze_on), squeeze_release


def obv_flow(df: pd.DataFrame, window: int = 30) -> float:
    if df is None or df.empty or len(df) < window + 4:
        return 0.0
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    volume_base = pd.to_numeric(df.get("base_volume", pd.Series(index=df.index, dtype=float)), errors="coerce").fillna(0.0)
    direction = np.sign(close.diff().fillna(0.0))
    obv = (direction * volume_base).cumsum()
    delta_obv = float(obv.iloc[-1] - obv.iloc[-window])
    vol_sum = float(volume_base.tail(window).sum()) + 1e-9
    atr_pct = float(atr(df, 14).iloc[-1] / max(close.iloc[-1], 1e-12))
    denom = vol_sum * (atr_pct + 1e-6)
    return float(delta_obv / denom) if math.isfinite(delta_obv) else 0.0


def volume_surprise_robust(df: pd.DataFrame, win: int = 40) -> float:
    if df is None or df.empty or len(df) < win + 6:
        return 0.0
    volume_base = pd.to_numeric(df.get("base_volume", pd.Series(index=df.index, dtype=float)), errors="coerce").fillna(0.0)
    v = np.log(volume_base + 1.0)
    ref = v.iloc[-win-1:-1].dropna()
    if len(ref) < 10:
        return 0.0
    med = float(ref.median())
    mad = float((ref - med).abs().median())
    scale = max(1.4826 * mad, 1e-9)
    return float((v.iloc[-1] - med) / scale)


def amihud_illiq(df: pd.DataFrame, win: int = 60) -> float:
    if df is None or df.empty or len(df) < win + 6:
        return 0.0
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    quote_v = pd.to_numeric(df.get("quote_volume", pd.Series(index=df.index, dtype=float)), errors="coerce").astype(float)
    if quote_v.isna().all() or (quote_v <= 0).all():
        base_v = pd.to_numeric(df.get("base_volume", pd.Series(index=df.index, dtype=float)), errors="coerce").astype(float)
        quote_v = close * base_v
    quote_v = quote_v.replace(0, np.nan)
    log_abs_ret = np.log(close).diff().abs()
    illiq = (log_abs_ret / quote_v).rolling(win).median().iloc[-1]
    return safe_float(illiq, 0.0)


def _nearest_pow2_le(n: int) -> int:
    if n < 2:
        return 1
    return 2 ** int(math.log2(n))


def _fht_hadamard(a: np.ndarray) -> np.ndarray:
    y = a.astype(float).copy()
    n = y.shape[0]
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            jmax = i + h
            for j in range(i, jmax):
                x = y[j]
                y[j] = x + y[j + h]
                y[j + h] = x - y[j + h]
        h *= 2
    return y / math.sqrt(n)


def quantum_metrics(df: pd.DataFrame, win: Optional[int] = None, lowk: Optional[int] = None) -> Dict[str, Any]:
    if not ENABLE_QUANT_OVERLAY:
        return {
            "q_coh": 0.0,
            "q_fs": 0.0,
            "q_prob": 50.0,
            "q_label": "disabled",
            "q_signal": 0,
        }
    win = int(win or QUANT_WINDOW)
    lowk = int(lowk or QUANT_LOW_FREQ_BINS)
    if df is None or df.empty or len(df) < max(32, win + 1):
        return {
            "q_coh": 0.0,
            "q_fs": 0.0,
            "q_prob": 50.0,
            "q_label": "insufficient",
            "q_signal": 0,
        }
    try:
        close = pd.to_numeric(df["close"], errors="coerce").astype(float)
        ret = np.log(close).diff().dropna().values
        if len(ret) < 16:
            raise ValueError("ret_too_short")
        ret = ret[-win:] if len(ret) >= win else ret
        n2 = _nearest_pow2_le(len(ret))
        ret = ret[-n2:]
        vec = ret / (np.linalg.norm(ret) + 1e-12)
        had = _fht_hadamard(vec)
        power = had ** 2
        lowk = int(max(1, min(lowk, len(power))))
        q_coh = float(np.nansum(power[:lowk]) / (np.nansum(power) + 1e-12))
        phi = np.ones_like(vec) / math.sqrt(len(vec))
        q_fs = float(abs(np.dot(vec, phi)))
        mret = float(np.nanmean(ret))
        direction = 1.0 if mret >= 0 else -1.0
        score = 0.60 * q_coh + 0.40 * (q_fs * max(direction, 0.0))
        q_prob = 100.0 * sigmoid(QUANT_TEMP * (score - 0.5))
        if q_prob >= max(QUANT_SIGNAL_CUT, 65.0) and mret > 0:
            label = "coherent-up"
        elif q_prob >= max(QUANT_SIGNAL_CUT, 65.0) and mret <= 0:
            label = "coherent-down-risk"
        elif q_prob < 45.0:
            label = "noisy"
        else:
            label = "mixed"
        return {
            "q_coh": round(q_coh, 4),
            "q_fs": round(q_fs, 4),
            "q_prob": round(q_prob, 2),
            "q_label": label,
            "q_signal": int(q_prob >= QUANT_SIGNAL_CUT and mret > 0),
        }
    except Exception:
        return {
            "q_coh": 0.0,
            "q_fs": 0.0,
            "q_prob": 50.0,
            "q_label": "error",
            "q_signal": 0,
        }


def _logret_align(df_a: pd.DataFrame, df_b: pd.DataFrame, lookback: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if df_a is None or df_a.empty or df_b is None or df_b.empty:
        return None, None
    ra = np.log(pd.to_numeric(df_a["close"], errors="coerce").astype(float)).diff()
    rb = np.log(pd.to_numeric(df_b["close"], errors="coerce").astype(float)).diff()
    joined = pd.concat([ra, rb], axis=1, join="inner").dropna().tail(lookback)
    if joined.empty:
        return None, None
    return joined.iloc[:, 0].values.astype(float), joined.iloc[:, 1].values.astype(float)


def conditional_beta_slope(asset_df: pd.DataFrame, bench_df: pd.DataFrame, lookback: int, mode: str) -> float:
    a, b = _logret_align(asset_df, bench_df, lookback)
    if a is None or b is None:
        return 0.0
    mask = b < 0 if mode == "down" else b > 0
    if mask.sum() < max(10, lookback // 8):
        return 0.0
    bx = b[mask]
    ay = a[mask]
    var = float(np.sum((bx - bx.mean()) ** 2)) + 1e-12
    cov = float(np.sum((bx - bx.mean()) * (ay - ay.mean())))
    return float(cov / var)


def capture_ratios(asset_df: pd.DataFrame, bench_df: pd.DataFrame, lookback: int) -> Tuple[float, float]:
    a, b = _logret_align(asset_df, bench_df, lookback)
    if a is None or b is None:
        return 0.0, 0.0
    up_cap = 0.0
    dn_cap = 0.0
    if np.any(b > 0):
        mu_up_b = float(np.nanmean(b[b > 0]))
        mu_up_a = float(np.nanmean(a[b > 0]))
        if abs(mu_up_b) > 1e-9:
            up_cap = float(mu_up_a / mu_up_b)
    if np.any(b < 0):
        mu_dn_b = float(np.nanmean(b[b < 0]))
        mu_dn_a = float(np.nanmean(a[b < 0]))
        if abs(mu_dn_b) > 1e-9:
            dn_cap = float(abs(mu_dn_a) / abs(mu_dn_b))
    return up_cap, dn_cap


def corr_when_down(asset_df: pd.DataFrame, bench_df: pd.DataFrame, lookback: int) -> float:
    a, b = _logret_align(asset_df, bench_df, lookback)
    if a is None or b is None:
        return 0.0
    mask = b < 0
    if mask.sum() < max(10, lookback // 8):
        return 0.0
    try:
        val = float(np.corrcoef(a[mask], b[mask])[0, 1])
        return val if math.isfinite(val) else 0.0
    except Exception:
        return 0.0


def build_resilience_metrics(pair_df: pd.DataFrame, btc_df: pd.DataFrame, eth_df: pd.DataFrame, lookback: Optional[int] = None) -> Dict[str, Any]:
    if not ENABLE_RESILIENCE_OVERLAY:
        return {
            "beta_down_btc": 0.0,
            "beta_up_btc": 0.0,
            "beta_down_eth": 0.0,
            "beta_up_eth": 0.0,
            "up_capture_btc": 0.0,
            "down_capture_btc": 0.0,
            "up_capture_eth": 0.0,
            "down_capture_eth": 0.0,
            "down_corr_btc": 0.0,
            "down_corr_eth": 0.0,
            "resilience_score": 50.0,
            "resilience_flag": 0,
        }
    lb = int(lookback or RESILIENCE_LOOKBACK)
    lb = max(48, min(lb, len(pair_df) - 3, len(btc_df) - 3, len(eth_df) - 3))
    if lb < 36:
        return {
            "beta_down_btc": 0.0,
            "beta_up_btc": 0.0,
            "beta_down_eth": 0.0,
            "beta_up_eth": 0.0,
            "up_capture_btc": 0.0,
            "down_capture_btc": 0.0,
            "up_capture_eth": 0.0,
            "down_capture_eth": 0.0,
            "down_corr_btc": 0.0,
            "down_corr_eth": 0.0,
            "resilience_score": 50.0,
            "resilience_flag": 0,
        }

    beta_down_btc = conditional_beta_slope(pair_df, btc_df, lb, "down")
    beta_up_btc = conditional_beta_slope(pair_df, btc_df, lb, "up")
    up_capture_btc, down_capture_btc = capture_ratios(pair_df, btc_df, lb)
    down_corr_btc = corr_when_down(pair_df, btc_df, lb)

    beta_down_eth = conditional_beta_slope(pair_df, eth_df, lb, "down")
    beta_up_eth = conditional_beta_slope(pair_df, eth_df, lb, "up")
    up_capture_eth, down_capture_eth = capture_ratios(pair_df, eth_df, lb)
    down_corr_eth = corr_when_down(pair_df, eth_df, lb)

    beta_down_max = max(safe_float(beta_down_btc), safe_float(beta_down_eth))
    beta_up_max = max(safe_float(beta_up_btc), safe_float(beta_up_eth))
    up_capture_max = max(safe_float(up_capture_btc), safe_float(up_capture_eth))
    down_capture_max = max(safe_float(down_capture_btc), safe_float(down_capture_eth))
    down_corr_max = max(safe_float(down_corr_btc), safe_float(down_corr_eth))

    score = clip(
        50.0
        + 18.0 * math.tanh((0.28 - beta_down_max) / 0.16)
        + 12.0 * math.tanh((beta_up_max - 0.20) / 0.22)
        + 18.0 * math.tanh((up_capture_max - 0.35) / 0.22)
        + 14.0 * math.tanh((0.45 - down_capture_max) / 0.22)
        + 12.0 * math.tanh((0.22 - down_corr_max) / 0.18),
        0.0,
        100.0,
    )
    return {
        "beta_down_btc": round(beta_down_btc, 4),
        "beta_up_btc": round(beta_up_btc, 4),
        "beta_down_eth": round(beta_down_eth, 4),
        "beta_up_eth": round(beta_up_eth, 4),
        "up_capture_btc": round(up_capture_btc, 4),
        "down_capture_btc": round(down_capture_btc, 4),
        "up_capture_eth": round(up_capture_eth, 4),
        "down_capture_eth": round(down_capture_eth, 4),
        "down_corr_btc": round(down_corr_btc, 4),
        "down_corr_eth": round(down_corr_eth, 4),
        "resilience_score": round(score, 2),
        "resilience_flag": int(score >= RESILIENCE_SIGNAL_CUT),
    }

def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


RUNTIME_SETTINGS_LOCK = threading.Lock()


def _default_runtime_settings() -> Dict[str, Any]:
    mode = DEFAULT_PAIR_SCAN_MODE if DEFAULT_PAIR_SCAN_MODE in {"auto", "manual", "all"} else ("manual" if CONFIG_DEFAULT_MAX_PAIRS > 0 else "auto")
    limit = DEFAULT_PAIR_SCAN_LIMIT if DEFAULT_PAIR_SCAN_LIMIT > 0 else (CONFIG_DEFAULT_MAX_PAIRS if CONFIG_DEFAULT_MAX_PAIRS > 0 else 180)
    limit = int(max(0, min(limit, PAIR_SCAN_LIMIT_MAX)))
    return {
        "pair_scan_mode": mode,
        "pair_scan_limit": limit,
        "updated_at": None,
    }


def _normalize_runtime_settings(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = _default_runtime_settings()
    if isinstance(payload, dict):
        for key in ("pair_scan_mode", "pair_scan_limit", "updated_at"):
            if key in payload:
                base[key] = payload.get(key)
    mode = str(base.get("pair_scan_mode") or DEFAULT_PAIR_SCAN_MODE or "auto").strip().lower()
    if mode not in {"auto", "manual", "all"}:
        mode = "manual" if CONFIG_DEFAULT_MAX_PAIRS > 0 else "auto"
    limit = int(max(0, min(int(safe_float(base.get("pair_scan_limit"), DEFAULT_PAIR_SCAN_LIMIT or 0)), PAIR_SCAN_LIMIT_MAX)))
    return {
        "pair_scan_mode": mode,
        "pair_scan_limit": limit,
        "updated_at": base.get("updated_at"),
    }


def _read_runtime_settings_file() -> Dict[str, Any]:
    try:
        with open(SETTINGS_STATE_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def get_runtime_settings() -> Dict[str, Any]:
    with RUNTIME_SETTINGS_LOCK:
        return _normalize_runtime_settings(_read_runtime_settings_file())


def save_runtime_settings(pair_scan_mode: Optional[str] = None, pair_scan_limit: Optional[int] = None) -> Dict[str, Any]:
    with RUNTIME_SETTINGS_LOCK:
        current = _normalize_runtime_settings(_read_runtime_settings_file())
        if pair_scan_mode is not None:
            mode = str(pair_scan_mode).strip().lower()
            if mode in {"auto", "manual", "all"}:
                current["pair_scan_mode"] = mode
        if pair_scan_limit is not None:
            current["pair_scan_limit"] = int(max(0, min(int(safe_float(pair_scan_limit, current.get("pair_scan_limit", 0))), PAIR_SCAN_LIMIT_MAX)))
        if current["pair_scan_mode"] == "manual" and current["pair_scan_limit"] <= 0:
            fallback_limit = DEFAULT_PAIR_SCAN_LIMIT if DEFAULT_PAIR_SCAN_LIMIT > 0 else (CONFIG_DEFAULT_MAX_PAIRS if CONFIG_DEFAULT_MAX_PAIRS > 0 else 180)
            current["pair_scan_limit"] = int(max(1, min(fallback_limit, PAIR_SCAN_LIMIT_MAX)))
        current["updated_at"] = now_iso()
        tmp_path = SETTINGS_STATE_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(current, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, SETTINGS_STATE_PATH)
        return current


def _auto_pair_cap(universe_df: pd.DataFrame, profile: str = "full") -> int:
    n = int(len(universe_df))
    if n <= 0:
        return 0
    if str(os.environ.get('ASTROGATE_FORCE_FULL_MARKET_SCAN', '1')).strip().lower() not in {'0', 'false', 'no', 'off'}:
        target = int(safe_float(os.environ.get('ASTROGATE_FULL_MARKET_TARGET_PAIRS'), 6000))
        return min(n, max(1, target))
    tf_count = max(1, len(TIMEFRAME_LIMITS))
    worker_budget = max(84, int(MAX_WORKERS * 12))
    interval_bonus = max(0, int((SCAN_INTERVAL_SECONDS - 180) / 60)) * 14
    orderbook_penalty = 18 if ENABLE_ORDERBOOK_ANALYSIS else 0
    base_budget = worker_budget + interval_bonus + max(0, 5 - tf_count) * 12 - orderbook_penalty + 24
    base_budget = int(max(96, min(base_budget, 420)))
    vols = pd.to_numeric(universe_df.get("quote_volume", pd.Series(index=universe_df.index, dtype=float)), errors="coerce").fillna(0.0)
    if len(vols) >= 20:
        concentration = float(vols.head(min(len(vols), 20)).sum() / max(vols.sum(), 1.0))
        if concentration >= 0.75:
            base_budget = int(max(96, round(base_budget * 0.85)))
        elif concentration <= 0.45:
            base_budget = int(min(420, round(base_budget * 1.18)))
    if profile == "bootstrap":
        return min(n, max(24, min(_effective_bootstrap_pair_limit(), base_budget)))
    return min(n, base_budget) if n > base_budget else n


def resolve_universe_window(
    universe_df: pd.DataFrame,
    profile: str = "full",
    job: Optional[Dict[str, Any]] = None,
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    requested_pairs = int(len(universe_df))
    settings = _normalize_runtime_settings(settings or get_runtime_settings())
    job = job or {}
    mode = str(job.get("pair_scan_mode") or settings.get("pair_scan_mode") or "auto").strip().lower()
    if mode not in {"auto", "manual", "all"}:
        mode = settings.get("pair_scan_mode") or "auto"
    requested_limit = int(safe_float(job.get("pair_scan_limit"), settings.get("pair_scan_limit", 0)))
    requested_limit = int(max(0, min(requested_limit, PAIR_SCAN_LIMIT_MAX)))
    reason = mode
    if mode == "all":
        resolved_limit = requested_pairs
    elif mode == "manual":
        manual_limit = requested_limit if requested_limit > 0 else int(max(1, min(DEFAULT_PAIR_SCAN_LIMIT or 180, PAIR_SCAN_LIMIT_MAX)))
        resolved_limit = min(requested_pairs, manual_limit)
        reason = "manual"
    else:
        resolved_limit = _auto_pair_cap(universe_df, profile=profile)
        reason = "auto"

    if profile == "bootstrap":
        bootstrap_cap = _effective_bootstrap_pair_limit()
        if bootstrap_cap > 0:
            limited = min(resolved_limit or requested_pairs, bootstrap_cap)
            if limited != resolved_limit:
                reason = f"{reason}+bootstrap"
            resolved_limit = limited

    if resolved_limit <= 0 or resolved_limit >= requested_pairs:
        effective_df = universe_df.copy()
        resolved_limit = requested_pairs
    else:
        effective_df = universe_df.head(resolved_limit).copy()

    return {
        "effective_universe_df": effective_df,
        "pair_scan_mode": mode,
        "pair_scan_limit": requested_limit,
        "resolved_pair_limit": int(resolved_limit),
        "pair_limit_reason": reason,
    }


def _pick_numeric_tail(values: List[Any]) -> float:
    candidates: List[float] = []
    for value in values:
        fv = safe_float(value, float("nan"))
        if math.isfinite(fv):
            candidates.append(fv)
    if not candidates:
        return 0.0
    # Base volume is usually the largest magnitude number among trailing fields.
    return float(max(candidates, key=lambda x: abs(x)))


def parse_candles_payload(raw: Any) -> pd.DataFrame:
    if isinstance(raw, dict):
        raw = raw.get("result") or raw.get("data") or raw.get("rows") or raw.get("candles") or []
    rows: List[Dict[str, Any]] = []
    for item in raw or []:
        row: Dict[str, Any] = {}
        if isinstance(item, dict):
            row = {
                "timestamp": item.get("t") or item.get("timestamp") or item.get("time"),
                "quote_volume": item.get("sum") or item.get("quote_volume") or item.get("quoteVolume") or item.get("v"),
                "close": item.get("c") or item.get("close"),
                "high": item.get("h") or item.get("high"),
                "low": item.get("l") or item.get("low"),
                "open": item.get("o") or item.get("open"),
                "base_volume": item.get("amount") or item.get("base_volume") or item.get("baseVolume") or item.get("a"),
            }
        elif isinstance(item, (list, tuple)):
            raw_row = list(item)
            if len(raw_row) < 6:
                continue
            row = {
                "timestamp": raw_row[0],
                "quote_volume": raw_row[1],
                "close": raw_row[2],
                "high": raw_row[3],
                "low": raw_row[4],
                "open": raw_row[5],
                "base_volume": _pick_numeric_tail(raw_row[6:]) if len(raw_row) >= 7 else 0.0,
            }
        else:
            continue
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["timestamp", "quote_volume", "close", "high", "low", "open", "base_volume"])

    df = pd.DataFrame(rows, columns=["timestamp", "quote_volume", "close", "high", "low", "open", "base_volume"])
    for col in ["timestamp", "quote_volume", "close", "high", "low", "open", "base_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ts = pd.to_numeric(df["timestamp"], errors="coerce").astype(float)
    ts = np.where(np.abs(ts) > 100_000_000_000, ts / 1000.0, ts)
    df["timestamp"] = pd.to_datetime(ts, unit="s", utc=True, errors="coerce")

    df = df.dropna(subset=["timestamp", "close", "high", "low", "open"]).sort_values("timestamp").reset_index(drop=True)
    if "quote_volume" in df:
        df["quote_volume"] = df["quote_volume"].fillna(0.0)
    if "base_volume" in df:
        df["base_volume"] = df["base_volume"].fillna(0.0)
    return df


def category_sort_key(row: Dict[str, Any]) -> Tuple[int, float, float]:
    category = str(row.get("category") or "NÖTR")
    priority = {
        "YÜKSELEN": 0,
        "YÜKSELİŞE HAZIR": 1,
        "DİPTEN TOPARLANAN": 2,
        "NÖTR": 3,
        "DÜŞÜŞ EĞİLİMİ": 4,
        "PUMP RİSKLİ": 5,
        "AVOID": 6,
    }
    quality = safe_float(row.get("quality_score"))
    score_map = {
        "YÜKSELEN": 0.65 * quality + 0.35 * safe_float(row.get("signal_score")),
        "YÜKSELİŞE HAZIR": 0.60 * safe_float(row.get("breakout_score")) + 0.40 * quality,
        "DİPTEN TOPARLANAN": 0.60 * safe_float(row.get("bottom_score")) + 0.40 * quality,
        "NÖTR": abs(safe_float(row.get("signal_score"))),
        "DÜŞÜŞ EĞİLİMİ": safe_float(row.get("downtrend_score")),
        "PUMP RİSKLİ": safe_float(row.get("pump_risk")),
        "AVOID": safe_float(row.get("hazard_score")),
    }
    return (
        priority.get(category, 99),
        -score_map.get(category, 0.0),
        -safe_float(row.get("confidence")),
    )


def build_watchlists(rows: List[Dict[str, Any]], top_n: int = 6) -> Dict[str, List[Dict[str, Any]]]:
    spec = [
        ("yukselen", "YÜKSELEN", lambda r: 0.55 * safe_float(r.get("quality_score")) + 0.45 * safe_float(r.get("signal_score"))),
        ("hazir", "YÜKSELİŞE HAZIR", lambda r: 0.55 * safe_float(r.get("breakout_score")) + 0.45 * safe_float(r.get("q_prob"))),
        ("dip", "DİPTEN TOPARLANAN", lambda r: 0.55 * safe_float(r.get("bottom_score")) + 0.45 * safe_float(r.get("resilience_score"))),
        ("dusus", "DÜŞÜŞ EĞİLİMİ", lambda r: 0.60 * safe_float(r.get("downtrend_score")) + 0.40 * safe_float(r.get("hazard_score"))),
    ]
    watchlists: Dict[str, List[Dict[str, Any]]] = {}
    for key, category, score_fn in spec:
        subset = [row for row in rows if str(row.get("category")) == category]
        subset = sorted(
            subset,
            key=lambda r: (
                -score_fn(r),
                -safe_float(r.get("confidence")),
                -safe_float(r.get("liquidity_score")),
            ),
        )[:top_n]
        watchlists[key] = [
            {
                "pair": row.get("pair"),
                "base_name": row.get("base_name"),
                "category": row.get("category"),
                "score": round(score_fn(row), 2),
                "confidence": round(safe_float(row.get("confidence")), 2),
                "trade_url": row.get("trade_url", ""),
            }
            for row in subset
        ]
    return watchlists


class RateLimiter:
    def __init__(self, rate_per_sec: float, burst: Optional[int] = None):
        self.rate_per_sec = max(float(rate_per_sec), 0.1)
        self.capacity = int(burst or max(1, math.ceil(self.rate_per_sec)))
        self.tokens = float(self.capacity)
        self.updated_at = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self.updated_at)
                self.updated_at = now
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_sec)
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait_s = (1.0 - self.tokens) / self.rate_per_sec
            time.sleep(min(max(wait_s, 0.02), 0.50))


def build_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    retry = Retry(
        total=2,
        connect=2,
        read=2,
        status=2,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=max(16, MAX_WORKERS + 8),
        pool_maxsize=max(16, MAX_WORKERS + 8),
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(HEADERS)
    return session


class GateClient:
    def __init__(self, preferred_base: str, fallback_bases: List[str]):
        self.session = build_session()
        self.candle_limiter = RateLimiter(PUBLIC_RPS_LIMIT_CANDLES, burst=max(4, int(PUBLIC_RPS_LIMIT_CANDLES)))
        self.order_limiter = RateLimiter(PUBLIC_RPS_LIMIT_ORDERBOOK, burst=max(4, int(PUBLIC_RPS_LIMIT_ORDERBOOK)))
        self.misc_limiter = RateLimiter(PUBLIC_RPS_LIMIT_MISC, burst=max(2, int(PUBLIC_RPS_LIMIT_MISC)))
        seen: set[str] = set()
        self.base_candidates: List[str] = []
        for base in [preferred_base] + list(fallback_bases or []):
            base = str(base or "").strip()
            if base and base not in seen:
                self.base_candidates.append(base)
                seen.add(base)
        self.base_probe_results: List[Dict[str, Any]] = []
        self.active_base = self._discover_base(preferred_base, fallback_bases)

    def _throttle(self, path: str) -> None:
        if path.startswith("/spot/candlesticks"):
            self.candle_limiter.acquire()
        elif path.startswith("/spot/order_book"):
            self.order_limiter.acquire()
        else:
            self.misc_limiter.acquire()

    def _raw_get(self, base: str, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{base}{path}"
        params = params or {}
        last_error: Optional[Exception] = None
        for attempt in range(1, MAX_HTTP_RETRIES + 1):
            self._throttle(path)
            try:
                response = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
                if response.status_code == 429:
                    retry_after = safe_float(response.headers.get("Retry-After"), 0.0)
                    sleep_s = retry_after if retry_after > 0 else min(0.8 * attempt, 6.0)
                    time.sleep(sleep_s)
                    last_error = RuntimeError(f"429 rate limit on {path}")
                    continue
                if response.status_code >= 500 and attempt < MAX_HTTP_RETRIES:
                    last_error = RuntimeError(f"{response.status_code} on {path}")
                    time.sleep(min(0.7 * attempt, 4.0))
                    continue
                response.raise_for_status()
                return response.json()
            except Exception as exc:
                last_error = exc
                if attempt >= MAX_HTTP_RETRIES:
                    break
                time.sleep(min(0.6 * attempt, 4.0))
        raise RuntimeError(f"GET {path} failed after {MAX_HTTP_RETRIES} deneme: {last_error}")

    def _record_probe(self, base: str, ok: bool, detail: Any) -> None:
        message = str(detail or "").strip()
        self.base_probe_results = [x for x in self.base_probe_results if str(x.get("base")) != str(base)]
        self.base_probe_results.append({
            "base": base,
            "ok": bool(ok),
            "detail": message[:240],
            "checked_at": now_iso(),
        })

    def _discover_base(self, preferred_base: str, fallback_bases: List[str]) -> str:
        candidates = list(self.base_candidates)
        last_error: Optional[Exception] = None
        for base in candidates:
            try:
                payload = self._raw_get(base, "/spot/time", params={})
                if isinstance(payload, dict) and payload:
                    self._record_probe(base, True, "spot/time ok")
                    return base
                last_error = RuntimeError(f"{base} /spot/time boş döndü")
                self._record_probe(base, False, last_error)
            except Exception as exc:
                last_error = exc
                self._record_probe(base, False, exc)
            if not ENABLE_FALLBACK_BASES:
                break
        raise RuntimeError(f"Gate API base URL bulunamadı: {last_error}")

    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        candidates = [self.active_base] + [b for b in self.base_candidates if b != self.active_base]
        last_error: Optional[Exception] = None
        for base in candidates:
            try:
                payload = self._raw_get(base, path, params=params)
                if base != self.active_base:
                    self.active_base = base
                self._record_probe(base, True, f"{path} ok")
                return payload
            except Exception as exc:
                last_error = exc
                self._record_probe(base, False, f"{path}: {exc}")
                if not ENABLE_FALLBACK_BASES:
                    break
        raise RuntimeError(f"GET {path} failed across bases: {last_error}")

    def fetch_tickers(self) -> List[Dict[str, Any]]:
        return self.get("/spot/tickers")

    def fetch_currency_pairs(self) -> List[Dict[str, Any]]:
        return self.get("/spot/currency_pairs")


    def fetch_candles(self, pair: str, interval: str, limit: int) -> pd.DataFrame:
        raw = self.get(
            "/spot/candlesticks",
            params={"currency_pair": pair, "interval": interval, "limit": int(limit)},
        )
        return parse_candles_payload(raw)

    def fetch_order_book(self, pair: str, limit: int = 20) -> Dict[str, Any]:
        return self.get(
            "/spot/order_book",
            params={"currency_pair": pair, "limit": int(limit), "interval": "0"},
        )


def normalize_pair_meta(items: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for item in items or []:
        pair = str(item.get("id") or item.get("currency_pair") or "").upper().strip()
        if not pair:
            continue
        out[pair] = {
            "base_name": str(item.get("base_name") or ""),
            "quote_name": str(item.get("quote_name") or ""),
            "trade_status": str(item.get("trade_status") or "").strip().lower(),
            "pair_type": str(item.get("type") or "normal").strip().lower(),
            "st_tag": int(safe_bool(item.get("st_tag"), False)),
            "delisting_time": int(safe_float(item.get("delisting_time"), 0.0)),
            "trade_url": str(item.get("trade_url") or ""),
            "amount_precision": int(safe_float(item.get("amount_precision"), safe_float(item.get("precision"), 8))),
            "precision": int(safe_float(item.get("precision"), safe_float(item.get("amount_precision"), 8))),
            "min_quote_amount": safe_float(item.get("min_quote_amount"), 0.0),
            "min_base_amount": safe_float(item.get("min_base_amount"), 0.0),
            "sell_start": safe_float(item.get("sell_start"), 0.0),
            "buy_start": safe_float(item.get("buy_start"), 0.0),
        }
    return out


def looks_like_leveraged_ticker(ticker: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> bool:
    meta = meta or {}
    pair = str(ticker.get("currency_pair", ""))
    if not pair.endswith("_USDT"):
        return True
    base = pair.split("_", 1)[0].upper()
    if LEVERAGED_PAIR_RE.search(base):
        return True
    if ticker.get("etf_net_value") not in (None, "", "0", 0, 0.0):
        return True
    if ticker.get("etf_pre_net_value") not in (None, "", "0", 0, 0.0):
        return True
    pair_type = str(meta.get("pair_type") or "").lower()
    if any(token in pair_type for token in ("lever", "etf", "bull", "bear")):
        return True
    return False


def build_universe(tickers: List[Dict[str, Any]], pair_meta: Optional[Dict[str, Dict[str, Any]]] = None) -> pd.DataFrame:
    pair_meta = pair_meta or {}
    rows: List[Dict[str, Any]] = []
    for t in tickers or []:
        pair = str(t.get("currency_pair", "")).upper().strip()
        if not pair.endswith("_USDT"):
            continue
        meta = pair_meta.get(pair, {})
        if looks_like_leveraged_ticker(t, meta):
            continue

        trade_status = str(meta.get("trade_status") or "tradable").lower()
        if FILTER_ONLY_TRADABLE and trade_status != "tradable":
            continue
        if EXCLUDE_ST_TAG and int(meta.get("st_tag", 0)) == 1:
            continue

        base = pair.split("_", 1)[0].upper()
        quote_volume = safe_float(t.get("quote_volume"))
        if quote_volume < MIN_QUOTE_VOLUME_USDT:
            continue

        delisting_time = int(safe_float(meta.get("delisting_time"), 0.0))
        pair_type = str(meta.get("pair_type") or "normal").lower()
        meta_risk_flag = int(bool(meta.get("st_tag")) or delisting_time > 0 or pair_type not in {"", "normal", "spot"})
        row = {
            "pair": pair,
            "base": base,
            "base_name": str(meta.get("base_name") or ""),
            "last": safe_float(t.get("last")),
            "bid": safe_float(t.get("highest_bid")),
            "ask": safe_float(t.get("lowest_ask")),
            "change_24h": safe_float(t.get("change_percentage")),
            "quote_volume": quote_volume,
            "base_volume": safe_float(t.get("base_volume")),
            "high_24h": safe_float(t.get("high_24h")),
            "low_24h": safe_float(t.get("low_24h")),
            "trade_status": trade_status,
            "pair_type": pair_type,
            "st_tag": int(meta.get("st_tag", 0)),
            "delisting_time": delisting_time,
            "meta_risk_flag": meta_risk_flag,
            "trade_url": str(meta.get("trade_url") or ""),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    mid = ((pd.to_numeric(df["bid"], errors="coerce") + pd.to_numeric(df["ask"], errors="coerce")) / 2.0).replace(0, np.nan)
    spread_bps_est = (((pd.to_numeric(df["ask"], errors="coerce") - pd.to_numeric(df["bid"], errors="coerce")) / mid) * 10000.0).replace([np.inf, -np.inf], np.nan).fillna(999.0)
    vol_component = np.log10(pd.to_numeric(df["quote_volume"], errors="coerce").clip(lower=1.0)) * 18.0
    activity_component = pd.to_numeric(df["change_24h"], errors="coerce").abs().clip(lower=0.0, upper=18.0) * 1.8
    spread_component = (100.0 - spread_bps_est.clip(lower=0.0, upper=120.0) * 0.8).clip(lower=0.0, upper=100.0)
    df["spread_bps_est"] = spread_bps_est.round(2)
    df["selection_score"] = (
        vol_component
        + 0.65 * activity_component
        + 0.35 * spread_component
        - pd.to_numeric(df["meta_risk_flag"], errors="coerce").fillna(0.0) * 12.0
    ).round(2)
    df = df.sort_values(["selection_score", "quote_volume", "change_24h"], ascending=[False, False, False]).reset_index(drop=True)
    return df


def parse_order_book_metrics(book: Dict[str, Any], ticker_row: pd.Series) -> Dict[str, float]:
    bids = book.get("bids") or []
    asks = book.get("asks") or []

    def _lvl_notional(levels: List[Any], side: str, mid: float) -> Tuple[float, float]:
        total = 0.0
        near = 0.0
        for raw in levels[:20]:
            try:
                price = safe_float(raw[0])
                amount = safe_float(raw[1])
            except Exception:
                continue
            notional = price * amount
            total += notional
            if mid > 0:
                if side == "bid" and price >= mid * 0.99:
                    near += notional
                elif side == "ask" and price <= mid * 1.01:
                    near += notional
        return total, near

    bid = safe_float(ticker_row.get("bid"))
    ask = safe_float(ticker_row.get("ask"))
    if bids:
        bid = safe_float(bids[0][0], bid)
    if asks:
        ask = safe_float(asks[0][0], ask)
    mid = (bid + ask) / 2 if (bid > 0 and ask > 0) else safe_float(ticker_row.get("last"))
    spread_bps = ((ask - bid) / mid * 10000.0) if (bid > 0 and ask > 0 and mid > 0) else 999.0
    bid_total, bid_near = _lvl_notional(bids, "bid", mid)
    ask_total, ask_near = _lvl_notional(asks, "ask", mid)
    imbalance = 0.0
    if (bid_near + ask_near) > 0:
        imbalance = (bid_near - ask_near) / (bid_near + ask_near)
    depth_total = bid_near + ask_near
    if depth_total <= 0:
        volume_hint = safe_float(ticker_row.get("quote_volume"), safe_float(ticker_row.get("quote_volume_24h"), 0.0))
        depth_total = max(depth_total, volume_hint * 0.0015)
    depth_score = clip(math.log10(max(depth_total, 1.0)) * 18.0, 0.0, 100.0)
    spread_score = clip(100.0 - spread_bps * 1.2, 0.0, 100.0)
    liquidity_score = clip(0.55 * spread_score + 0.45 * depth_score, 0.0, 100.0)
    return {
        "spread_bps": round(spread_bps, 2),
        "depth_near_usdt": round(depth_total, 2),
        "book_imbalance": round(imbalance * 100.0, 2),
        "liquidity_score": round(liquidity_score, 2),
    }


def fit_beta_model(y: pd.Series, btc: pd.Series, eth: pd.Series) -> Dict[str, float]:
    joined = pd.concat([y, btc, eth], axis=1, join="inner").dropna()
    if len(joined) < 30:
        return {
            "alpha_residual": 0.0,
            "independence": 40.0,
            "corr_btc": 0.0,
            "corr_eth": 0.0,
        }
    yy = joined.iloc[:, 0].values.astype(float)
    xb = joined.iloc[:, 1].values.astype(float)
    xe = joined.iloc[:, 2].values.astype(float)
    X = np.column_stack([np.ones(len(joined)), xb, xe])
    beta = np.linalg.lstsq(X, yy, rcond=None)[0]
    resid = yy - (X @ beta)
    resid_series = pd.Series(resid)
    corr_btc = float(np.corrcoef(yy, xb)[0, 1]) if np.std(xb) > 0 and np.std(yy) > 0 else 0.0
    corr_eth = float(np.corrcoef(yy, xe)[0, 1]) if np.std(xe) > 0 and np.std(yy) > 0 else 0.0
    alpha_residual = float(resid_series.tail(8).sum() / (resid_series.std(ddof=0) + 1e-9))
    independence = clip(100.0 * (1.0 - 0.5 * (abs(corr_btc) + abs(corr_eth))), 0.0, 100.0)
    return {
        "alpha_residual": alpha_residual,
        "independence": independence,
        "corr_btc": corr_btc,
        "corr_eth": corr_eth,
    }




def candle_metrics(df: pd.DataFrame) -> Dict[str, float]:
    close = pd.to_numeric(df["close"], errors="coerce").astype(float)
    high = pd.to_numeric(df["high"], errors="coerce").astype(float)
    low = pd.to_numeric(df["low"], errors="coerce").astype(float)
    open_ = pd.to_numeric(df["open"], errors="coerce").astype(float)
    quote_vol = pd.to_numeric(df.get("quote_volume", pd.Series(index=df.index, dtype=float)), errors="coerce").fillna(0.0)
    base_vol = pd.to_numeric(df.get("base_volume", pd.Series(index=df.index, dtype=float)), errors="coerce").fillna(0.0)

    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_mid = close.ewm(span=21, adjust=False).mean()
    ema_slow = close.ewm(span=55, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    ema_200 = close.ewm(span=200, adjust=False).mean()

    rsi14 = rsi(close, 14)
    atr14 = atr(df, 14)
    bb = bollinger_width(close, 20)
    plus_di, minus_di, adx14 = adx(high, low, close, 14)
    _, _, macd_hist_series = macd_hist(close)

    ret_1 = close.pct_change(1)
    ret_4 = close.pct_change(4)
    ret_12 = close.pct_change(12)
    ret_24 = close.pct_change(24)
    range_pct = (high - low) / close.replace(0, np.nan)
    close_pos = (close - low) / (high - low).replace(0, np.nan)
    vol_med = quote_vol.rolling(30).median()
    vol_spike = (quote_vol / vol_med.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    vol_persistence_ratio = float((vol_spike.tail(8) > 1.0).mean()) if len(vol_spike) >= 8 else 0.5

    slope = linreg_slope_pct(close, 20)
    slope_fast = linreg_slope_pct(close, 10)
    slope_slow = linreg_slope_pct(close, 30)
    trend_accel = slope_fast - slope_slow
    eff_ratio = efficiency_ratio(close, 20)

    ema_bias = 0.0
    if float(close.iloc[-1]) > 0:
        ema_bias = ((ema_fast.iloc[-1] - ema_mid.iloc[-1]) / close.iloc[-1]) * 100.0
    price_vs_ema = ((close.iloc[-1] - ema_mid.iloc[-1]) / close.iloc[-1]) * 100.0 if float(close.iloc[-1]) else 0.0
    ema_stack = int(ema_fast.iloc[-1] > ema_mid.iloc[-1] > ema_slow.iloc[-1])
    ema_structure_bull = int(close.iloc[-1] > ema_50.iloc[-1] > ema_200.iloc[-1])

    atr_pct = (atr14 / close.replace(0, np.nan)) * 100.0
    bb_pct = bb * 100.0
    atr_now = float(atr_pct.iloc[-1] if not np.isnan(atr_pct.iloc[-1]) else 0.0)
    bb_now = float(bb_pct.iloc[-1] if not np.isnan(bb_pct.iloc[-1]) else 0.0)
    range_now = float(range_pct.iloc[-1] if not np.isnan(range_pct.iloc[-1]) else 0.0)
    cons_atr = 1.0 - rank_percentile(atr_pct.tail(100), atr_now)
    cons_bb = 1.0 - rank_percentile(bb_pct.tail(100), bb_now)
    cons_rng = 1.0 - rank_percentile(range_pct.tail(100), range_now)
    consolidation_score = clip(100.0 * (0.40 * cons_atr + 0.40 * cons_bb + 0.20 * cons_rng), 0.0, 100.0)
    volatility_regime = clip(100.0 * rank_percentile(atr_pct.tail(120), atr_now), 0.0, 100.0)

    trend_score = 100.0 * (
        0.24 * math.tanh(ema_bias / 1.8)
        + 0.18 * math.tanh(price_vs_ema / 2.0)
        + 0.17 * ((float(rsi14.iloc[-1]) - 50.0) / 50.0)
        + 0.14 * math.tanh(slope / 6.0)
        + 0.10 * math.tanh(trend_accel / 3.5)
        + 0.10 * math.tanh(safe_float(ret_12.iloc[-1]) * 8.0)
        + 0.07 * (2.0 * eff_ratio - 1.0)
    )
    trend_score = clip(trend_score, -100.0, 100.0)

    hh_ratio = float((high.tail(8).diff().fillna(0) > 0).mean()) if len(high) >= 8 else 0.5
    hl_ratio = float((low.tail(8).diff().fillna(0) > 0).mean()) if len(low) >= 8 else 0.5
    close_strength = float(close_pos.tail(6).fillna(0.5).mean()) if len(close_pos) >= 6 else 0.5

    trend_quality = clip(
        100.0 * (
            0.20 * sigmoid((trend_score - 6.0) / 10.0)
            + 0.14 * sigmoid((float(rsi14.iloc[-1]) - 52.0) / 4.0)
            + 0.12 * sigmoid((slope - 0.25) / 1.8)
            + 0.10 * (1.0 if ema_stack else 0.0)
            + 0.08 * hh_ratio
            + 0.08 * hl_ratio
            + 0.08 * eff_ratio
            + 0.06 * sigmoid((vol_persistence_ratio - 0.50) / 0.12)
            + 0.08 * sigmoid((safe_float(adx14.iloc[-1]) - 22.0) / 5.0)
            + 0.06 * (1.0 if ema_structure_bull else 0.0)
        ),
        0.0,
        100.0,
    )

    pump_component = (
        0.26 * sigmoid(max(0.0, safe_float(ret_4.iloc[-1]) * 100.0 - 4.0) / 2.0)
        + 0.20 * sigmoid(max(0.0, safe_float(vol_spike.iloc[-1]) - 2.2))
        + 0.16 * sigmoid(max(0.0, float(rsi14.iloc[-1]) - 78.0) / 4.0)
        + 0.12 * sigmoid(max(0.0, safe_float(range_pct.iloc[-1]) * 100.0 - 5.0) / 2.0)
        + 0.10 * sigmoid(max(0.0, float(ret_12.iloc[-1] if not np.isnan(ret_12.iloc[-1]) else 0.0) * 100.0 - 8.0) / 2.5)
        + 0.08 * sigmoid(max(0.0, price_vs_ema - 4.0) / 1.8)
        + 0.08 * sigmoid((volatility_regime - 76.0) / 6.0)
    )
    pump_risk = clip(100.0 * pump_component, 0.0, 100.0)

    recent_low = float(close.tail(60).min())
    recent_high = float(close.tail(60).max())
    prev_20_high = float(close.iloc[-21:-1].max()) if len(close) >= 21 else float(close.tail(20).max())
    prev_20_low = float(close.iloc[-21:-1].min()) if len(close) >= 21 else float(close.tail(20).min())
    dist_from_low_pct = ((float(close.iloc[-1]) / recent_low) - 1.0) * 100.0 if recent_low > 0 else 0.0
    drawdown_from_high_pct = ((recent_high / float(close.iloc[-1])) - 1.0) * 100.0 if float(close.iloc[-1]) > 0 else 0.0
    headroom_to_20_high_pct = ((prev_20_high / float(close.iloc[-1])) - 1.0) * 100.0 if float(close.iloc[-1]) > 0 else 0.0
    support_gap_to_20_low_pct = ((float(close.iloc[-1]) / prev_20_low) - 1.0) * 100.0 if prev_20_low > 0 else 0.0
    min_rsi20 = float(rsi14.tail(20).min())
    rsi_recovery = float(rsi14.iloc[-1]) - min_rsi20
    breakout_trigger = int(float(close.iloc[-1]) >= prev_20_high * 0.998) if prev_20_high > 0 else 0

    ret_1_pct = safe_float(ret_1.iloc[-1]) * 100.0
    ret_4_pct = safe_float(ret_4.iloc[-1]) * 100.0
    ret_12_pct = safe_float(ret_12.iloc[-1]) * 100.0
    ret_24_pct = safe_float(ret_24.iloc[-1]) * 100.0

    bottom_component = (
        0.22 * sigmoid((12.0 - dist_from_low_pct) / 3.0)
        + 0.17 * sigmoid((drawdown_from_high_pct - 18.0) / 6.0)
        + 0.14 * sigmoid((45.0 - min_rsi20) / 4.0)
        + 0.18 * sigmoid((rsi_recovery - 8.0) / 3.0)
        + 0.10 * sigmoid((ret_4_pct - 0.8) / 1.2)
        + 0.08 * sigmoid((price_vs_ema + 1.0) / 1.5)
        + 0.06 * sigmoid((close_strength - 0.58) / 0.08)
        + 0.05 * sigmoid((vol_persistence_ratio - 0.40) / 0.14)
    )
    bottom_score = clip(100.0 * bottom_component, 0.0, 100.0)

    reversal_component = (
        0.20 * sigmoid((rsi_recovery - 7.0) / 2.8)
        + 0.18 * sigmoid((price_vs_ema + 0.4) / 1.0)
        + 0.15 * sigmoid((ret_4_pct - 0.6) / 1.0)
        + 0.12 * sigmoid((close_strength - 0.58) / 0.08)
        + 0.12 * sigmoid((drawdown_from_high_pct - 10.0) / 4.0)
        + 0.10 * sigmoid((safe_float(vol_spike.iloc[-1]) - 1.05) / 0.4)
        + 0.07 * sigmoid((float(rsi14.iloc[-1]) - 42.0) / 4.0)
        + 0.06 * sigmoid((vol_persistence_ratio - 0.45) / 0.14)
    )
    reversal_score = clip(100.0 * reversal_component, 0.0, 100.0)

    exhaustion_component = (
        0.24 * sigmoid((max(0.0, ret_4_pct) - 3.2) / 1.2)
        + 0.20 * sigmoid((max(0.0, price_vs_ema) - 3.0) / 1.2)
        + 0.18 * sigmoid((max(0.0, float(rsi14.iloc[-1]) - 74.0)) / 3.5)
        + 0.16 * sigmoid((max(0.0, safe_float(vol_spike.iloc[-1]) - 1.8)) / 0.5)
        + 0.12 * sigmoid((max(0.0, close_strength - 0.82)) / 0.05)
        + 0.10 * sigmoid((volatility_regime - 72.0) / 6.0)
    )
    exhaustion_score = clip(100.0 * exhaustion_component, 0.0, 100.0)

    downtrend_component = (
        0.26 * sigmoid(((-trend_score) - 18.0) / 8.0)
        + 0.16 * sigmoid(((-price_vs_ema) - 0.4) / 0.7)
        + 0.15 * sigmoid((45.0 - float(rsi14.iloc[-1])) / 5.0)
        + 0.12 * sigmoid(((-ret_12_pct) - 3.0) / 2.0)
        + 0.10 * sigmoid((drawdown_from_high_pct - 12.0) / 4.0)
        + 0.08 * (1.0 - sigmoid((rsi_recovery - 6.0) / 3.0))
        + 0.07 * (1.0 - close_strength)
        + 0.06 * sigmoid((volatility_regime - 68.0) / 7.0)
    )
    downtrend_score = clip(100.0 * downtrend_component, 0.0, 100.0)

    adx_now = safe_float(adx14.iloc[-1])
    plus_di_now = safe_float(plus_di.iloc[-1])
    minus_di_now = safe_float(minus_di.iloc[-1])
    macd_hist_now = safe_float(macd_hist_series.iloc[-1])
    macd_hist_prev = safe_float(macd_hist_series.iloc[-2]) if len(macd_hist_series) >= 2 else 0.0
    macd_cross_up = int(macd_hist_now > 0 and macd_hist_prev <= 0)

    hurst = hurst_exponent_from_close(close)
    trend_r2 = linreg_r2(np.log(close.replace(0, np.nan)), 30)
    squeeze_on, squeeze_release_up = squeeze_flags(df, n=20, k=2.0, kc_mult=1.5, lookback=25)
    volume_surprise_z = volume_surprise_robust(df, 40)
    volume_surprise_score = clip(50.0 + 18.0 * volume_surprise_z, 0.0, 100.0)
    obv_flow_raw = obv_flow(df, 30)
    obv_flow_score = clip(50.0 + 22.0 * math.tanh(obv_flow_raw * 6.0), 0.0, 100.0)
    illiq_raw = amihud_illiq(df, 60)
    illiq_hist = (np.log(close).diff().abs() / quote_vol.replace(0, np.nan)).rolling(60).median().replace([np.inf, -np.inf], np.nan).dropna().tail(120)
    illiq_val_log = math.log1p(max(0.0, illiq_raw))
    illiq_score = clip(100.0 * (1.0 - rank_percentile(np.log1p(illiq_hist.clip(lower=0.0)), illiq_val_log)), 0.0, 100.0) if len(illiq_hist) >= 8 else 50.0

    adx_score = clip((adx_now / 36.0) * 100.0, 0.0, 100.0)
    hurst_score = clip(100.0 * sigmoid((hurst - 0.55) / 0.08), 0.0, 100.0)
    trend_r2_score = clip(100.0 * trend_r2, 0.0, 100.0)
    local_resilience_score = clip(
        0.22 * adx_score
        + 0.16 * hurst_score
        + 0.14 * trend_r2_score
        + 0.14 * obv_flow_score
        + 0.12 * volume_surprise_score
        + 0.10 * (100.0 if squeeze_release_up else (62.0 if squeeze_on else 45.0))
        + 0.08 * illiq_score
        + 0.04 * trend_quality,
        0.0,
        100.0,
    )

    bar_range = (high - low).replace(0, np.nan)
    candle_top = pd.concat([open_, close], axis=1).max(axis=1)
    candle_bottom = pd.concat([open_, close], axis=1).min(axis=1)
    body_ratio = ((close - open_).abs() / bar_range).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=1.0).fillna(0.0)
    upper_wick = ((high - candle_top) / bar_range).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=1.0).fillna(0.0)
    lower_wick = ((candle_bottom - low) / bar_range).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=1.0).fillna(0.0)
    up_close_ratio = float((close.diff().tail(10) > 0).mean()) if len(close) >= 10 else 0.5
    lower_absorb_ratio = float((lower_wick.tail(8) > upper_wick.tail(8)).mean()) if len(lower_wick) >= 8 else 0.5
    body_efficiency = float(body_ratio.tail(8).mean()) if len(body_ratio) >= 8 else 0.5

    absorption_score = clip(
        100.0 * (
            0.28 * sigmoid((lower_absorb_ratio - 0.55) / 0.08)
            + 0.22 * sigmoid((close_strength - 0.58) / 0.08)
            + 0.18 * sigmoid((up_close_ratio - 0.55) / 0.10)
            + 0.16 * sigmoid((body_efficiency - 0.45) / 0.10)
            + 0.16 * sigmoid((obv_flow_score - 54.0) / 8.0)
        ),
        0.0,
        100.0,
    )
    stealth_accum_core = clip(
        100.0 * (
            0.20 * sigmoid((close_strength - 0.56) / 0.08)
            + 0.16 * sigmoid((hl_ratio - 0.56) / 0.10)
            + 0.15 * sigmoid((eff_ratio - 0.54) / 0.08)
            + 0.13 * sigmoid((vol_persistence_ratio - 0.48) / 0.12)
            + 0.12 * sigmoid((lower_absorb_ratio - 0.55) / 0.10)
            + 0.10 * sigmoid((consolidation_score - 52.0) / 8.0)
            + 0.08 * sigmoid((obv_flow_score - 54.0) / 8.0)
            + 0.06 * sigmoid((local_resilience_score - 54.0) / 8.0)
        )
        - 12.0 * sigmoid((pump_risk - 72.0) / 5.0)
        - 8.0 * sigmoid((exhaustion_score - 70.0) / 5.0),
        0.0,
        100.0,
    )

    metrics = {
        "last_close": round(float(close.iloc[-1]), 10),
        "ret_1_pct": round(ret_1_pct, 3),
        "ret_4_pct": round(ret_4_pct, 3),
        "ret_12_pct": round(ret_12_pct, 3),
        "ret_24_pct": round(ret_24_pct, 3),
        "rsi14": round(float(rsi14.iloc[-1]), 2),
        "rsi_recovery": round(rsi_recovery, 3),
        "atr_pct": round(atr_now, 3),
        "bb_width_pct": round(bb_now, 3),
        "ema_bias_pct": round(ema_bias, 3),
        "price_vs_ema_pct": round(price_vs_ema, 3),
        "ema_stack_bullish": ema_stack,
        "ema_structure_bull": ema_structure_bull,
        "slope_pct": round(slope, 3),
        "trend_accel_pct": round(trend_accel, 3),
        "volume_spike": round(float(vol_spike.iloc[-1]) if not np.isnan(vol_spike.iloc[-1]) else 1.0, 3),
        "volume_persistence": round(vol_persistence_ratio * 100.0, 2),
        "range_pct": round(float(range_pct.iloc[-1]) * 100.0, 3),
        "close_strength": round(close_strength * 100.0, 2),
        "trend_efficiency": round(eff_ratio * 100.0, 2),
        "volatility_regime": round(volatility_regime, 2),
        "consolidation_score": round(consolidation_score, 2),
        "trend_score": round(trend_score, 2),
        "trend_quality": round(trend_quality, 2),
        "pump_risk": round(pump_risk, 2),
        "exhaustion_score": round(exhaustion_score, 2),
        "dist_from_low_pct": round(dist_from_low_pct, 2),
        "drawdown_from_high_pct": round(drawdown_from_high_pct, 2),
        "headroom_to_20_high_pct": round(headroom_to_20_high_pct, 2),
        "support_gap_to_20_low_pct": round(support_gap_to_20_low_pct, 2),
        "prev_20_high": round(prev_20_high, 10),
        "prev_20_low": round(prev_20_low, 10),
        "recent_low_60": round(recent_low, 10),
        "recent_high_60": round(recent_high, 10),
        "bottom_score": round(bottom_score, 2),
        "reversal_score": round(reversal_score, 2),
        "downtrend_score": round(downtrend_score, 2),
        "breakout_trigger": breakout_trigger,
        "adx14": round(adx_now, 2),
        "plus_di": round(plus_di_now, 2),
        "minus_di": round(minus_di_now, 2),
        "macd_hist": round(macd_hist_now, 6),
        "macd_cross_up": macd_cross_up,
        "hurst": round(hurst, 4),
        "trend_r2": round(trend_r2, 4),
        "squeeze_on": int(squeeze_on),
        "squeeze_release_up": int(squeeze_release_up),
        "volume_surprise_z": round(volume_surprise_z, 3),
        "volume_surprise_score": round(volume_surprise_score, 2),
        "obv_flow_raw": round(obv_flow_raw, 4),
        "obv_flow_score": round(obv_flow_score, 2),
        "illiq_raw": round(illiq_raw, 8),
        "illiq_score": round(illiq_score, 2),
        "local_resilience_score": round(local_resilience_score, 2),
        "absorption_score": round(absorption_score, 2),
        "stealth_accum_core": round(stealth_accum_core, 2),
        "avg_base_volume_20": round(float(base_vol.tail(20).mean()), 4),
    }
    return metrics


def _fmt_pct(x: float) -> str:
    return f"%{round(float(x), 2)}"


def build_trade_plan(m: Dict[str, float]) -> Dict[str, Any]:
    last_close = max(0.0, safe_float(m.get("last_close"), 0.0))
    atr_pct = clip(max(0.35, safe_float(m.get("atr_pct"), 1.0)), 0.35, 8.0)
    confidence = clip(safe_float(m.get("confidence"), 50.0), 0.0, 100.0)
    hazard = clip(safe_float(m.get("hazard_score"), 50.0), 0.0, 100.0)
    liquidity = clip(safe_float(m.get("liquidity_score"), 50.0), 0.0, 100.0)
    q_prob = clip(safe_float(m.get("q_prob"), 50.0), 0.0, 100.0)
    resilience = clip(safe_float(m.get("resilience_score"), 50.0), 0.0, 100.0)
    followthrough = clip(safe_float(m.get("followthrough_score"), 50.0), 0.0, 100.0)
    durability = clip(safe_float(m.get("durability_score"), 50.0), 0.0, 100.0)
    fragility = clip(safe_float(m.get("fragility_score"), 50.0), 0.0, 100.0)
    category = str(m.get("category") or "NÖTR")
    breakout_score = clip(safe_float(m.get("breakout_score"), 50.0), 0.0, 100.0)
    bottom_score = clip(safe_float(m.get("bottom_score"), 50.0), 0.0, 100.0)
    prev_20_high = max(0.0, safe_float(m.get("prev_20_high"), 0.0))
    prev_20_low = max(0.0, safe_float(m.get("prev_20_low"), 0.0))
    breakout_trigger = int(m.get("breakout_trigger", 0))

    side = "İZLE"
    setup = "Teyit bekle"
    stop_pct = max(0.9, atr_pct * 0.95)
    tp1_pct = max(1.6, atr_pct * 1.35)
    tp2_pct = max(2.8, atr_pct * 2.20)
    entry_low = last_close * (1.0 - min(1.2, atr_pct * 0.35) / 100.0) if last_close > 0 else 0.0
    entry_high = last_close * (1.0 + min(1.0, atr_pct * 0.25) / 100.0) if last_close > 0 else 0.0

    if category in {"YÜKSELEN", "YÜKSELİŞE HAZIR", "DİPTEN TOPARLANAN"}:
        side = "UZUN"
        if category == "YÜKSELİŞE HAZIR" or breakout_trigger or breakout_score >= 68.0:
            setup = "Breakout-retest"
            anchor = prev_20_high if prev_20_high > 0 else last_close
            entry_low = anchor * 0.996 if anchor > 0 else last_close
            entry_high = max(last_close, anchor * 1.004) if anchor > 0 else last_close
            stop_pct = max(1.0, atr_pct * 0.95)
            tp1_pct = max(1.9, atr_pct * 1.55)
            tp2_pct = max(3.2, atr_pct * 2.50)
        elif category == "DİPTEN TOPARLANAN":
            setup = "Reclaim / dipten dönüş"
            entry_low = last_close * (1.0 - min(2.2, atr_pct * 0.90) / 100.0)
            entry_high = last_close * (1.0 + min(0.6, atr_pct * 0.18) / 100.0)
            stop_pct = max(1.2, atr_pct * 1.15)
            tp1_pct = max(1.8, atr_pct * 1.60)
            tp2_pct = max(3.0, atr_pct * 2.55)
        else:
            setup = "Trend pullback"
            entry_low = last_close * (1.0 - min(2.0, atr_pct * 0.75) / 100.0)
            entry_high = last_close * (1.0 - min(0.4, atr_pct * 0.12) / 100.0)
            stop_pct = max(0.9, atr_pct * 1.00)
            tp1_pct = max(1.7, atr_pct * 1.45)
            tp2_pct = max(3.0, atr_pct * 2.40)
    elif category in {"DÜŞÜŞ EĞİLİMİ", "PUMP RİSKLİ", "AVOID"}:
        side = "RİSKTEN KAÇ"
        if category == "PUMP RİSKLİ":
            setup = "Parabolik genişleme sonrası soğuma"
        elif category == "AVOID":
            setup = "Likidite/hazard filtresi"
        else:
            setup = "Zayıf yapı"
        entry_low = last_close * (1.0 - min(0.8, atr_pct * 0.20) / 100.0) if last_close > 0 else 0.0
        entry_high = last_close * (1.0 + min(1.2, atr_pct * 0.45) / 100.0) if last_close > 0 else 0.0
        stop_pct = max(1.0, atr_pct * 0.90)
        tp1_pct = max(1.4, atr_pct * 1.20)
        tp2_pct = max(2.4, atr_pct * 2.00)
    elif bottom_score >= 58.0 and prev_20_low > 0:
        setup = "Taban teyidi izle"
        entry_low = prev_20_low * 1.002
        entry_high = last_close * 1.004 if last_close > 0 else prev_20_low * 1.01

    if hazard >= 66.0:
        stop_pct *= 1.10
    if liquidity < 35.0:
        stop_pct *= 1.05
    if resilience < 42.0 or q_prob < 45.0:
        stop_pct *= 1.08
    elif side == "UZUN" and resilience >= 65.0 and q_prob >= 60.0:
        tp1_pct *= 1.05
        tp2_pct *= 1.08
    if fragility >= 68.0:
        stop_pct *= 1.12
        tp1_pct *= 0.96
        tp2_pct *= 0.94
    if side == "UZUN" and followthrough >= 64.0 and durability >= 62.0:
        tp1_pct *= 1.06
        tp2_pct *= 1.10
    elif side == "UZUN" and (followthrough < 54.0 or durability < 50.0):
        tp1_pct *= 0.95
        tp2_pct *= 0.92

    entry_low = max(0.0, min(entry_low, entry_high if entry_high > 0 else entry_low))
    entry_high = max(entry_low, entry_high)
    rr1 = round(tp1_pct / max(stop_pct, 0.01), 2)
    rr2 = round(tp2_pct / max(stop_pct, 0.01), 2)
    tier = (
        "A" if confidence >= 72.0 and hazard <= 55.0 and liquidity >= 58.0 and resilience >= 58.0 and q_prob >= 58.0 and followthrough >= 62.0 and durability >= 58.0 else
        "B" if confidence >= 60.0 and hazard <= 65.0 and liquidity >= 42.0 and resilience >= 48.0 and followthrough >= 54.0 else
        "C"
    )
    entry_low_pct = ((entry_low / last_close) - 1.0) * 100.0 if last_close > 0 else 0.0
    entry_high_pct = ((entry_high / last_close) - 1.0) * 100.0 if last_close > 0 else 0.0
    if side == "UZUN":
        brief = f"{setup}; giriş {_fmt_pct(entry_low_pct)}..{_fmt_pct(entry_high_pct)}; SL {_fmt_pct(stop_pct)}; TP1 {_fmt_pct(tp1_pct)}; RR {rr1}; Q {round(q_prob,1)} / R {round(resilience,1)} / FT {round(followthrough,1)} / D {round(durability,1)}"
    elif side == "RİSKTEN KAÇ":
        brief = f"{setup}; yeni girişte temkinli kal; risk penceresi {_fmt_pct(stop_pct)}; olası soğuma {_fmt_pct(tp1_pct)}; Q {round(q_prob,1)} / R {round(resilience,1)} / F {round(fragility,1)}"
    else:
        brief = f"{setup}; teyit gelirse giriş {_fmt_pct(entry_low_pct)}..{_fmt_pct(entry_high_pct)}; SL {_fmt_pct(stop_pct)}; Q {round(q_prob,1)} / R {round(resilience,1)} / FT {round(followthrough,1)}"
    return {
        "plan_side": side,
        "plan_setup": setup,
        "entry_price_low": round(entry_low, 10),
        "entry_price_high": round(entry_high, 10),
        "entry_window_low_pct": round(entry_low_pct, 2),
        "entry_window_high_pct": round(entry_high_pct, 2),
        "stop_pct": round(stop_pct, 2),
        "target_1_pct": round(tp1_pct, 2),
        "target_2_pct": round(tp2_pct, 2),
        "rr_1": rr1,
        "rr_2": rr2,
        "plan_tier": tier,
        "playbook_brief": brief,
    }


def build_reason_text(category: str, m: Dict[str, float]) -> str:
    reasons: List[str] = []
    if m["liquidity_score"] >= 70:
        reasons.append("spread dar ve yakın derinlik güçlü")
    if m["independence"] >= 65:
        reasons.append("BTC/ETH etkisinden görece bağımsız")
    if m["trend_quality"] >= 68:
        reasons.append("trend kalitesi yüksek")
    if m.get("trend_efficiency", 50.0) >= 62:
        reasons.append("hareket verimli ve tek yönlü")
    if m.get("volume_persistence", 50.0) >= 58:
        reasons.append("hacim desteği barlar arasında korunuyor")
    if m["reversal_score"] >= 66:
        reasons.append("reversal / reclaim sinyali kuvvetleniyor")
    if m.get("resilience_score", 50.0) >= 64:
        reasons.append("benchmark düşüşlerine karşı dayanıklılık yüksek")
    elif m.get("resilience_score", 50.0) <= 38:
        reasons.append("benchmark satışlarında kırılganlık artıyor")
    if m.get("q_prob", 50.0) >= 64:
        reasons.append("çoklu frekans akışı yukarı yönü destekliyor")
    elif m.get("q_prob", 50.0) <= 40:
        reasons.append("akış gürültülü, yön teyidi zayıf")
    if m.get("followthrough_score", 50.0) >= 64:
        reasons.append("kırılım sonrası devam etme olasılığı yüksek")
    elif m.get("followthrough_score", 50.0) <= 42:
        reasons.append("sinyalin devamlılığı zayıf")
    if m.get("durability_score", 50.0) >= 64:
        reasons.append("hareketin dayanıklılığı güçlü")
    elif m.get("durability_score", 50.0) <= 42:
        reasons.append("trend yapısı kırılgan")
    if m.get("stealth_accum_score", 50.0) >= 60:
        reasons.append("sessiz birikim / absorption izi var")
    if m.get("fragility_score", 50.0) >= 70:
        reasons.append("fragility yüksek, takip zayıflayabilir")
    if m.get("adx14", 0.0) >= 24:
        reasons.append("ADX trend kuvvetini teyit ediyor")
    if int(m.get("squeeze_release_up", 0)) == 1:
        reasons.append("sıkışma çözülmesi yukarı yönde")
    elif int(m.get("squeeze_on", 0)) == 1:
        reasons.append("volatilite sıkışıyor, kırılım yakın olabilir")
    if m.get("obv_flow_score", 50.0) >= 60:
        reasons.append("OBV akışı birikimi destekliyor")
    if m.get("illiq_score", 50.0) < 35.0:
        reasons.append("Amihud illiquidity yüksek")
    if int(m.get("st_tag", 0)) == 1:
        reasons.append("ST risk bayrağı açık")
    elif int(m.get("meta_risk_flag", 0)) == 1:
        reasons.append("pair metadata risk işareti var")
    if m.get("breakout_trigger", 0):
        reasons.append("kısa vadeli direnç üstü test ediliyor")
    if m["bottom_score"] >= 65:
        reasons.append("dip bölgesinden toparlanma izi var")
    if m["downtrend_score"] >= 65:
        reasons.append("EMA yapısı ve momentum aşağı eğimli")
    if m["pump_risk"] >= 72 or m["exhaustion_score"] >= 74:
        reasons.append("ani hacim/fiyat genişlemesi ve yorulma riski yüksek")
    if m.get("volatility_regime", 50.0) >= 78:
        reasons.append("volatilite rejimi yüksek")

    if category == "YÜKSELEN":
        reasons.append("trend, quality, resilience ve quant skorları hizalanıyor")
    elif category == "YÜKSELİŞE HAZIR":
        reasons.append("sıkışma + breakout + factor teyidi ile yukarı çözülme potansiyeli var")
    elif category == "DİPTEN TOPARLANAN":
        reasons.append("lokal dipten reclaim denemesi yapıyor")
    elif category == "DÜŞÜŞ EĞİLİMİ":
        reasons.append("zayıf momentum ve baskın satış eğilimi var")
    elif category == "PUMP RİSKLİ":
        reasons.append("kısa vadede sürdürülebilirlik riski yükseldi")
    elif category == "AVOID":
        reasons.append("hazard yüksek veya likidite/factor kalitesi yetersiz")
    elif category == "NÖTR":
        reasons.append("yön teyidi zayıf, izleme modunda")
    return "; ".join(reasons[:6]) if reasons else "görünüm karışık"


def build_signal_overlays(
    m: Dict[str, Any],
    breakout_score: Optional[float] = None,
    hazard_score: Optional[float] = None,
    alpha_score: Optional[float] = None,
) -> Dict[str, float]:
    breakout = clip(safe_float(breakout_score, m.get("breakout_score", 50.0)), 0.0, 100.0)
    hazard = clip(safe_float(hazard_score, m.get("hazard_score", 50.0)), 0.0, 100.0)
    alpha_scaled = clip(50.0 + 0.5 * safe_float(alpha_score, m.get("alpha_score", 0.0)), 0.0, 100.0)
    trend_quality = clip(safe_float(m.get("trend_quality"), 50.0), 0.0, 100.0)
    trend_eff = clip(safe_float(m.get("trend_efficiency"), 50.0), 0.0, 100.0)
    vol_persist = clip(safe_float(m.get("volume_persistence"), 50.0), 0.0, 100.0)
    vol_surprise = clip(safe_float(m.get("volume_surprise_score"), 50.0), 0.0, 100.0)
    q_prob = clip(safe_float(m.get("q_prob"), 50.0), 0.0, 100.0)
    resilience = clip(safe_float(m.get("resilience_score"), 50.0), 0.0, 100.0)
    local_resilience = clip(safe_float(m.get("local_resilience_score"), 50.0), 0.0, 100.0)
    liquidity = clip(safe_float(m.get("liquidity_score"), 50.0), 0.0, 100.0)
    obv = clip(safe_float(m.get("obv_flow_score"), 50.0), 0.0, 100.0)
    adx_score = clip(safe_float(m.get("adx14"), 0.0) * (100.0 / 36.0), 0.0, 100.0)
    absorption = clip(safe_float(m.get("absorption_score"), 50.0), 0.0, 100.0)
    stealth_core = clip(safe_float(m.get("stealth_accum_core"), 50.0), 0.0, 100.0)
    downtrend = clip(safe_float(m.get("downtrend_score"), 50.0), 0.0, 100.0)
    bottom = clip(safe_float(m.get("bottom_score"), 50.0), 0.0, 100.0)
    reversal = clip(safe_float(m.get("reversal_score"), 50.0), 0.0, 100.0)
    pump = clip(safe_float(m.get("pump_risk"), 50.0), 0.0, 100.0)
    exhaustion = clip(safe_float(m.get("exhaustion_score"), 50.0), 0.0, 100.0)
    volatility_regime = clip(safe_float(m.get("volatility_regime"), 50.0), 0.0, 100.0)
    price_vs_ema = safe_float(m.get("price_vs_ema_pct"), 0.0)
    drawdown = clip(safe_float(m.get("drawdown_from_high_pct"), 0.0), 0.0, 100.0)
    squeeze_bonus = 100.0 if int(m.get("squeeze_release_up", 0)) == 1 else (62.0 if int(m.get("squeeze_on", 0)) == 1 else 45.0)
    breakout_bonus = 100.0 if int(m.get("breakout_trigger", 0)) == 1 else 42.0
    long_bias = clip(50.0 + 0.5 * safe_float(m.get("trend_score"), 0.0), 0.0, 100.0)
    short_bias = clip(50.0 - 0.5 * safe_float(m.get("trend_score"), 0.0), 0.0, 100.0)

    stealth_accum_score = clip(
        0.18 * stealth_core
        + 0.15 * absorption
        + 0.12 * obv
        + 0.10 * vol_persist
        + 0.10 * trend_eff
        + 0.09 * liquidity
        + 0.08 * local_resilience
        + 0.08 * q_prob
        + 0.05 * alpha_scaled
        + 0.05 * breakout
        + 0.05 * breakout_bonus
        - 0.10 * pump
        - 0.08 * exhaustion,
        0.0,
        100.0,
    )
    followthrough_score = clip(
        0.18 * long_bias
        + 0.14 * trend_quality
        + 0.12 * trend_eff
        + 0.11 * vol_persist
        + 0.10 * local_resilience
        + 0.10 * resilience
        + 0.08 * obv
        + 0.07 * adx_score
        + 0.05 * breakout
        + 0.05 * squeeze_bonus
        + 0.04 * absorption
        + 0.04 * alpha_scaled
        - 0.10 * pump
        - 0.09 * exhaustion
        - 0.08 * hazard
        - 0.05 * max(0.0, price_vs_ema - 5.0) * 10.0,
        0.0,
        100.0,
    )
    durability_score = clip(
        0.18 * resilience
        + 0.14 * local_resilience
        + 0.14 * trend_quality
        + 0.12 * trend_eff
        + 0.10 * liquidity
        + 0.08 * obv
        + 0.07 * vol_persist
        + 0.06 * q_prob
        + 0.05 * adx_score
        + 0.06 * absorption
        + 0.05 * breakout
        - 0.10 * pump
        - 0.09 * exhaustion
        - 0.08 * max(0.0, volatility_regime - 75.0)
        - 0.08 * max(0.0, drawdown - 18.0),
        0.0,
        100.0,
    )
    bear_pressure_score = clip(
        0.20 * short_bias
        + 0.14 * downtrend
        + 0.12 * hazard
        + 0.10 * (100.0 - resilience)
        + 0.10 * (100.0 - local_resilience)
        + 0.08 * (100.0 - liquidity)
        + 0.08 * max(0.0, 100.0 - obv)
        + 0.06 * max(0.0, 100.0 - q_prob)
        + 0.06 * max(0.0, 100.0 - trend_eff)
        + 0.06 * volatility_regime
        + 0.05 * pump
        + 0.05 * exhaustion,
        0.0,
        100.0,
    )
    fragility_score = clip(
        0.22 * hazard
        + 0.18 * pump
        + 0.14 * exhaustion
        + 0.10 * (100.0 - durability_score)
        + 0.08 * (100.0 - liquidity)
        + 0.08 * max(0.0, volatility_regime - 60.0)
        + 0.08 * max(0.0, price_vs_ema) * 10.0
        + 0.06 * max(0.0, 55.0 - q_prob)
        + 0.06 * max(0.0, 55.0 - resilience),
        0.0,
        100.0,
    )
    recovery_followthrough = clip(
        0.24 * bottom
        + 0.18 * reversal
        + 0.12 * absorption
        + 0.10 * local_resilience
        + 0.10 * q_prob
        + 0.08 * liquidity
        + 0.08 * vol_persist
        + 0.06 * obv
        + 0.04 * breakout
        - 0.10 * pump
        - 0.08 * hazard,
        0.0,
        100.0,
    )
    bullish_conviction = clip(
        0.38 * followthrough_score
        + 0.24 * durability_score
        + 0.18 * stealth_accum_score
        + 0.10 * resilience
        + 0.10 * q_prob
        - 0.18 * fragility_score,
        0.0,
        100.0,
    )
    bearish_conviction = clip(
        0.46 * bear_pressure_score
        + 0.20 * fragility_score
        + 0.12 * hazard
        + 0.10 * (100.0 - resilience)
        + 0.12 * (100.0 - q_prob),
        0.0,
        100.0,
    )
    return {
        "stealth_accum_score": round(stealth_accum_score, 2),
        "followthrough_score": round(followthrough_score, 2),
        "durability_score": round(durability_score, 2),
        "bear_pressure_score": round(bear_pressure_score, 2),
        "fragility_score": round(fragility_score, 2),
        "recovery_followthrough": round(recovery_followthrough, 2),
        "bullish_conviction": round(bullish_conviction, 2),
        "bearish_conviction": round(bearish_conviction, 2),
    }



def classify_market(m: Dict[str, float]) -> Tuple[str, float, float, float, float, float, Dict[str, float]]:
    q_prob = clip(safe_float(m.get("q_prob"), 50.0), 0.0, 100.0)
    resilience = clip(safe_float(m.get("resilience_score"), 50.0), 0.0, 100.0)
    local_resilience = clip(safe_float(m.get("local_resilience_score"), 50.0), 0.0, 100.0)
    adx_score = clip(safe_float(m.get("adx14"), 0.0) * (100.0 / 36.0), 0.0, 100.0)
    volume_surprise = clip(safe_float(m.get("volume_surprise_score"), 50.0), 0.0, 100.0)
    obv_score = clip(safe_float(m.get("obv_flow_score"), 50.0), 0.0, 100.0)
    illiq_score = clip(safe_float(m.get("illiq_score"), 50.0), 0.0, 100.0)
    squeeze_release = int(m.get("squeeze_release_up", 0))
    macd_cross_up = int(m.get("macd_cross_up", 0))

    alpha_score = clip(
        18.0 * math.tanh(m["alpha_residual"] / 1.6)
        + 0.24 * m["trend_score"]
        + 0.14 * (m["independence"] - 50.0)
        + 0.08 * m["book_imbalance"]
        + 0.10 * (m["trend_quality"] - 50.0)
        + 0.10 * (resilience - 50.0)
        + 0.06 * (q_prob - 50.0)
        + 0.05 * (obv_score - 50.0),
        -100.0,
        100.0,
    )
    breakout_score = clip(
        0.22 * m["consolidation_score"]
        + 0.15 * max(0.0, m["trend_score"])
        + 0.11 * m["trend_quality"]
        + 0.10 * m["reversal_score"]
        + 0.08 * m["bottom_score"]
        + 0.08 * volume_surprise
        + 0.08 * adx_score
        + 0.08 * m.get("volume_persistence", 50.0)
        + 0.06 * m.get("trend_efficiency", 50.0)
        + 0.06 * m["independence"]
        + 0.06 * q_prob
        + 0.04 * local_resilience
        + 0.05 * safe_float(m.get("absorption_score"), 50.0)
        + 8.0 * int(m.get("breakout_trigger", 0))
        + 6.0 * squeeze_release
        + 4.0 * macd_cross_up,
        0.0,
        100.0,
    )
    hazard_score = clip(
        0.24 * (100.0 - m["liquidity_score"])
        + 0.18 * m["pump_risk"]
        + 0.14 * m["exhaustion_score"]
        + 0.10 * m.get("volatility_regime", 50.0)
        + 0.08 * (100.0 - m["independence"])
        + 0.08 * (100.0 - resilience)
        + 0.08 * (100.0 - illiq_score)
        + 0.06 * max(0.0, m["downtrend_score"] - 50.0)
        + 0.04 * max(0.0, 50.0 - q_prob)
        + 0.04 * max(0.0, 55.0 - safe_float(m.get("local_resilience_score"), 50.0))
        + 8.0 * int(m.get("meta_risk_flag", 0))
        + 8.0 * int(m.get("st_tag", 0)),
        0.0,
        100.0,
    )

    overlays = build_signal_overlays(m, breakout_score=breakout_score, hazard_score=hazard_score, alpha_score=alpha_score)
    followthrough = clip(safe_float(overlays.get("followthrough_score"), 50.0), 0.0, 100.0)
    durability = clip(safe_float(overlays.get("durability_score"), 50.0), 0.0, 100.0)
    stealth = clip(safe_float(overlays.get("stealth_accum_score"), 50.0), 0.0, 100.0)
    fragility = clip(safe_float(overlays.get("fragility_score"), 50.0), 0.0, 100.0)
    bearish_conviction = clip(safe_float(overlays.get("bearish_conviction"), 50.0), 0.0, 100.0)
    bullish_conviction = clip(safe_float(overlays.get("bullish_conviction"), 50.0), 0.0, 100.0)
    recovery_followthrough = clip(safe_float(overlays.get("recovery_followthrough"), 50.0), 0.0, 100.0)

    hazard_score = clip(
        hazard_score
        + 0.14 * fragility
        + 0.05 * bearish_conviction
        - 0.10 * durability,
        0.0,
        100.0,
    )
    confidence = clip(
        0.17 * abs(m["trend_score"])
        + 0.10 * abs(alpha_score)
        + 0.09 * m["trend_quality"]
        + 0.06 * m["reversal_score"]
        + 0.06 * m.get("trend_efficiency", 50.0)
        + 0.05 * m.get("volume_persistence", 50.0)
        + 0.06 * m["independence"]
        + 0.06 * m["liquidity_score"]
        + 0.06 * breakout_score
        + 0.07 * resilience
        + 0.04 * q_prob
        + 0.04 * adx_score
        + 0.04 * local_resilience
        + 0.03 * illiq_score
        + 0.08 * followthrough
        + 0.07 * durability
        + 0.05 * stealth
        - 0.10 * fragility,
        0.0,
        100.0,
    )
    signal_score = clip(
        0.20 * m["trend_score"]
        + 0.12 * alpha_score
        + 0.10 * (breakout_score - 50.0)
        + 0.06 * (m["bottom_score"] - 50.0)
        + 0.05 * (m["trend_quality"] - 50.0)
        + 0.04 * (m["reversal_score"] - 50.0)
        + 0.04 * (m.get("trend_efficiency", 50.0) - 50.0)
        + 0.04 * (m.get("volume_persistence", 50.0) - 50.0)
        + 0.04 * (resilience - 50.0)
        + 0.03 * (q_prob - 50.0)
        + 0.03 * (volume_surprise - 50.0)
        + 0.03 * (obv_score - 50.0)
        + 0.02 * (adx_score - 50.0)
        + 0.02 * (m["liquidity_score"] - 50.0)
        + 0.12 * (bullish_conviction - 50.0)
        + 0.06 * (followthrough - 50.0)
        + 0.05 * (durability - 50.0)
        + 0.04 * (stealth - 50.0)
        - 0.14 * (hazard_score - 50.0)
        - 0.12 * (bearish_conviction - 50.0)
        - 0.08 * (fragility - 50.0),
        -100.0,
        100.0,
    )

    if hazard_score >= 82.0 or fragility >= 82.0 or m["liquidity_score"] < 18.0 or (resilience <= 24.0 and q_prob <= 34.0):
        category = "AVOID"
    elif (
        (m["pump_risk"] >= 74.0 or m["exhaustion_score"] >= 76.0 or fragility >= 74.0)
        and followthrough < 56.0
        and durability < 54.0
        and m["trend_score"] > 8.0
    ):
        category = "PUMP RİSKLİ"
    elif (
        m["reversal_score"] >= 66.0
        and m["bottom_score"] >= 62.0
        and m["downtrend_score"] < 72.0
        and m["pump_risk"] < 70.0
        and m["liquidity_score"] >= 35.0
        and m["rsi14"] >= 38.0
        and m["trend_score"] < 42.0
        and resilience >= 42.0
        and recovery_followthrough >= 56.0
        and fragility < 66.0
    ):
        category = "DİPTEN TOPARLANAN"
    elif (
        breakout_score >= 66.0
        and stealth >= 56.0
        and followthrough >= 58.0
        and m["consolidation_score"] >= 54.0
        and m["trend_quality"] >= 48.0
        and 0.0 < m["trend_score"] < 48.0
        and m["price_vs_ema_pct"] < 4.6
        and m["pump_risk"] < 68.0
        and hazard_score < 62.0
        and fragility < 64.0
        and (squeeze_release or q_prob >= max(QUANT_SIGNAL_CUT, 60.0))
    ):
        category = "YÜKSELİŞE HAZIR"
    elif (
        m["trend_score"] >= 22.0
        and m["trend_quality"] >= 58.0
        and alpha_score >= 6.0
        and hazard_score < 64.0
        and resilience >= 46.0
        and followthrough >= 60.0
        and durability >= 56.0
        and bullish_conviction >= 60.0
    ):
        category = "YÜKSELEN"
    elif m["downtrend_score"] >= 63.0 and m["reversal_score"] < 58.0 and hazard_score < 84.0 and bearish_conviction >= 60.0:
        category = "DÜŞÜŞ EĞİLİMİ"
    else:
        category = "NÖTR"

    return (
        category,
        round(confidence, 2),
        round(signal_score, 2),
        round(hazard_score, 2),
        round(alpha_score, 2),
        round(breakout_score, 2),
        sanitize_for_json(overlays),
    )



def _rolling_lr_backtest_series(series: pd.Series, window: int = 14) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").astype(float).ffill().bfill()
    if len(s) < max(6, window):
        return s.copy()
    values = s.values.astype(float)
    out = np.full(len(values), np.nan, dtype=float)
    x = np.arange(window, dtype=float)
    x_mean = float(np.mean(x))
    denom = float(np.sum((x - x_mean) ** 2)) + 1e-12
    for i in range(window - 1, len(values)):
        y = values[i - window + 1 : i + 1]
        if not np.isfinite(y).all():
            continue
        y_mean = float(np.mean(y))
        slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
        intercept = y_mean - slope * x_mean
        out[i] = intercept + slope * (window - 1)
    return pd.Series(out, index=s.index, dtype=float).bfill().fillna(s)


def _lr_rsi_backtest_metrics(df: pd.DataFrame, q_prob: Optional[float] = None, horizon: int = 4) -> Dict[str, Any]:
    """Hafif geriye dönük LR-RSI sinyal testi.

    Bu test canlı emir üretmez; aynı mum verisi üzerinde geçmişte oluşan LR-RSI
    sinyallerinin belirlenen ufukta ortalama getiri / kazanma oranı üretip üretmediğini
    ölçer. Banner anlatısında piyasa psikolojisini destekleyen sayısal zemin olarak kullanılır.
    """
    defaults = {
        "lr_rsi_backtest_trades": 0,
        "lr_rsi_backtest_win_rate": 0.0,
        "lr_rsi_backtest_avg_return_pct": 0.0,
        "lr_rsi_backtest_market_return_pct": 0.0,
        "lr_rsi_backtest_edge_pct": 0.0,
        "lr_rsi_recent_signal": 0,
        "lr_rsi_pressure_score": 0.0,
    }
    try:
        close = pd.to_numeric(df.get("close"), errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).ffill().bfill()
        if len(close) < 64:
            return defaults
        q_shift = (clip(safe_float(q_prob, 50.0), 0.0, 100.0) - 50.0) / 6.0
        base_rsi = rsi(close, 14).clip(0.0, 100.0).ffill().bfill()
        reg_rsi = _rolling_lr_backtest_series(base_rsi, window=12).clip(0.0, 100.0)
        resid = base_rsi - reg_rsi
        resid_sigma = resid.rolling(18, min_periods=7).std(ddof=0).replace(0, np.nan)
        resid_z = (resid / resid_sigma).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-2.5, 2.5)
        slope = reg_rsi.diff(3).fillna(0.0)
        transformed = (
            50.0
            + 0.62 * (reg_rsi - 50.0)
            + 8.5 * resid_z
            + 3.6 * np.tanh(slope / 1.75)
            + q_shift
        ).clip(0.0, 100.0)
        basis = _rolling_lr_backtest_series(transformed, window=20).clip(0.0, 100.0)
        resid2 = transformed - basis
        sigma2 = resid2.rolling(20, min_periods=8).std(ddof=0).replace(0, np.nan).bfill().fillna(float(np.nanstd(resid2.values)))
        upper = basis + 2.0 * sigma2
        lower = basis - 2.0 * sigma2
        span = (upper - lower).replace(0, np.nan)
        band_pos = ((transformed - lower) / span).replace([np.inf, -np.inf], np.nan).fillna(0.5).clip(0.0, 1.0)
        price_basis = _rolling_lr_backtest_series(close, window=24)
        signal = (
            (transformed > basis)
            & (transformed.diff(3).fillna(0.0) > 0.0)
            & (band_pos >= 0.56)
            & (close >= price_basis)
        )
        # Aynı anda aşırı ısınmış mumlar çıkarılır; test daha konservatif kalır.
        overheated = (transformed >= 86.0) & (band_pos >= 0.88)
        signal = signal & (~overheated)
        fwd = (close.shift(-horizon) / close - 1.0) * 100.0
        valid = signal & fwd.notna() & np.isfinite(fwd)
        returns = fwd[valid]
        trades = int(len(returns))
        market_returns = fwd[fwd.notna() & np.isfinite(fwd)]
        if trades <= 0:
            pressure = safe_float((transformed.iloc[-1] - basis.iloc[-1]), 0.0)
            defaults.update(
                {
                    "lr_rsi_recent_signal": int(bool(signal.iloc[-1])),
                    "lr_rsi_pressure_score": round(pressure, 3),
                    "lr_rsi_backtest_market_return_pct": round(float(market_returns.mean()), 3) if len(market_returns) else 0.0,
                }
            )
            return defaults
        avg_ret = float(returns.mean())
        market_avg = float(market_returns.mean()) if len(market_returns) else 0.0
        win_rate = 100.0 * float((returns > 0).mean())
        pressure = safe_float((transformed.iloc[-1] - basis.iloc[-1]), 0.0)
        return {
            "lr_rsi_backtest_trades": trades,
            "lr_rsi_backtest_win_rate": round(win_rate, 2),
            "lr_rsi_backtest_avg_return_pct": round(avg_ret, 3),
            "lr_rsi_backtest_market_return_pct": round(market_avg, 3),
            "lr_rsi_backtest_edge_pct": round(avg_ret - market_avg, 3),
            "lr_rsi_recent_signal": int(bool(signal.iloc[-1])),
            "lr_rsi_pressure_score": round(pressure, 3),
        }
    except Exception:
        return defaults


def analyze_pair(
    pair_row: pd.Series,
    pair_df: pd.DataFrame,
    btc_df: pd.DataFrame,
    eth_df: pd.DataFrame,
    ob_metrics: Dict[str, float],
    timeframe_key: str,
) -> Dict[str, Any]:
    price_metrics = candle_metrics(pair_df)
    pair_ret = np.log(pair_df["close"].replace(0, np.nan)).diff()
    btc_ret = np.log(btc_df["close"].replace(0, np.nan)).diff()
    eth_ret = np.log(eth_df["close"].replace(0, np.nan)).diff()
    beta = fit_beta_model(pair_ret, btc_ret, eth_ret)
    quant = quantum_metrics(pair_df)
    resilience = build_resilience_metrics(pair_df, btc_df, eth_df, RESILIENCE_LOOKBACK)

    merged = {
        **price_metrics,
        **ob_metrics,
        **beta,
        **quant,
        **resilience,
        "pair": str(pair_row["pair"]),
        "base": str(pair_row["base"]),
        "base_name": str(pair_row.get("base_name", "")),
        "timeframe": timeframe_key,
        "quote_volume_24h": round(float(pair_row["quote_volume"]), 2),
        "change_24h": round(float(pair_row["change_24h"]), 2),
        "trade_status": str(pair_row.get("trade_status", "")),
        "pair_type": str(pair_row.get("pair_type", "")),
        "st_tag": int(pair_row.get("st_tag", 0)),
        "meta_risk_flag": int(pair_row.get("meta_risk_flag", 0)),
        "trade_url": str(pair_row.get("trade_url", "")),
    }
    category, confidence, signal_score, hazard_score, alpha_score, breakout_score, overlay_scores = classify_market(merged)
    merged.update(
        {
            "category": category,
            "confidence": confidence,
            "signal_score": signal_score,
            "hazard_score": hazard_score,
            "alpha_score": alpha_score,
            "breakout_score": breakout_score,
        }
    )
    if isinstance(overlay_scores, dict):
        merged.update(overlay_scores)
    merged.update(_lr_rsi_backtest_metrics(pair_df, q_prob=merged.get("q_prob")))
    merged["quality_score"] = round(
        clip(
            0.22 * ((signal_score + 100.0) / 2.0)
            + 0.12 * confidence
            + 0.08 * merged.get("liquidity_score", 50.0)
            + 0.07 * breakout_score
            + 0.07 * merged.get("trend_quality", 50.0)
            + 0.10 * merged.get("q_prob", 50.0)
            + 0.10 * merged.get("resilience_score", 50.0)
            + 0.10 * merged.get("followthrough_score", 50.0)
            + 0.08 * merged.get("durability_score", 50.0)
            + 0.06 * merged.get("stealth_accum_score", 50.0)
            - 0.12 * hazard_score
            - 0.10 * merged.get("fragility_score", 50.0),
            0.0,
            100.0,
        ),
        2,
    )
    merged.update(build_trade_plan(merged))
    merged["note"] = build_reason_text(category, merged)
    if merged.get("playbook_brief"):
        merged["note"] = f"{merged['note']} | Plan: {merged['playbook_brief']}"
    return sanitize_for_json(merged)


def fetch_many_candles(client: GateClient, pairs: List[str], interval: str, limit: int) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        fut_to_pair = {ex.submit(client.fetch_candles, pair, interval, limit): pair for pair in pairs}
        for fut in as_completed(fut_to_pair):
            pair = fut_to_pair[fut]
            try:
                df = fut.result()
                if len(df) >= MIN_BASE_CANDLES:
                    out[pair] = df
            except Exception:
                continue
    return out


def fetch_many_order_books(client: GateClient, tickers_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, 12)) as ex:
        fut_to_pair = {
            ex.submit(client.fetch_order_book, row["pair"], 20): (row["pair"], row)
            for _, row in tickers_df.iterrows()
        }
        for fut in as_completed(fut_to_pair):
            pair, row = fut_to_pair[fut]
            try:
                book = fut.result()
                out[pair] = parse_order_book_metrics(book, row)
            except Exception:
                out[pair] = parse_order_book_metrics({}, row)
    return out



# ===== state snapshot + manual job queue + live events =====
EVENT_BUS_LOCK = threading.Lock()
EVENT_SUBSCRIBERS: List[Any] = []
EVENT_SEQ = 0

MANUAL_SCAN_QUEUE: "queue.Queue[Dict[str, Any]]" = queue.Queue()
JOB_META_LOCK = threading.Lock()
QUEUED_JOBS: List[Dict[str, Any]] = []
JOB_HISTORY_STATE: List[Dict[str, Any]] = []
CURRENT_JOB_STATE: Optional[Dict[str, Any]] = None
JOB_SEQUENCE = 0
FINAL_SCAN_STATUSES = {"ok", "partial", "stale", "error"}


def _default_scan_progress() -> Dict[str, Any]:
    return {
        "job_id": None,
        "status": "idle",
        "phase": "idle",
        "percent": 0.0,
        "message": "",
        "profile": None,
        "source": None,
        "requested_at": None,
        "started_at": None,
        "updated_at": now_iso(),
        "queue_size": 0,
        "timeframe": None,
        "completed_timeframes": 0,
        "total_timeframes": 0,
    }


def _job_public(job: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not job:
        return None
    return sanitize_for_json(
        {
            "job_id": job.get("job_id"),
            "profile": job.get("profile"),
            "source": job.get("source"),
            "reason": job.get("reason"),
            "status": job.get("status"),
            "requested_at": job.get("requested_at"),
            "started_at": job.get("started_at"),
            "updated_at": job.get("updated_at"),
            "finished_at": job.get("finished_at"),
            "queue_position": job.get("queue_position"),
            "error": job.get("error"),
            "dedupe_key": job.get("dedupe_key"),
            "pair_scan_mode": job.get("pair_scan_mode"),
            "pair_scan_limit": job.get("pair_scan_limit"),
        }
    )


def _queued_jobs_snapshot() -> List[Dict[str, Any]]:
    with JOB_META_LOCK:
        return [_job_public(item) for item in QUEUED_JOBS]


def _job_history_snapshot() -> List[Dict[str, Any]]:
    with JOB_META_LOCK:
        return [_job_public(item) for item in JOB_HISTORY_STATE[-JOB_HISTORY_LIMIT:]]


def _current_job_snapshot() -> Optional[Dict[str, Any]]:
    with JOB_META_LOCK:
        return _job_public(CURRENT_JOB_STATE)


def _build_state_defaults() -> Dict[str, Any]:
    return {
        "status": "starting",
        "last_scan": None,
        "last_success_scan": None,
        "scan_started": None,
        "scan_duration_sec": None,
        "active_base_url": None,
        "universe_size": 0,
        "category_counts": {},
        "watchlists": {},
        "timeframes": {},
        "timeframe_names": [],
        "timeframe_errors": {},
        "stale_timeframes": [],
        "warnings": [],
        "consensus": [],
        "consensus_top": [],
        "market_breadth": {},
        "market_regime": {},
        "error": None,
        "scan_failures": 0,
        "scan_profile": None,
        "bootstrap_complete": False,
        "effective_universe_size": 0,
        "pair_scan_mode": get_runtime_settings().get("pair_scan_mode"),
        "pair_scan_limit": get_runtime_settings().get("pair_scan_limit"),
        "resolved_pair_limit": 0,
        "pair_limit_reason": "",
        "base_probe_results": [],
        "scan_progress": _default_scan_progress(),
        "current_job": None,
        "job_queue": [],
        "job_history": [],
        "snapshot_path": STATE_SNAPSHOT_PATH,
        "snapshot_restored": False,
        "snapshot_restored_at": None,
    }


def hydrate_state_payload(payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = _build_state_defaults()
    if isinstance(payload, dict):
        base.update(payload)
    if not isinstance(base.get("warnings"), list):
        base["warnings"] = []
    if not isinstance(base.get("timeframes"), dict):
        base["timeframes"] = {}
    if not isinstance(base.get("watchlists"), dict):
        base["watchlists"] = {}
    if not isinstance(base.get("category_counts"), dict):
        base["category_counts"] = {}
    if not isinstance(base.get("timeframe_errors"), dict):
        base["timeframe_errors"] = {}
    if not isinstance(base.get("job_queue"), list):
        base["job_queue"] = []
    if not isinstance(base.get("job_history"), list):
        base["job_history"] = []
    if not isinstance(base.get("scan_progress"), dict):
        base["scan_progress"] = _default_scan_progress()
    base["snapshot_path"] = STATE_SNAPSHOT_PATH
    return sanitize_for_json(base)


def persist_state_snapshot(payload: Dict[str, Any]) -> None:
    if not ENABLE_STATE_SNAPSHOT:
        return
    safe_payload = sanitize_for_json(payload)
    tmp_path = STATE_SNAPSHOT_PATH + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(safe_payload, f, ensure_ascii=False)
        os.replace(tmp_path, STATE_SNAPSHOT_PATH)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def load_state_snapshot() -> Dict[str, Any]:
    if not ENABLE_STATE_SNAPSHOT or not os.path.exists(STATE_SNAPSHOT_PATH):
        return {}
    try:
        with open(STATE_SNAPSHOT_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return {}
        return hydrate_state_payload(raw)
    except Exception:
        return {}


def _subscribe_events(maxsize: int = EVENT_QUEUE_MAXSIZE):
    subscriber = queue.Queue(maxsize=maxsize)
    with EVENT_BUS_LOCK:
        EVENT_SUBSCRIBERS.append(subscriber)
    return subscriber


def _unsubscribe_events(subscriber) -> None:
    with EVENT_BUS_LOCK:
        try:
            EVENT_SUBSCRIBERS.remove(subscriber)
        except ValueError:
            pass


def _publish_event(event_name: str, payload: Dict[str, Any]) -> None:
    global EVENT_SEQ
    packet = {
        "event": str(event_name or "message"),
        "seq": 0,
        "ts": now_iso(),
        "payload": sanitize_for_json(payload),
    }
    with EVENT_BUS_LOCK:
        EVENT_SEQ += 1
        packet["seq"] = EVENT_SEQ
        subscribers = list(EVENT_SUBSCRIBERS)
    for subscriber in subscribers:
        try:
            subscriber.put_nowait(packet)
        except queue.Full:
            try:
                subscriber.get_nowait()
            except Exception:
                pass
            try:
                subscriber.put_nowait(packet)
            except Exception:
                pass
        except Exception:
            _unsubscribe_events(subscriber)


def _emit_state_event() -> None:
    if "STATE" not in globals():
        return
    try:
        _publish_event(
            "state",
            {
                "summary": STATE.read_summary(),
                "health": STATE.read_health(),
                "jobs": {
                    "current_job": _current_job_snapshot(),
                    "queued_jobs": _queued_jobs_snapshot(),
                    "job_history": _job_history_snapshot(),
                },
            },
        )
    except Exception:
        return


def _make_scan_job(
    profile: str = "full",
    source: str = "manual",
    reason: str = "",
    dedupe_key: Optional[str] = None,
    pair_scan_mode: Optional[str] = None,
    pair_scan_limit: Optional[int] = None,
) -> Dict[str, Any]:
    global JOB_SEQUENCE
    profile = "bootstrap" if str(profile).strip().lower() == "bootstrap" else "full"
    with JOB_META_LOCK:
        JOB_SEQUENCE += 1
        seq = JOB_SEQUENCE
    requested_at = now_iso()
    return sanitize_for_json(
        {
            "job_id": f"scan-{seq:05d}-{uuid.uuid4().hex[:6]}",
            "profile": profile,
            "source": str(source or "manual"),
            "reason": str(reason or ""),
            "status": "queued",
            "requested_at": requested_at,
            "started_at": None,
            "updated_at": requested_at,
            "finished_at": None,
            "queue_position": None,
            "error": None,
            "dedupe_key": dedupe_key or f"{source}:{profile}",
            "pair_scan_mode": str(pair_scan_mode).strip().lower() if pair_scan_mode else None,
            "pair_scan_limit": int(safe_float(pair_scan_limit, 0)) if pair_scan_limit is not None else None,
        }
    )


def _build_scan_progress(job: Optional[Dict[str, Any]], phase: str = "idle", percent: float = 0.0, message: str = "", **extra: Any) -> Dict[str, Any]:
    progress = _default_scan_progress()
    job_public = _job_public(job)
    if job_public:
        progress.update(
            {
                "job_id": job_public.get("job_id"),
                "status": job_public.get("status"),
                "profile": job_public.get("profile"),
                "source": job_public.get("source"),
                "requested_at": job_public.get("requested_at"),
                "started_at": job_public.get("started_at"),
            }
        )
    progress.update(
        {
            "phase": str(phase or "idle"),
            "percent": round(max(0.0, min(100.0, safe_float(percent))), 2),
            "message": str(message or ""),
            "updated_at": now_iso(),
            "queue_size": len(_queued_jobs_snapshot()),
        }
    )
    for key, value in extra.items():
        progress[key] = value
    return sanitize_for_json(progress)


def _sync_job_metadata(progress: Optional[Dict[str, Any]] = None) -> None:
    if "STATE" not in globals():
        return
    current = STATE.read()
    current["current_job"] = _current_job_snapshot()
    current["job_queue"] = _queued_jobs_snapshot()
    current["job_history"] = _job_history_snapshot()
    current["snapshot_path"] = STATE_SNAPSHOT_PATH
    if progress is not None:
        current["scan_progress"] = sanitize_for_json(progress)
    elif not isinstance(current.get("scan_progress"), dict):
        current["scan_progress"] = _default_scan_progress()
    STATE.update(current)


def enqueue_scan_job(
    profile: str = "full",
    source: str = "manual",
    reason: str = "",
    dedupe_key: Optional[str] = None,
    pair_scan_mode: Optional[str] = None,
    pair_scan_limit: Optional[int] = None,
) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    global QUEUED_JOBS
    job = _make_scan_job(
        profile=profile,
        source=source,
        reason=reason,
        dedupe_key=dedupe_key,
        pair_scan_mode=pair_scan_mode,
        pair_scan_limit=pair_scan_limit,
    )
    with JOB_META_LOCK:
        if CURRENT_JOB_STATE and CURRENT_JOB_STATE.get("dedupe_key") == job.get("dedupe_key"):
            return _job_public(CURRENT_JOB_STATE), False, "running"
        for existing in QUEUED_JOBS:
            if existing.get("dedupe_key") == job.get("dedupe_key"):
                return _job_public(existing), False, "queued"
        if source == "manual" and len(QUEUED_JOBS) >= MANUAL_QUEUE_LIMIT:
            return (_job_public(QUEUED_JOBS[-1]) if QUEUED_JOBS else None), False, "queue_full"
        QUEUED_JOBS.append(job)
        for idx, item in enumerate(QUEUED_JOBS, start=1):
            item["queue_position"] = idx
    MANUAL_SCAN_QUEUE.put(copy.deepcopy(job))
    _sync_job_metadata()
    return _job_public(job), True, "queued"


def _dequeue_scan_job(timeout: float = 0.0) -> Optional[Dict[str, Any]]:
    wait_for = max(0.0, safe_float(timeout, 0.0))
    try:
        job = MANUAL_SCAN_QUEUE.get(timeout=wait_for)
    except queue.Empty:
        return None
    with JOB_META_LOCK:
        QUEUED_JOBS[:] = [item for item in QUEUED_JOBS if item.get("job_id") != job.get("job_id")]
        for idx, item in enumerate(QUEUED_JOBS, start=1):
            item["queue_position"] = idx
    return sanitize_for_json(job)


def _mark_job_running(job: Optional[Dict[str, Any]], profile: Optional[str] = None) -> Optional[Dict[str, Any]]:
    global CURRENT_JOB_STATE
    if not job:
        return None
    running = sanitize_for_json(copy.deepcopy(job))
    if profile:
        running["profile"] = str(profile)
    running["status"] = "running"
    running["started_at"] = running.get("started_at") or now_iso()
    running["updated_at"] = now_iso()
    running["queue_position"] = None
    with JOB_META_LOCK:
        CURRENT_JOB_STATE = running
    return sanitize_for_json(copy.deepcopy(running))


def _finish_job(job: Optional[Dict[str, Any]], status: str = "completed", error: Optional[str] = None) -> Optional[Dict[str, Any]]:
    global CURRENT_JOB_STATE
    if not job and not CURRENT_JOB_STATE:
        return None
    with JOB_META_LOCK:
        finished = sanitize_for_json(copy.deepcopy(CURRENT_JOB_STATE or job or {}))
        finished["status"] = str(status or "completed")
        finished["finished_at"] = now_iso()
        finished["updated_at"] = finished["finished_at"]
        finished["queue_position"] = None
        if error:
            finished["error"] = str(error)
        CURRENT_JOB_STATE = None
        JOB_HISTORY_STATE.append(finished)
        if len(JOB_HISTORY_STATE) > JOB_HISTORY_LIMIT:
            JOB_HISTORY_STATE[:] = JOB_HISTORY_STATE[-JOB_HISTORY_LIMIT:]
    progress = None
    if "STATE" in globals():
        try:
            progress = STATE.read().get("scan_progress") or {}
            if not isinstance(progress, dict):
                progress = {}
        except Exception:
            progress = {}
    if finished:
        progress = sanitize_for_json({**_default_scan_progress(), **(progress or {})})
        progress["job_id"] = finished.get("job_id")
        progress["status"] = finished.get("status")
        progress["profile"] = finished.get("profile")
        progress["source"] = finished.get("source")
        progress["started_at"] = finished.get("started_at")
        progress["requested_at"] = finished.get("requested_at")
        progress["updated_at"] = finished.get("finished_at")
        if status == "completed":
            progress["phase"] = "complete"
            progress["percent"] = 100.0
            progress["message"] = progress.get("message") or "Tarama tamamlandı"
        elif status == "failed":
            progress["phase"] = "failed"
            progress["percent"] = 100.0
            progress["message"] = str(error or progress.get("message") or "Tarama hata verdi")
    _sync_job_metadata(progress=progress or _default_scan_progress())
    return finished


def push_progress_state(
    job: Optional[Dict[str, Any]],
    phase: str,
    percent: float,
    message: str = "",
    payload_patch: Optional[Dict[str, Any]] = None,
    refresh_views: bool = False,
    **extra: Any,
) -> Dict[str, Any]:
    progress = _build_scan_progress(job, phase=phase, percent=percent, message=message, **extra)
    if "STATE" not in globals():
        return progress
    current = STATE.read()
    current["status"] = "scanning"
    current["error"] = None
    if job and job.get("profile"):
        current["scan_profile"] = job.get("profile")
    current["scan_progress"] = progress
    current["current_job"] = _current_job_snapshot()
    current["job_queue"] = _queued_jobs_snapshot()
    current["job_history"] = _job_history_snapshot()
    current["snapshot_path"] = STATE_SNAPSHOT_PATH
    if payload_patch:
        for key, value in payload_patch.items():
            current[key] = value
    if refresh_views:
        try:
            current = refresh_derived_views(current)
        except Exception:
            pass
    STATE.update(current)
    return progress


def publish_partial_scan_state(
    job: Optional[Dict[str, Any]],
    profile: str,
    started_ts: float,
    client: Any,
    requested_pairs: int,
    effective_universe_size: int,
    requested_timeframes: List[Tuple[str, Any]],
    timeframes_payload: Dict[str, List[Dict[str, Any]]],
    timeframe_errors: Dict[str, str],
    warnings: List[str],
    progress: Dict[str, Any],
    pair_scan_mode: str = "auto",
    pair_scan_limit: int = 0,
    resolved_pair_limit: int = 0,
    pair_limit_reason: str = "",
) -> None:
    if not SUMMARY_PARTIAL_PUBLISH or "STATE" not in globals():
        return
    current = STATE.read()
    merged_timeframes = dict(current.get("timeframes") or {})
    merged_timeframes.update(sanitize_for_json(timeframes_payload))
    current.update(
        {
            "status": "scanning",
            "error": None,
            "scan_profile": profile,
            "scan_started": pd.to_datetime(started_ts, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "scan_duration_sec": round(time.time() - started_ts, 2),
            "active_base_url": getattr(client, "active_base", None),
            "universe_size": int(requested_pairs),
            "effective_universe_size": int(effective_universe_size),
            "pair_scan_mode": str(pair_scan_mode or "auto"),
            "pair_scan_limit": int(safe_float(pair_scan_limit, 0)),
            "resolved_pair_limit": int(safe_float(resolved_pair_limit, effective_universe_size)),
            "pair_limit_reason": str(pair_limit_reason or ""),
            "base_probe_results": list(getattr(client, "base_probe_results", []) or []),
            "timeframes": merged_timeframes,
            "timeframe_names": [tf for tf, _ in requested_timeframes if tf in merged_timeframes],
            "timeframe_errors": dict(timeframe_errors),
            "warnings": list(warnings[:20]),
            "scan_failures": 0,
            "scan_progress": progress,
            "current_job": _current_job_snapshot(),
            "job_queue": _queued_jobs_snapshot(),
            "job_history": _job_history_snapshot(),
            "snapshot_path": STATE_SNAPSHOT_PATH,
        }
    )
    try:
        current = refresh_derived_views(current)
    except Exception:
        pass
    STATE.update(current)


def restore_state_from_snapshot() -> bool:
    raw = load_state_snapshot()
    if not raw:
        return False
    warnings = list(raw.get("warnings") or [])
    warnings.insert(0, f"Kalıcı snapshot yüklendi: {os.path.basename(STATE_SNAPSHOT_PATH)}")
    raw["warnings"] = warnings[:20]
    raw["snapshot_restored"] = True
    raw["snapshot_restored_at"] = now_iso()
    raw["current_job"] = None
    raw["job_queue"] = []
    raw["scan_progress"] = _default_scan_progress()
    if "STATE" in globals():
        STATE.update(raw)
        return True
    return False


class ScanState:
    def __init__(self):
        self.lock = threading.Lock()
        self.payload: Dict[str, Any] = _build_state_defaults()
        self.summary_payload: Dict[str, Any] = {}
        self.health_payload: Dict[str, Any] = {}
        self._rebuild_views_locked()

    def _build_summary_payload_locked(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        builder = globals().get("build_summary_snapshot")
        if callable(builder):
            try:
                return builder(payload)
            except Exception:
                pass
        return {k: v for k, v in payload.items() if k != "timeframes"}

    def _build_health_payload_locked(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        builder = globals().get("build_health_snapshot")
        if callable(builder):
            try:
                return builder(payload)
            except Exception:
                pass
        return {
            "status": payload.get("status"),
            "last_scan": payload.get("last_scan"),
            "last_success_scan": payload.get("last_success_scan"),
            "error": payload.get("error"),
            "warnings": list(payload.get("warnings") or []),
            "timeframe_errors": dict(payload.get("timeframe_errors") or {}),
            "stale_timeframes": list(payload.get("stale_timeframes") or []),
            "scan_profile": payload.get("scan_profile"),
            "bootstrap_complete": payload.get("bootstrap_complete"),
        }

    def _rebuild_views_locked(self) -> None:
        self.summary_payload = sanitize_for_json(self._build_summary_payload_locked(self.payload))
        self.health_payload = sanitize_for_json(self._build_health_payload_locked(self.payload))

    def update(self, payload: Dict[str, Any]) -> None:
        safe_payload = hydrate_state_payload(payload)
        with self.lock:
            self.payload = safe_payload
            self._rebuild_views_locked()
            snapshot_payload = copy.deepcopy(self.payload)
        persist_state_snapshot(snapshot_payload)
        _emit_state_event()

    def read(self) -> Dict[str, Any]:
        with self.lock:
            return copy.deepcopy(self.payload)

    def read_summary(self) -> Dict[str, Any]:
        with self.lock:
            return copy.deepcopy(self.summary_payload)

    def read_health(self) -> Dict[str, Any]:
        with self.lock:
            return copy.deepcopy(self.health_payload)

    def read_timeframe(self, timeframe: str) -> List[Dict[str, Any]]:
        with self.lock:
            return copy.deepcopy((self.payload.get("timeframes") or {}).get(timeframe, []))

    def read_key(self, key: str, default: Any = None) -> Any:
        with self.lock:
            return copy.deepcopy(self.payload.get(key, default))


STATE = ScanState()
SCAN_REQUEST = threading.Event()
STOP_EVENT = threading.Event()
THREAD_GUARD = threading.Lock()
SCAN_THREAD: Optional[threading.Thread] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    start_scan_thread_if_needed()
    start_bot_thread_if_needed()
    try:
        yield
    finally:
        STOP_EVENT.set()


APP = FastAPI(title="Gate.io USDT Scanner", version="3.5.0", lifespan=lifespan)
APP.add_middleware(GZipMiddleware, minimum_size=500)


def _extract_colab_token(request: Request) -> str:
    auth_header = str(request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header.split(" ", 1)[1].strip()
    return str(
        request.headers.get("x-colab-api-token")
        or request.query_params.get("token")
        or request.cookies.get("colab_api_token")
        or ""
    ).strip()


def _direct_local_request(request: Request) -> bool:
    client_host = str(getattr(request.client, "host", "") or "").strip().lower()
    host_header = str(request.headers.get("host") or "").strip().lower()
    forwarded = bool(request.headers.get("x-forwarded-for") or request.headers.get("cf-connecting-ip"))
    local_client = client_host in {"127.0.0.1", "localhost", "::1"}
    local_host_header = host_header.startswith("127.0.0.1") or host_header.startswith("localhost")
    return bool(local_client and local_host_header and not forwarded)


def _colab_token_authorized(request: Request) -> bool:
    if not COLAB_REQUIRE_PUBLIC_TOKEN or not COLAB_API_TOKEN:
        return True
    if _direct_local_request(request):
        return True
    supplied = _extract_colab_token(request)
    return bool(supplied and hmac.compare_digest(supplied, COLAB_API_TOKEN))


def _protected_public_api_path(path: str, method: str) -> bool:
    method = str(method or "GET").upper()
    if method in {"POST", "PUT", "PATCH", "DELETE"}:
        return path.startswith("/api/")
    return path.startswith("/api/bot") or path.startswith("/api/runtime-settings")


@APP.middleware("http")
async def colab_public_api_guard(request: Request, call_next):
    if COLAB_TEST_MODE and _protected_public_api_path(request.url.path, request.method) and not _colab_token_authorized(request):
        return JSONResponse(
            {
                "ok": False,
                "error": "Colab public token gerekli. Tünel hücresinde verilen tokenli linki kullan.",
                "colab_test_mode": True,
            },
            status_code=401,
        )
    return await call_next(request)


def _count_categories(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows or []:
        category = str(row.get("category") or "NÖTR")
        counts[category] = counts.get(category, 0) + 1
    return counts


def merge_partial_with_previous(payload: Dict[str, Any], previous: Dict[str, Any]) -> Dict[str, Any]:
    timeframe_errors = payload.get("timeframe_errors") or {}
    previous_timeframes = previous.get("timeframes") or {}
    if not timeframe_errors or not previous_timeframes:
        payload["stale_timeframes"] = []
        return payload

    stale_timeframes: List[str] = []
    payload.setdefault("watchlists", {})
    payload.setdefault("timeframes", {})
    payload.setdefault("category_counts", {})

    for tf_name in timeframe_errors.keys():
        prev_rows = previous_timeframes.get(tf_name) or []
        if not prev_rows:
            continue
        payload["timeframes"][tf_name] = prev_rows
        prev_watch = (previous.get("watchlists") or {}).get(tf_name)
        payload["watchlists"][tf_name] = prev_watch if prev_watch else build_watchlists(prev_rows)
        payload["category_counts"][tf_name] = _count_categories(prev_rows)
        stale_timeframes.append(tf_name)

    payload["stale_timeframes"] = stale_timeframes
    if stale_timeframes:
        warnings = list(payload.get("warnings") or [])
        warnings.append(f"{', '.join(stale_timeframes)} önceki başarılı taramadan korundu")
        payload["warnings"] = warnings[:20]
    return payload



def consensus_sort_key(row: Dict[str, Any]) -> Tuple[int, float, float]:
    label = str(row.get("consensus_label") or "KARMA")
    priority = {
        "KONSENSÜS UZUN": 0,
        "YAPILANMA": 1,
        "ERKEN TOPARLANMA": 2,
        "KARMA": 3,
        "AYI BASKISI": 4,
        "UZAK DUR": 5,
    }
    return (
        priority.get(label, 99),
        -safe_float(row.get("consensus_score")),
        -safe_float(row.get("alignment_pct")),
    )



def build_factor_leaderboards(timeframes_payload: Dict[str, List[Dict[str, Any]]], top_n: int = FACTOR_TOP_N) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for tf, rows in (timeframes_payload or {}).items():
        subset = [
            row for row in (rows or [])
            if safe_float(row.get("liquidity_score")) >= 30.0 and safe_float(row.get("hazard_score")) < 78.0
        ]
        quant_sorted = sorted(
            subset,
            key=lambda r: (
                -safe_float(r.get("q_prob")),
                -safe_float(r.get("confidence")),
                -safe_float(r.get("resilience_score")),
                -safe_float(r.get("liquidity_score")),
            ),
        )[:top_n]
        resil_sorted = sorted(
            subset,
            key=lambda r: (
                -safe_float(r.get("resilience_score")),
                -safe_float(r.get("confidence")),
                -safe_float(r.get("q_prob")),
                -safe_float(r.get("liquidity_score")),
            ),
        )[:top_n]
        quality_sorted = sorted(
            subset,
            key=lambda r: (
                -safe_float(r.get("quality_score")),
                -safe_float(r.get("confidence")),
                -safe_float(r.get("q_prob")),
                -safe_float(r.get("resilience_score")),
            ),
        )[:top_n]

        def pack(items: List[Dict[str, Any]], score_key: str) -> List[Dict[str, Any]]:
            return [
                {
                    "pair": item.get("pair"),
                    "base_name": item.get("base_name"),
                    "category": item.get("category"),
                    "score": round(safe_float(item.get(score_key)), 2),
                    "confidence": round(safe_float(item.get("confidence")), 2),
                    "trade_url": item.get("trade_url", ""),
                }
                for item in items
            ]

        out[tf] = {
            "quantum": pack(quant_sorted, "q_prob"),
            "resilience": pack(resil_sorted, "resilience_score"),
            "quality": pack(quality_sorted, "quality_score"),
        }
    return out


def build_factor_breadth(timeframes_payload: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    by_timeframe: Dict[str, Dict[str, Any]] = {}
    weighted_rows: List[Tuple[float, Dict[str, Any]]] = []
    for tf, rows in (timeframes_payload or {}).items():
        n = len(rows or [])
        if n == 0:
            by_timeframe[tf] = {
                "count": 0,
                "avg_q_prob": 0.0,
                "avg_resilience": 0.0,
                "quant_ready_pct": 0.0,
                "resilience_ready_pct": 0.0,
                "overlap_ready_pct": 0.0,
            }
            continue
        q_vals = [clip(safe_float(row.get("q_prob"), 50.0), 0.0, 100.0) for row in rows]
        r_vals = [clip(safe_float(row.get("resilience_score"), 50.0), 0.0, 100.0) for row in rows]
        quant_ready = sum(1 for row in rows if safe_float(row.get("q_prob")) >= QUANT_SIGNAL_CUT)
        resil_ready = sum(1 for row in rows if safe_float(row.get("resilience_score")) >= RESILIENCE_SIGNAL_CUT)
        overlap_ready = sum(
            1 for row in rows
            if safe_float(row.get("q_prob")) >= QUANT_SIGNAL_CUT and safe_float(row.get("resilience_score")) >= RESILIENCE_SIGNAL_CUT
        )
        by_timeframe[tf] = {
            "count": n,
            "avg_q_prob": round(float(np.mean(q_vals)), 2),
            "avg_resilience": round(float(np.mean(r_vals)), 2),
            "quant_ready_pct": round(100.0 * quant_ready / n, 2),
            "resilience_ready_pct": round(100.0 * resil_ready / n, 2),
            "overlap_ready_pct": round(100.0 * overlap_ready / n, 2),
        }
        weighted_rows.append((float(CONSENSUS_TIMEFRAME_WEIGHTS.get(tf, 0.0)), by_timeframe[tf]))

    total_weight = sum(w for w, _ in weighted_rows) or 1.0
    overall = {
        "avg_q_prob": round(sum(w * row["avg_q_prob"] for w, row in weighted_rows) / total_weight, 2),
        "avg_resilience": round(sum(w * row["avg_resilience"] for w, row in weighted_rows) / total_weight, 2),
        "quant_ready_pct": round(sum(w * row["quant_ready_pct"] for w, row in weighted_rows) / total_weight, 2),
        "resilience_ready_pct": round(sum(w * row["resilience_ready_pct"] for w, row in weighted_rows) / total_weight, 2),
        "overlap_ready_pct": round(sum(w * row["overlap_ready_pct"] for w, row in weighted_rows) / total_weight, 2),
    }
    return {"by_timeframe": by_timeframe, "overall": overall}

def build_consensus_rows(timeframes_payload: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    present_tfs = [tf for tf, rows in (timeframes_payload or {}).items() if rows]
    total_weight = sum(CONSENSUS_TIMEFRAME_WEIGHTS.get(tf, 0.0) for tf in present_tfs)
    if total_weight <= 0:
        return []

    agg: Dict[str, Dict[str, Any]] = {}
    for tf, rows in (timeframes_payload or {}).items():
        weight = float(CONSENSUS_TIMEFRAME_WEIGHTS.get(tf, 0.0))
        if weight <= 0 or not rows:
            continue
        for row in rows:
            pair = str(row.get("pair") or "")
            if not pair:
                continue
            item = agg.setdefault(
                pair,
                {
                    "pair": pair,
                    "base": row.get("base"),
                    "base_name": row.get("base_name"),
                    "trade_url": row.get("trade_url", ""),
                    "coverage_weight": 0.0,
                    "timeframes_count": 0,
                    "weighted_signal": 0.0,
                    "weighted_confidence": 0.0,
                    "weighted_hazard": 0.0,
                    "weighted_breakout": 0.0,
                    "weighted_bottom": 0.0,
                    "weighted_liquidity": 0.0,
                    "weighted_trend_quality": 0.0,
                    "weighted_q_prob": 0.0,
                    "weighted_resilience": 0.0,
                    "weighted_quality": 0.0,
                    "bullish_weight": 0.0,
                    "bearish_weight": 0.0,
                    "polarity": 0.0,
                    "rows": {},
                    "categories": {},
                },
            )
            item["coverage_weight"] += weight
            item["timeframes_count"] += 1
            item["weighted_signal"] += weight * safe_float(row.get("signal_score"))
            item["weighted_confidence"] += weight * safe_float(row.get("confidence"))
            item["weighted_hazard"] += weight * safe_float(row.get("hazard_score"))
            item["weighted_breakout"] += weight * safe_float(row.get("breakout_score"))
            item["weighted_bottom"] += weight * safe_float(row.get("bottom_score"))
            item["weighted_liquidity"] += weight * safe_float(row.get("liquidity_score"))
            item["weighted_trend_quality"] += weight * safe_float(row.get("trend_quality"))
            item["weighted_q_prob"] += weight * safe_float(row.get("q_prob"), 50.0)
            item["weighted_resilience"] += weight * safe_float(row.get("resilience_score"), 50.0)
            item["weighted_quality"] += weight * safe_float(row.get("quality_score"), 50.0)
            category = str(row.get("category") or "NÖTR")
            item["categories"][tf] = category
            item["rows"][tf] = row
            item["polarity"] += weight * safe_float(CATEGORY_POLARITY.get(category, 0.0))
            if category in BULLISH_CATEGORIES:
                item["bullish_weight"] += weight
            elif category in BEARISH_CATEGORIES:
                item["bearish_weight"] += weight

    consensus_rows: List[Dict[str, Any]] = []
    for pair, item in agg.items():
        coverage_weight = max(item["coverage_weight"], 1e-9)
        coverage_pct = 100.0 * coverage_weight / total_weight
        if item["timeframes_count"] < CONSENSUS_MIN_TIMEFRAMES and coverage_pct < 45.0:
            continue

        weighted_signal = item["weighted_signal"] / coverage_weight
        weighted_confidence = item["weighted_confidence"] / coverage_weight
        weighted_hazard = item["weighted_hazard"] / coverage_weight
        weighted_breakout = item["weighted_breakout"] / coverage_weight
        weighted_bottom = item["weighted_bottom"] / coverage_weight
        weighted_liquidity = item["weighted_liquidity"] / coverage_weight
        weighted_trend_quality = item["weighted_trend_quality"] / coverage_weight
        weighted_q_prob = item["weighted_q_prob"] / coverage_weight
        weighted_resilience = item["weighted_resilience"] / coverage_weight
        weighted_quality = item["weighted_quality"] / coverage_weight
        bias = item["polarity"] / coverage_weight
        alignment = 100.0 * max(item["bullish_weight"], item["bearish_weight"]) / coverage_weight

        opportunity_score = clip(
            0.22 * ((weighted_signal + 100.0) / 2.0)
            + 0.10 * weighted_confidence
            + 0.08 * weighted_breakout
            + 0.08 * weighted_bottom
            + 0.08 * weighted_trend_quality
            + 0.08 * weighted_liquidity
            + 0.10 * weighted_q_prob
            + 0.10 * weighted_resilience
            + 0.08 * weighted_quality
            + 0.04 * alignment
            + 0.04 * coverage_pct
            + 8.0 * max(0.0, bias)
            - 0.14 * weighted_hazard,
            0.0,
            100.0,
        )
        bear_pressure = clip(
            0.22 * ((-weighted_signal + 100.0) / 2.0)
            + 0.14 * weighted_hazard
            + 0.08 * (100.0 - weighted_liquidity)
            + 0.08 * (100.0 - weighted_confidence)
            + 0.08 * (100.0 - weighted_q_prob)
            + 0.08 * (100.0 - weighted_resilience)
            + 10.0 * max(0.0, -bias)
            + 0.10 * alignment,
            0.0,
            100.0,
        )

        if weighted_hazard >= 76.0 or bias <= -0.60:
            label = "UZAK DUR"
        elif opportunity_score >= 76.0 and bias >= 0.45 and alignment >= 60.0 and weighted_q_prob >= 58.0 and weighted_resilience >= 58.0:
            label = "KONSENSÜS LİDER"
        elif opportunity_score >= 70.0 and bias >= 0.45 and alignment >= 58.0:
            label = "KONSENSÜS UZUN"
        elif opportunity_score >= 64.0 and weighted_breakout >= 58.0 and bias >= 0.20:
            label = "YAPILANMA"
        elif weighted_bottom >= 62.0 and bias >= 0.05 and weighted_hazard < 70.0:
            label = "ERKEN TOPARLANMA"
        elif bear_pressure >= 60.0 and bias <= -0.25:
            label = "AYI BASKISI"
        else:
            label = "KARMA"

        anchor_tf = "4h" if "4h" in item["rows"] else ("1h" if "1h" in item["rows"] else ("15m" if "15m" in item["rows"] else sorted(item["rows"].keys())[0]))
        anchor_row = item["rows"][anchor_tf]
        consensus_rows.append(
            sanitize_for_json(
                {
                    "pair": pair,
                    "base": item.get("base"),
                    "base_name": item.get("base_name"),
                    "trade_url": item.get("trade_url", ""),
                    "consensus_label": label,
                    "consensus_score": round(opportunity_score, 2),
                    "bear_pressure": round(bear_pressure, 2),
                    "bias": round(bias, 3),
                    "alignment_pct": round(alignment, 2),
                    "coverage_pct": round(coverage_pct, 2),
                    "timeframes_count": int(item["timeframes_count"]),
                    "anchor_timeframe": anchor_tf,
                    "anchor_category": anchor_row.get("category"),
                    "anchor_note": anchor_row.get("note"),
                    "playbook_brief": anchor_row.get("playbook_brief"),
                    "signal_score": round(weighted_signal, 2),
                    "confidence": round(weighted_confidence, 2),
                    "hazard_score": round(weighted_hazard, 2),
                    "breakout_score": round(weighted_breakout, 2),
                    "bottom_score": round(weighted_bottom, 2),
                    "liquidity_score": round(weighted_liquidity, 2),
                    "trend_quality": round(weighted_trend_quality, 2),
                    "q_prob": round(weighted_q_prob, 2),
                    "resilience_score": round(weighted_resilience, 2),
                    "quality_score": round(weighted_quality, 2),
                    "categories": item["categories"],
                    "timeframe_rows": item["rows"],
                }
            )
        )

    consensus_rows = sorted(
        consensus_rows,
        key=lambda row: (
            -safe_float(row.get("consensus_score")),
            -safe_float(row.get("alignment_pct")),
            safe_float(row.get("hazard_score")),
        ),
    )
    return consensus_rows


def build_market_breadth(timeframes_payload: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    by_timeframe: Dict[str, Dict[str, Any]] = {}
    weighted_rows: List[Tuple[float, Dict[str, Any]]] = []
    for tf, rows in (timeframes_payload or {}).items():
        n = len(rows or [])
        if n == 0:
            by_timeframe[tf] = {
                "count": 0,
                "bullish_pct": 0.0,
                "bearish_pct": 0.0,
                "neutral_pct": 0.0,
                "avg_signal": 0.0,
                "avg_hazard": 0.0,
                "avg_liquidity": 0.0,
                "avg_breakout": 0.0,
                "avg_q_prob": 0.0,
                "avg_resilience": 0.0,
                "backtest_trades": 0,
                "avg_backtest_win_rate": 0.0,
                "avg_backtest_edge_pct": 0.0,
                "avg_backtest_return_pct": 0.0,
            }
            continue
        bull = sum(1 for row in rows if str(row.get("category")) in BULLISH_CATEGORIES)
        bear = sum(1 for row in rows if str(row.get("category")) in BEARISH_CATEGORIES)
        neutral = max(0, n - bull - bear)
        avg_signal = float(np.mean([safe_float(row.get("signal_score")) for row in rows]))
        avg_hazard = float(np.mean([safe_float(row.get("hazard_score")) for row in rows]))
        avg_liquidity = float(np.mean([safe_float(row.get("liquidity_score")) for row in rows]))
        avg_breakout = float(np.mean([safe_float(row.get("breakout_score")) for row in rows]))
        avg_q_prob = float(np.mean([safe_float(row.get("q_prob"), 50.0) for row in rows]))
        avg_resilience = float(np.mean([safe_float(row.get("resilience_score"), 50.0) for row in rows]))
        bt_rows = [row for row in rows if int(safe_float(row.get("lr_rsi_backtest_trades"), 0)) > 0]
        bt_trades = int(sum(int(safe_float(row.get("lr_rsi_backtest_trades"), 0)) for row in bt_rows))
        avg_bt_win = float(np.mean([safe_float(row.get("lr_rsi_backtest_win_rate"), 0.0) for row in bt_rows])) if bt_rows else 0.0
        avg_bt_edge = float(np.mean([safe_float(row.get("lr_rsi_backtest_edge_pct"), 0.0) for row in bt_rows])) if bt_rows else 0.0
        avg_bt_return = float(np.mean([safe_float(row.get("lr_rsi_backtest_avg_return_pct"), 0.0) for row in bt_rows])) if bt_rows else 0.0
        by_timeframe[tf] = {
            "count": n,
            "bullish_pct": round(100.0 * bull / n, 2),
            "bearish_pct": round(100.0 * bear / n, 2),
            "neutral_pct": round(100.0 * neutral / n, 2),
            "avg_signal": round(avg_signal, 2),
            "avg_hazard": round(avg_hazard, 2),
            "avg_liquidity": round(avg_liquidity, 2),
            "avg_breakout": round(avg_breakout, 2),
            "avg_q_prob": round(avg_q_prob, 2),
            "avg_resilience": round(avg_resilience, 2),
            "backtest_trades": bt_trades,
            "avg_backtest_win_rate": round(avg_bt_win, 2),
            "avg_backtest_edge_pct": round(avg_bt_edge, 3),
            "avg_backtest_return_pct": round(avg_bt_return, 3),
        }
        weighted_rows.append((float(CONSENSUS_TIMEFRAME_WEIGHTS.get(tf, 0.0)), by_timeframe[tf]))

    total_weight = sum(w for w, _ in weighted_rows) or 1.0
    bull = sum(w * r["bullish_pct"] for w, r in weighted_rows) / total_weight
    bear = sum(w * r["bearish_pct"] for w, r in weighted_rows) / total_weight
    neutral = sum(w * r["neutral_pct"] for w, r in weighted_rows) / total_weight
    avg_signal = sum(w * r["avg_signal"] for w, r in weighted_rows) / total_weight
    avg_hazard = sum(w * r["avg_hazard"] for w, r in weighted_rows) / total_weight
    avg_liquidity = sum(w * r["avg_liquidity"] for w, r in weighted_rows) / total_weight
    avg_breakout = sum(w * r["avg_breakout"] for w, r in weighted_rows) / total_weight
    avg_q_prob = sum(w * r["avg_q_prob"] for w, r in weighted_rows) / total_weight
    avg_resilience = sum(w * r["avg_resilience"] for w, r in weighted_rows) / total_weight
    avg_bt_win = sum(w * r.get("avg_backtest_win_rate", 0.0) for w, r in weighted_rows) / total_weight
    avg_bt_edge = sum(w * r.get("avg_backtest_edge_pct", 0.0) for w, r in weighted_rows) / total_weight
    avg_bt_return = sum(w * r.get("avg_backtest_return_pct", 0.0) for w, r in weighted_rows) / total_weight
    bt_trades = int(sum(r.get("backtest_trades", 0) for _, r in weighted_rows))

    if bull >= 46.0 and avg_signal >= 12.0 and avg_hazard < 55.0 and avg_q_prob >= 55.0 and avg_resilience >= 54.0:
        regime_label = "RİSK-ON TREND"
        regime_note = "geniş tabanlı yukarı akış, factor kalite ve hazard dengesi olumlu"
    elif bull >= 38.0 and avg_hazard < 60.0 and (avg_q_prob >= 52.0 or avg_resilience >= 52.0):
        regime_label = "SEÇİCİ RİSK-ON"
        regime_note = "trend var; ancak quant/resilience kalite filtresi ile seçici olunmalı"
    elif bear >= 45.0 or avg_hazard >= 68.0:
        regime_label = "DEFANSİF"
        regime_note = "hazard geniş, sermaye koruma modu ön planda"
    elif abs(bull - bear) <= 8.0:
        regime_label = "ROTASYON"
        regime_note = "tek yönlü trend yerine dağılan fırsatlar öne çıkıyor"
    else:
        regime_label = "KIRILGAN GEÇİŞ"
        regime_note = "yön var ancak teyit, factor kalite ve likidite filtresi şart"

    trend_score = (
        (bull - bear)
        + 0.30 * (avg_signal - avg_hazard)
        + 0.22 * (avg_q_prob - 50.0)
        + 0.18 * (avg_resilience - 50.0)
        + 1.15 * avg_bt_edge
    )
    if regime_label == "DEFANSİF" or trend_score <= -12.0:
        trend_direction = "düşüş"
        current_sentence = "Genel piyasa trendi düşüş yönlü değerlendirildi; hazard genişliyor ve risk iştahı zayıf kalıyor. Bu noktada lütfen dikkatli olun, düşen bıçak tutulmaz."
        expectation_sentence = "İlerleyen dönemde önce yatay/tepki arayan, ardından q-prob ve resilience toparlanırsa seçici alıma dönebilecek bir piyasa beklenir."
        psychology_sentence = "Jesse Livermore çizgisinde: piyasa dönmeden kahramanlık değil, bekleme disiplini kazandırır."
    elif regime_label in {"RİSK-ON TREND", "SEÇİCİ RİSK-ON"} or trend_score >= 14.0:
        trend_direction = "yukarı"
        current_sentence = "Genel piyasa trendi yukarı yönlü değerlendirildi; genişlik, q-prob ve dayanıklılık alıcı tarafını destekliyor."
        expectation_sentence = "İlerleyen dönemde momentum korunursa geri çekilmeler daha çok seçici fırsat, aşırı ısınma ise kâr koruma alanı olarak okunmalı."
        psychology_sentence = "Warren Buffett çizgisinde: sabırlı trader gürültüyü değil, avantajlı fırsatı bekler."
    elif regime_label == "ROTASYON" or abs(trend_score) <= 8.0:
        trend_direction = "yatay/rotasyon"
        current_sentence = "Genel piyasa tek yönlü değil; para akışı sektör ve tokenlar arasında dönüyor, bu yüzden her yükseliş aynı kaliteyi taşımıyor."
        expectation_sentence = "İlerleyen dönemde yatay bant içinde seçici kurulumlar ve kısa vadeli rotasyon fırsatları beklenir."
        psychology_sentence = "Benjamin Graham çizgisinde: belirsizlikte güvenlik marjı, traderın emniyet kemeridir."
    else:
        trend_direction = "kırılgan geçiş"
        current_sentence = "Genel piyasa geçiş bölgesinde; sinyal var ancak hazard ve kırılganlık teyit almadan agresif risk açmayı zorlaştırıyor."
        expectation_sentence = "İlerleyen dönemde yön teyidi için LR-RSI backtest edge, q-prob ve breadth aynı tarafa dönmeli."
        psychology_sentence = "Stanley Druckenmiller çizgisinde: önemli olan her gün işlem yapmak değil, avantaj oluştuğunda büyük düşünmektir."

    backtest_note = (
        f"LR-RSI geçmiş sinyal testi {bt_trades} sinyalde %{round(avg_bt_win, 1)} kazanma ve %{round(avg_bt_edge, 2)} edge gösteriyor."
        if bt_trades > 0
        else "LR-RSI geçmiş sinyal testi için yeterli sinyal birikmedi."
    )

    return sanitize_for_json(
        {
            "by_timeframe": by_timeframe,
            "regime": {
                "label": regime_label,
                "note": regime_note,
                "trend_direction": trend_direction,
                "trend_direction_score": round(trend_score, 2),
                "current_sentence": current_sentence,
                "expectation_sentence": expectation_sentence,
                "psychology_sentence": psychology_sentence,
                "backtest_note": backtest_note,
                "bullish_pct": round(bull, 2),
                "bearish_pct": round(bear, 2),
                "neutral_pct": round(neutral, 2),
                "avg_signal": round(avg_signal, 2),
                "avg_hazard": round(avg_hazard, 2),
                "avg_liquidity": round(avg_liquidity, 2),
                "avg_breakout": round(avg_breakout, 2),
                "avg_q_prob": round(avg_q_prob, 2),
                "avg_resilience": round(avg_resilience, 2),
                "backtest_trades": bt_trades,
                "backtest_win_rate": round(avg_bt_win, 2),
                "backtest_edge_pct": round(avg_bt_edge, 3),
                "backtest_return_pct": round(avg_bt_return, 3),
            },
        }
    )


def refresh_derived_views(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload.setdefault("timeframes", {})
    payload.setdefault("watchlists", {})
    payload.setdefault("category_counts", {})
    for tf_name, rows in (payload.get("timeframes") or {}).items():
        payload["watchlists"][tf_name] = build_watchlists(rows)
        payload["category_counts"][tf_name] = _count_categories(rows)
    breadth = build_market_breadth(payload.get("timeframes") or {})
    factor_breadth = build_factor_breadth(payload.get("timeframes") or {})
    factor_leaderboards = build_factor_leaderboards(payload.get("timeframes") or {})
    consensus_rows = build_consensus_rows(payload.get("timeframes") or {})
    payload["consensus"] = consensus_rows
    payload["consensus_top"] = consensus_rows[:CONSENSUS_TOP_N]
    payload["market_breadth"] = breadth.get("by_timeframe", {})
    payload["market_regime"] = breadth.get("regime", {})
    payload["factor_breadth"] = factor_breadth
    payload["factor_leaderboards"] = factor_leaderboards
    payload["quality_top"] = {
        tf: data.get("quality", [])[:6]
        for tf, data in (factor_leaderboards or {}).items()
    }
    return payload


def _effective_bootstrap_pair_limit() -> int:
    if BOOTSTRAP_MAX_PAIRS > 0:
        return int(BOOTSTRAP_MAX_PAIRS)
    if MAX_PAIRS > 0:
        return min(int(MAX_PAIRS), 48)
    return 48


def _select_scan_profile(previous: Optional[Dict[str, Any]] = None) -> str:
    previous = previous or {}
    if not previous.get("last_success_scan"):
        return "bootstrap"
    if int(previous.get("scan_failures", 0)) >= 2 and not any((previous.get("timeframes") or {}).values()):
        return "bootstrap"
    return "full"


def run_full_scan(profile: str = "full", job: Optional[Dict[str, Any]] = None, progress_callback: Optional[Any] = None) -> Dict[str, Any]:
    started = time.time()

    def call_progress(phase: str, percent: float, message: str, **extra: Any) -> Dict[str, Any]:
        if callable(progress_callback):
            try:
                result = progress_callback(phase=phase, percent=percent, message=message, **extra)
                if isinstance(result, dict):
                    return result
            except Exception:
                pass
        return _build_scan_progress(job, phase=phase, percent=percent, message=message, **extra)

    call_progress("prepare", 2.0, "Gate market verileri hazırlanıyor")
    client = GateClient(PREFERRED_BASE, API_BASE_CANDIDATES)
    pair_meta = normalize_pair_meta(client.fetch_currency_pairs())
    tickers = client.fetch_tickers()
    universe_df = build_universe(tickers, pair_meta)

    if universe_df.empty:
        raise RuntimeError("Filtrelerden sonra tarama evreni boş kaldı.")

    requested_pairs = int(len(universe_df))
    runtime_settings = get_runtime_settings()
    universe_window = resolve_universe_window(universe_df, profile=profile, job=job, settings=runtime_settings)
    effective_universe_df = universe_window.get("effective_universe_df")
    if not isinstance(effective_universe_df, pd.DataFrame):
        effective_universe_df = universe_df.copy()
    pair_scan_mode = str(universe_window.get("pair_scan_mode") or runtime_settings.get("pair_scan_mode") or "auto")
    pair_scan_limit = int(safe_float(universe_window.get("pair_scan_limit"), runtime_settings.get("pair_scan_limit", 0)))
    resolved_pair_limit = int(safe_float(universe_window.get("resolved_pair_limit"), len(effective_universe_df)))
    pair_limit_reason = str(universe_window.get("pair_limit_reason") or pair_scan_mode)

    if effective_universe_df.empty:
        raise RuntimeError("Aktif tarama evreni boş kaldı.")

    pair_list = effective_universe_df["pair"].tolist()
    requested_timeframes = list(TIMEFRAME_LIMITS.items())
    if profile == "bootstrap":
        requested_timeframes = [(tf, TIMEFRAME_LIMITS[tf]) for tf in BOOTSTRAP_TIMEFRAMES if tf in TIMEFRAME_LIMITS]
        if not requested_timeframes:
            requested_timeframes = list(TIMEFRAME_LIMITS.items())[:3]
    total_timeframes = max(1, len(requested_timeframes))

    call_progress(
        "universe",
        10.0,
        f"Evren hazır: {requested_pairs} pair · aktif {len(effective_universe_df)} · mod {pair_scan_mode}",
        completed_timeframes=0,
        total_timeframes=total_timeframes,
        universe_size=requested_pairs,
        effective_universe_size=int(len(effective_universe_df)),
        pair_scan_mode=pair_scan_mode,
        pair_scan_limit=pair_scan_limit,
        resolved_pair_limit=resolved_pair_limit,
        pair_limit_reason=pair_limit_reason,
    )

    should_fetch_orderbooks = bool(ENABLE_ORDERBOOK_ANALYSIS) and not (profile == "bootstrap" and BOOTSTRAP_SKIP_ORDERBOOK)
    if should_fetch_orderbooks:
        call_progress(
            "orderbook",
            18.0,
            "Order book katmanı hazırlanıyor",
            completed_timeframes=0,
            total_timeframes=total_timeframes,
        )
        order_books = fetch_many_order_books(client, effective_universe_df)
    else:
        order_books = {}
        call_progress(
            "orderbook",
            18.0,
            "Bootstrap modunda order book çağrıları atlandı",
            completed_timeframes=0,
            total_timeframes=total_timeframes,
        )

    timeframes_payload: Dict[str, List[Dict[str, Any]]] = {}
    watchlists_payload: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    timeframe_errors: Dict[str, str] = {}
    warnings: List[str] = []

    if profile == "bootstrap":
        warnings.append("Hızlı bootstrap taraması aktif: ilk veri daha hızlı gelsin diye evren ve timeframe daraltıldı.")
        if not should_fetch_orderbooks:
            warnings.append("Bootstrap profilinde order book çağrıları geçici olarak atlandı; derin tarama bir sonraki turda tamamlanacak.")

    for tf_index, (tf_name, tf_cfg) in enumerate(requested_timeframes, start=1):
        interval, limit = tf_cfg
        pct_start = 22.0 + ((tf_index - 1) / total_timeframes) * 64.0
        pct_end = 22.0 + (tf_index / total_timeframes) * 64.0
        call_progress(
            "timeframe_fetch",
            pct_start,
            f"{tf_name} timeframe hazırlanıyor",
            timeframe=tf_name,
            completed_timeframes=tf_index - 1,
            total_timeframes=total_timeframes,
        )
        try:
            btc_df = client.fetch_candles("BTC_USDT", interval, limit)
            eth_df = client.fetch_candles("ETH_USDT", interval, limit)
            if len(btc_df) < MIN_BASE_CANDLES or len(eth_df) < MIN_BASE_CANDLES:
                raise RuntimeError(f"{tf_name} için BTC/ETH referans verisi yetersiz.")

            pair_candles = fetch_many_candles(client, pair_list, interval, limit)
            rows: List[Dict[str, Any]] = []
            skipped = 0

            for _, pair_row in effective_universe_df.iterrows():
                pair = pair_row["pair"]
                pair_df = pair_candles.get(pair)
                if pair_df is None or pair_df.empty:
                    skipped += 1
                    continue
                ob_metrics = order_books.get(pair) or parse_order_book_metrics({}, pair_row)
                try:
                    rows.append(analyze_pair(pair_row, pair_df, btc_df, eth_df, ob_metrics, tf_name))
                except Exception:
                    skipped += 1
                    continue

            rows = sorted(rows, key=category_sort_key)
            timeframes_payload[tf_name] = rows
            watchlists_payload[tf_name] = build_watchlists(rows)
            if skipped:
                warnings.append(f"{tf_name}: {skipped} pair analiz dışında kaldı")

            progress = call_progress(
                "timeframe_done",
                pct_end,
                f"{tf_name} tamamlandı · {len(rows)} pair",
                timeframe=tf_name,
                completed_timeframes=tf_index,
                total_timeframes=total_timeframes,
                rows_count=len(rows),
            )
            publish_partial_scan_state(
                job=job,
                profile=profile,
                started_ts=started,
                client=client,
                requested_pairs=requested_pairs,
                effective_universe_size=int(len(effective_universe_df)),
                requested_timeframes=requested_timeframes,
                timeframes_payload=timeframes_payload,
                timeframe_errors=timeframe_errors,
                warnings=warnings,
                progress=progress,
                pair_scan_mode=pair_scan_mode,
                pair_scan_limit=pair_scan_limit,
                resolved_pair_limit=resolved_pair_limit,
                pair_limit_reason=pair_limit_reason,
            )
        except Exception as exc:
            timeframe_errors[tf_name] = str(exc)
            timeframes_payload[tf_name] = []
            watchlists_payload[tf_name] = build_watchlists([])
            warnings.append(f"{tf_name}: {exc}")
            progress = call_progress(
                "timeframe_error",
                pct_end,
                f"{tf_name} hata verdi",
                timeframe=tf_name,
                completed_timeframes=tf_index,
                total_timeframes=total_timeframes,
                error=str(exc),
            )
            publish_partial_scan_state(
                job=job,
                profile=profile,
                started_ts=started,
                client=client,
                requested_pairs=requested_pairs,
                effective_universe_size=int(len(effective_universe_df)),
                requested_timeframes=requested_timeframes,
                timeframes_payload=timeframes_payload,
                timeframe_errors=timeframe_errors,
                warnings=warnings,
                progress=progress,
                pair_scan_mode=pair_scan_mode,
                pair_scan_limit=pair_scan_limit,
                resolved_pair_limit=resolved_pair_limit,
                pair_limit_reason=pair_limit_reason,
            )

    if not any(timeframes_payload.values()):
        detail = "; ".join(f"{k} -> {v}" for k, v in timeframe_errors.items()) if timeframe_errors else "hiçbir timeframe üretilemedi"
        raise RuntimeError(f"Tarama sonuç üretmedi. {detail}")

    category_counts: Dict[str, Dict[str, int]] = {}
    for tf_name, rows in timeframes_payload.items():
        counts: Dict[str, int] = {}
        for row in rows:
            counts[str(row["category"])] = counts.get(str(row["category"]), 0) + 1
        category_counts[tf_name] = counts

    call_progress(
        "finalize",
        96.0,
        "Consensus, breadth ve dashboard hesaplanıyor",
        completed_timeframes=total_timeframes,
        total_timeframes=total_timeframes,
    )

    scan_status = "partial" if timeframe_errors else "ok"
    payload = {
        "status": scan_status,
        "last_scan": now_iso(),
        "last_success_scan": now_iso(),
        "scan_started": pd.to_datetime(started, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "scan_duration_sec": round(time.time() - started, 2),
        "active_base_url": client.active_base,
        "universe_size": int(requested_pairs),
        "effective_universe_size": int(len(effective_universe_df)),
        "pair_scan_mode": pair_scan_mode,
        "pair_scan_limit": int(pair_scan_limit),
        "resolved_pair_limit": int(resolved_pair_limit),
        "pair_limit_reason": pair_limit_reason,
        "scan_profile": profile,
        "bootstrap_complete": bool(profile != "bootstrap"),
        "base_probe_results": list(client.base_probe_results),
        "category_counts": category_counts,
        "watchlists": watchlists_payload,
        "timeframes": timeframes_payload,
        "timeframe_names": [tf for tf, _ in requested_timeframes if tf in timeframes_payload],
        "timeframe_errors": timeframe_errors,
        "stale_timeframes": [],
        "warnings": warnings[:20],
        "error": None,
        "scan_failures": 0,
        "scan_progress": _build_scan_progress(
            job,
            phase="complete",
            percent=100.0,
            message="Tarama tamamlandı",
            completed_timeframes=total_timeframes,
            total_timeframes=total_timeframes,
        ),
    }
    return sanitize_for_json(payload)

def mark_scanning(profile: Optional[str] = None, job: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    active_profile = str(profile or (job or {}).get("profile") or "full")
    running_job = _mark_job_running(job or _make_scan_job(profile=active_profile, source="scheduler", reason="automatic scan"), profile=active_profile)
    push_progress_state(
        running_job,
        phase="starting",
        percent=1.0,
        message="Tarama başlatıldı",
        payload_patch={
            "scan_started": running_job.get("started_at") or now_iso(),
            "error": None,
            "scan_profile": active_profile,
        },
    )
    return running_job


def scan_loop() -> None:
    pending_job: Optional[Dict[str, Any]] = None
    while not STOP_EVENT.is_set():
        previous = STATE.read()
        if pending_job is not None:
            job = pending_job
            pending_job = None
        else:
            job = _dequeue_scan_job(timeout=0.0)
            if job is None:
                profile = _select_scan_profile(previous)
                source = "startup" if not previous.get("last_success_scan") else "scheduler"
                reason = "İlk tarama" if source == "startup" else "Periyodik yenileme"
                job = _make_scan_job(profile=profile, source=source, reason=reason, dedupe_key=f"{source}:{profile}")

        profile = str(job.get("profile") or "full")
        running_job = mark_scanning(profile, job)
        queue_full_followup = False
        try:
            payload = run_full_scan(
                profile=profile,
                job=running_job,
                progress_callback=lambda **kwargs: push_progress_state(
                    running_job,
                    payload_patch={
                        "scan_started": running_job.get("started_at") or now_iso(),
                        "scan_profile": profile,
                    },
                    **kwargs,
                ),
            )
            previous = STATE.read()
            payload = merge_partial_with_previous(payload, previous)
            payload = refresh_derived_views(payload)
            payload["scan_failures"] = 0
            payload["current_job"] = _current_job_snapshot()
            payload["job_queue"] = _queued_jobs_snapshot()
            payload["job_history"] = _job_history_snapshot()
            payload["snapshot_path"] = STATE_SNAPSHOT_PATH
            if not payload.get("last_success_scan"):
                payload["last_success_scan"] = payload.get("last_scan")
            if previous.get("timeframes") and payload.get("status") == "partial" and previous.get("last_success_scan"):
                payload["last_success_scan"] = previous.get("last_success_scan") or payload.get("last_scan")
            if profile == "bootstrap":
                payload["bootstrap_complete"] = False
                warnings = list(payload.get("warnings") or [])
                warnings.append("Bootstrap tarama bitti; derin tarama otomatik kuyruğa alındı.")
                payload["warnings"] = warnings[:20]
                queue_full_followup = True
            else:
                payload["bootstrap_complete"] = True
            STATE.update(payload)
            _finish_job(running_job, status="completed")
        except Exception as exc:
            current = STATE.read()
            had_rows = any(current.get("timeframes", {}).values())
            current.update(
                {
                    "status": "stale" if had_rows else "error",
                    "error": str(exc),
                    "last_scan": now_iso(),
                    "stale_timeframes": list((current.get("timeframes") or {}).keys()) if had_rows else [],
                    "scan_failures": int(current.get("scan_failures", 0)) + 1,
                    "scan_profile": profile,
                    "scan_progress": _build_scan_progress(
                        running_job,
                        phase="failed",
                        percent=100.0,
                        message=f"Tarama hata verdi: {exc}",
                    ),
                    "current_job": _current_job_snapshot(),
                    "job_queue": _queued_jobs_snapshot(),
                    "job_history": _job_history_snapshot(),
                    "snapshot_path": STATE_SNAPSHOT_PATH,
                }
            )
            if not current.get("warnings"):
                current["warnings"] = []
            current["warnings"] = (current.get("warnings") or [])[:19] + [f"scan error: {exc}"]
            STATE.update(current)
            _finish_job(running_job, status="failed", error=str(exc))

        if queue_full_followup:
            pending_job = _make_scan_job(
                profile="full",
                source="followup",
                reason="Bootstrap sonrası derin tarama",
                dedupe_key="followup:full",
            )
            continue

        next_manual = _dequeue_scan_job(timeout=max(5, SCAN_INTERVAL_SECONDS))
        if next_manual is not None:
            pending_job = next_manual

def start_scan_thread_if_needed() -> None:
    global SCAN_THREAD
    with THREAD_GUARD:
        if SCAN_THREAD is None or not SCAN_THREAD.is_alive():
            STOP_EVENT.clear()
            SCAN_THREAD = threading.Thread(target=scan_loop, daemon=True, name="gate-scan-loop")
            SCAN_THREAD.start()




CONNECTOR_SECRETS_PATH = os.path.abspath(str(CONFIG.get("CONNECTOR_SECRETS_PATH", "connector_secrets.json")))
BOT_SETTINGS_PATH = os.path.abspath(str(CONFIG.get("BOT_SETTINGS_PATH", "bot_settings.json")))
BOT_STATE_PATH = os.path.abspath(str(CONFIG.get("BOT_STATE_PATH", "bot_state.json")))
PAPER_LEDGER_PATH = os.path.abspath(str(CONFIG.get("PAPER_LEDGER_PATH", "paper_trading_ledger.json")))

BOT_DEFAULT_STARTING_CASH_USDT = float(CONFIG.get("BOT_DEFAULT_STARTING_CASH_USDT", 1000.0))
BOT_DEFAULT_DECISION_INTERVAL_SECONDS = int(CONFIG.get("BOT_DEFAULT_DECISION_INTERVAL_SECONDS", max(240, SCAN_INTERVAL_SECONDS)))
BOT_DEFAULT_MAX_CANDIDATES = int(CONFIG.get("BOT_DEFAULT_MAX_CANDIDATES", 8))
BOT_DEFAULT_MAX_OPEN_POSITIONS = int(CONFIG.get("BOT_DEFAULT_MAX_OPEN_POSITIONS", 5))
BOT_DEFAULT_ORDER_QUOTE_USDT = float(CONFIG.get("BOT_DEFAULT_ORDER_QUOTE_USDT", 25.0))
BOT_DEFAULT_MIN_DECISION_SCORE = float(CONFIG.get("BOT_DEFAULT_MIN_DECISION_SCORE", 68.0))
BOT_DEFAULT_MIN_SELL_SCORE = float(CONFIG.get("BOT_DEFAULT_MIN_SELL_SCORE", 62.0))
BOT_DEFAULT_COOLDOWN_MINUTES = int(CONFIG.get("BOT_DEFAULT_COOLDOWN_MINUTES", 45))
BOT_DEFAULT_MAX_ORDERS_PER_CYCLE = int(CONFIG.get("BOT_DEFAULT_MAX_ORDERS_PER_CYCLE", 2))
BOT_STALE_SCAN_AFTER_SECONDS = int(CONFIG.get("BOT_STALE_SCAN_AFTER_SECONDS", max(360, SCAN_INTERVAL_SECONDS * 2)))
BOT_MAX_DECISION_HISTORY = int(CONFIG.get("BOT_MAX_DECISION_HISTORY", 120))
BOT_MAX_ORDER_HISTORY = int(CONFIG.get("BOT_MAX_ORDER_HISTORY", 200))
BOT_LOOP_SLEEP_SECONDS = float(CONFIG.get("BOT_LOOP_SLEEP_SECONDS", 2.0))

OPENAI_MODEL_SPEC = {
    "provider": "openai",
    "label": "OpenAI GPT-5.2 Pro",
    "model": str(CONFIG.get("OPENAI_FIXED_MODEL", "gpt-5.2-pro")).strip() or "gpt-5.2-pro",
}
ANTHROPIC_MODEL_SPEC = {
    "provider": "anthropic",
    "label": "Anthropic Claude Sonnet 4",
    "model": str(CONFIG.get("ANTHROPIC_FIXED_MODEL", "claude-sonnet-4-20250514")).strip() or "claude-sonnet-4-20250514",
}
FIXED_LLM_MODELS = {
    "openai": OPENAI_MODEL_SPEC,
    "anthropic": ANTHROPIC_MODEL_SPEC,
}
ALLOWED_LLM_ACTIONS = {"BUY", "SELL", "HOLD", "WAIT"}


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def _read_json_file(path: str, default: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception:
        return copy.deepcopy(default)


def _write_json_file(path: str, payload: Any) -> None:
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sanitize_for_json(payload), f, ensure_ascii=False, indent=2)


def _mask_secret(value: str, keep: int = 4) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    if len(value) <= keep * 2:
        return value[:keep] + "…" if len(value) > keep else "•" * len(value)
    return f"{value[:keep]}…{value[-keep:]}"


def _trim_history(items: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    if limit <= 0:
        return list(items or [])
    return list(items or [])[-limit:]


def _default_connector_bundle() -> Dict[str, Any]:
    return {
        "gate": {
            "api_key": "",
            "api_secret": "",
            "base_url": str(CONFIG.get("GATE_PRIVATE_BASE_URL", "https://api.gateio.ws/api/v4")).strip() or "https://api.gateio.ws/api/v4",
            "account_mode": "unified",
            "connected": False,
            "last_test_at": None,
            "last_error": None,
        },
        "openai": {
            "api_key": "",
            "connected": False,
            "last_test_at": None,
            "last_error": None,
            **OPENAI_MODEL_SPEC,
        },
        "anthropic": {
            "api_key": "",
            "connected": False,
            "last_test_at": None,
            "last_error": None,
            **ANTHROPIC_MODEL_SPEC,
        },
        "llm_selection_mode": "single",
        "single_provider": "openai",
        "updated_at": None,
    }


def _normalize_connector_bundle(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = _default_connector_bundle()
    if isinstance(payload, dict):
        for key in ("gate", "openai", "anthropic"):
            if isinstance(payload.get(key), dict):
                base[key].update(payload.get(key) or {})
        for key in ("llm_selection_mode", "single_provider", "updated_at"):
            if key in payload:
                base[key] = payload.get(key)
    selection_mode = str(base.get("llm_selection_mode") or "single").strip().lower()
    if selection_mode not in {"single", "dual"}:
        selection_mode = "single"
    single_provider = str(base.get("single_provider") or "openai").strip().lower()
    if single_provider not in {"openai", "anthropic"}:
        single_provider = "openai"

    gate = base["gate"]
    gate["base_url"] = str(gate.get("base_url") or "https://api.gateio.ws/api/v4").strip() or "https://api.gateio.ws/api/v4"
    gate["account_mode"] = str(gate.get("account_mode") or "unified").strip().lower()
    if gate["account_mode"] not in {"spot", "unified"}:
        gate["account_mode"] = "unified"
    for provider in ("openai", "anthropic"):
        model_spec = FIXED_LLM_MODELS[provider]
        base[provider]["provider"] = provider
        base[provider]["label"] = model_spec["label"]
        base[provider]["model"] = model_spec["model"]
        base[provider]["api_key"] = str(base[provider].get("api_key") or "").strip()

    base["llm_selection_mode"] = selection_mode
    base["single_provider"] = single_provider
    return sanitize_for_json(base)


def load_connector_bundle() -> Dict[str, Any]:
    return _normalize_connector_bundle(_read_json_file(CONNECTOR_SECRETS_PATH, {}))


def save_connector_bundle(payload: Dict[str, Any]) -> Dict[str, Any]:
    bundle = _normalize_connector_bundle(payload)
    bundle["updated_at"] = now_iso()
    _write_json_file(CONNECTOR_SECRETS_PATH, bundle)
    return bundle


def connector_public_view(bundle: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    bundle = _normalize_connector_bundle(bundle or load_connector_bundle())
    public_bundle = copy.deepcopy(bundle)
    public_bundle["gate"]["api_key_masked"] = _mask_secret(public_bundle["gate"].get("api_key"))
    public_bundle["gate"]["has_secret"] = bool(public_bundle["gate"].get("api_secret"))
    public_bundle["gate"].pop("api_secret", None)
    public_bundle["gate"].pop("api_key", None)
    for provider in ("openai", "anthropic"):
        public_bundle[provider]["api_key_masked"] = _mask_secret(public_bundle[provider].get("api_key"))
        public_bundle[provider]["has_key"] = bool(public_bundle[provider].get("api_key"))
        public_bundle[provider].pop("api_key", None)
    return sanitize_for_json(public_bundle)


def _default_bot_settings() -> Dict[str, Any]:
    runtime = get_runtime_settings()
    return {
        "enabled": False,
        "execution_mode": "paper",
        "llm_selection_mode": "single",
        "single_provider": "openai",
        "pair_scan_mode": runtime.get("pair_scan_mode", "auto"),
        "pair_scan_limit": runtime.get("pair_scan_limit", DEFAULT_PAIR_SCAN_LIMIT),
        "decision_interval_seconds": BOT_DEFAULT_DECISION_INTERVAL_SECONDS,
        "max_candidates": BOT_DEFAULT_MAX_CANDIDATES,
        "order_quote_usdt": BOT_DEFAULT_ORDER_QUOTE_USDT,
        "max_open_positions": BOT_DEFAULT_MAX_OPEN_POSITIONS,
        "max_orders_per_cycle": BOT_DEFAULT_MAX_ORDERS_PER_CYCLE,
        "min_decision_score": BOT_DEFAULT_MIN_DECISION_SCORE,
        "min_sell_score": BOT_DEFAULT_MIN_SELL_SCORE,
        "cooldown_minutes": BOT_DEFAULT_COOLDOWN_MINUTES,
        "starting_cash_usdt": BOT_DEFAULT_STARTING_CASH_USDT,
        "gate_account_mode": "unified",
        "auto_scan": True,
        "updated_at": None,
    }


def _normalize_bot_settings(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = _default_bot_settings()
    if isinstance(payload, dict):
        for key in base.keys():
            if key in payload:
                base[key] = payload.get(key)

    base["enabled"] = safe_bool(base.get("enabled"), False)
    execution_mode = str(base.get("execution_mode") or "paper").strip().lower()
    if execution_mode not in {"paper", "shadow", "live"}:
        execution_mode = "paper"
    if COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING and execution_mode == "live":
        execution_mode = COLAB_FORCE_EXECUTION_MODE
    base["execution_mode"] = execution_mode
    base["colab_test_mode"] = bool(COLAB_TEST_MODE)
    base["live_locked"] = bool(COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING)
    base["live_locked_reason"] = "Colab test profilinde canlı Gate emri kapalı." if base["live_locked"] else None
    base["execution_mode_options"] = ["paper", "shadow"] if base["live_locked"] else ["paper", "shadow", "live"]

    llm_selection_mode = str(base.get("llm_selection_mode") or "single").strip().lower()
    if llm_selection_mode not in {"single", "dual"}:
        llm_selection_mode = "single"
    base["llm_selection_mode"] = llm_selection_mode

    single_provider = str(base.get("single_provider") or "openai").strip().lower()
    if single_provider not in {"openai", "anthropic"}:
        single_provider = "openai"
    base["single_provider"] = single_provider

    pair_scan_mode = str(base.get("pair_scan_mode") or "auto").strip().lower()
    if pair_scan_mode not in {"auto", "manual", "all"}:
        pair_scan_mode = "auto"
    base["pair_scan_mode"] = pair_scan_mode
    base["pair_scan_limit"] = int(max(0, min(int(safe_float(base.get("pair_scan_limit"), DEFAULT_PAIR_SCAN_LIMIT)), PAIR_SCAN_LIMIT_MAX)))
    base["decision_interval_seconds"] = int(max(60, min(int(safe_float(base.get("decision_interval_seconds"), BOT_DEFAULT_DECISION_INTERVAL_SECONDS)), 3600)))
    base["max_candidates"] = int(max(3, min(int(safe_float(base.get("max_candidates"), BOT_DEFAULT_MAX_CANDIDATES)), 20)))
    base["order_quote_usdt"] = round(max(5.0, safe_float(base.get("order_quote_usdt"), BOT_DEFAULT_ORDER_QUOTE_USDT)), 4)
    base["max_open_positions"] = int(max(1, min(int(safe_float(base.get("max_open_positions"), BOT_DEFAULT_MAX_OPEN_POSITIONS)), 30)))
    base["max_orders_per_cycle"] = int(max(1, min(int(safe_float(base.get("max_orders_per_cycle"), BOT_DEFAULT_MAX_ORDERS_PER_CYCLE)), 10)))
    base["min_decision_score"] = round(clip(safe_float(base.get("min_decision_score"), BOT_DEFAULT_MIN_DECISION_SCORE), 40.0, 95.0), 2)
    base["min_sell_score"] = round(clip(safe_float(base.get("min_sell_score"), BOT_DEFAULT_MIN_SELL_SCORE), 40.0, 95.0), 2)
    base["cooldown_minutes"] = int(max(0, min(int(safe_float(base.get("cooldown_minutes"), BOT_DEFAULT_COOLDOWN_MINUTES)), 1440)))
    base["starting_cash_usdt"] = round(max(50.0, safe_float(base.get("starting_cash_usdt"), BOT_DEFAULT_STARTING_CASH_USDT)), 4)
    base["gate_account_mode"] = str(base.get("gate_account_mode") or "unified").strip().lower()
    if base["gate_account_mode"] not in {"spot", "unified"}:
        base["gate_account_mode"] = "unified"
    base["auto_scan"] = safe_bool(base.get("auto_scan"), True)
    return sanitize_for_json(base)


def load_bot_settings() -> Dict[str, Any]:
    return _normalize_bot_settings(_read_json_file(BOT_SETTINGS_PATH, {}))


def save_bot_settings(payload: Dict[str, Any]) -> Dict[str, Any]:
    settings = _normalize_bot_settings(payload)
    settings["updated_at"] = now_iso()
    _write_json_file(BOT_SETTINGS_PATH, settings)
    return settings


def _default_paper_ledger(settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    settings = _normalize_bot_settings(settings or load_bot_settings())
    return {
        "cash_usdt": round(max(50.0, safe_float(settings.get("starting_cash_usdt"), BOT_DEFAULT_STARTING_CASH_USDT)), 4),
        "positions": {},
        "closed_trades": [],
        "last_updated_at": None,
    }


def _normalize_paper_ledger(payload: Optional[Dict[str, Any]] = None, settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = _default_paper_ledger(settings=settings)
    if isinstance(payload, dict):
        if "cash_usdt" in payload:
            base["cash_usdt"] = round(max(0.0, safe_float(payload.get("cash_usdt"), base["cash_usdt"])), 8)
        if isinstance(payload.get("positions"), dict):
            for pair, row in payload.get("positions", {}).items():
                pair_name = str(pair or "").upper().strip()
                if not pair_name:
                    continue
                base["positions"][pair_name] = {
                    "pair": pair_name,
                    "qty": round(max(0.0, safe_float((row or {}).get("qty"), 0.0)), 10),
                    "avg_entry": round(max(0.0, safe_float((row or {}).get("avg_entry"), 0.0)), 10),
                    "quote_spent": round(max(0.0, safe_float((row or {}).get("quote_spent"), 0.0)), 10),
                    "opened_at": (row or {}).get("opened_at"),
                    "last_action_at": (row or {}).get("last_action_at"),
                    "provider": (row or {}).get("provider"),
                }
        if isinstance(payload.get("closed_trades"), list):
            base["closed_trades"] = list(payload.get("closed_trades") or [])[-BOT_MAX_ORDER_HISTORY:]
        if payload.get("last_updated_at"):
            base["last_updated_at"] = payload.get("last_updated_at")
    return sanitize_for_json(base)


def load_paper_ledger(settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _normalize_paper_ledger(_read_json_file(PAPER_LEDGER_PATH, {}), settings=settings)


def save_paper_ledger(payload: Dict[str, Any], settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    ledger = _normalize_paper_ledger(payload, settings=settings)
    ledger["last_updated_at"] = now_iso()
    _write_json_file(PAPER_LEDGER_PATH, ledger)
    return ledger


class BotStateStore:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.payload = self._load_initial()

    def _default(self) -> Dict[str, Any]:
        settings = load_bot_settings()
        return {
            "status": "idle",
            "message": "Kurulum bekleniyor",
            "last_cycle_at": None,
            "last_cycle_reference": None,
            "last_scan_seen": None,
            "last_error": None,
            "active_models": [],
            "connectors": connector_public_view(),
            "settings": settings,
            "portfolio": {
                "mode": settings.get("execution_mode", "paper"),
                "cash_usdt": safe_float(load_paper_ledger(settings).get("cash_usdt"), settings.get("starting_cash_usdt", BOT_DEFAULT_STARTING_CASH_USDT)),
                "positions": [],
                "closed_trades": [],
                "equity_estimate_usdt": None,
            },
            "decision_history": [],
            "order_history": [],
            "stats": {
                "cycles": 0,
                "orders": 0,
                "last_order_at": None,
                "last_decision_at": None,
            },
        }

    def _load_initial(self) -> Dict[str, Any]:
        base = self._default()
        saved = _read_json_file(BOT_STATE_PATH, {})
        if isinstance(saved, dict):
            for key in ("status", "message", "last_cycle_at", "last_cycle_reference", "last_scan_seen", "last_error", "active_models", "connectors", "settings", "portfolio", "decision_history", "order_history", "stats"):
                if key in saved:
                    base[key] = saved.get(key)
        base["settings"] = _normalize_bot_settings(base.get("settings"))
        base["connectors"] = connector_public_view(load_connector_bundle())
        base["decision_history"] = _trim_history(list(base.get("decision_history") or []), BOT_MAX_DECISION_HISTORY)
        base["order_history"] = _trim_history(list(base.get("order_history") or []), BOT_MAX_ORDER_HISTORY)
        return sanitize_for_json(base)

    def update(self, patch: Dict[str, Any]) -> None:
        with self.lock:
            current = copy.deepcopy(self.payload)
            current.update(sanitize_for_json(patch))
            current["connectors"] = connector_public_view(load_connector_bundle())
            current["settings"] = _normalize_bot_settings(current.get("settings") or load_bot_settings())
            current["decision_history"] = _trim_history(list(current.get("decision_history") or []), BOT_MAX_DECISION_HISTORY)
            current["order_history"] = _trim_history(list(current.get("order_history") or []), BOT_MAX_ORDER_HISTORY)
            self.payload = current
            snapshot = copy.deepcopy(self.payload)
        _write_json_file(BOT_STATE_PATH, snapshot)

    def append_decisions(self, records: List[Dict[str, Any]]) -> None:
        if not records:
            return
        with self.lock:
            payload = copy.deepcopy(self.payload)
            history = list(payload.get("decision_history") or [])
            history.extend(sanitize_for_json(records))
            payload["decision_history"] = _trim_history(history, BOT_MAX_DECISION_HISTORY)
            stats = dict(payload.get("stats") or {})
            stats["last_decision_at"] = now_iso()
            payload["stats"] = stats
            self.payload = payload
            snapshot = copy.deepcopy(self.payload)
        _write_json_file(BOT_STATE_PATH, snapshot)

    def append_orders(self, records: List[Dict[str, Any]]) -> None:
        if not records:
            return
        with self.lock:
            payload = copy.deepcopy(self.payload)
            history = list(payload.get("order_history") or [])
            history.extend(sanitize_for_json(records))
            payload["order_history"] = _trim_history(history, BOT_MAX_ORDER_HISTORY)
            stats = dict(payload.get("stats") or {})
            stats["orders"] = int(safe_float(stats.get("orders"), 0)) + len(records)
            stats["last_order_at"] = now_iso()
            payload["stats"] = stats
            self.payload = payload
            snapshot = copy.deepcopy(self.payload)
        _write_json_file(BOT_STATE_PATH, snapshot)

    def read(self) -> Dict[str, Any]:
        with self.lock:
            return copy.deepcopy(self.payload)


BOT_STATE = BotStateStore()
BOT_THREAD_GUARD = threading.Lock()
BOT_THREAD: Optional[threading.Thread] = None


class GatePrivateClient:
    def __init__(self, api_key: str, api_secret: str, base_url: str, account_mode: str = "unified") -> None:
        self.api_key = str(api_key or "").strip()
        self.api_secret = str(api_secret or "").strip()
        if not self.api_key or not self.api_secret:
            raise RuntimeError("Gate API anahtar bilgileri eksik.")
        base_url = str(base_url or "https://api.gateio.ws/api/v4").strip().rstrip("/")
        if base_url.endswith("/api/v4"):
            self.host = base_url[:-7]
            self.prefix = "/api/v4"
        else:
            self.host = base_url
            self.prefix = "/api/v4"
        self.account_mode = "unified" if str(account_mode or "unified").strip().lower() not in {"spot", "unified"} else str(account_mode).strip().lower()
        self.session = build_session()

    def _sign_headers(self, method: str, path: str, query_string: str = "", body: str = "") -> Dict[str, str]:
        timestamp = str(int(time.time()))
        body_hash = hashlib.sha512((body or "").encode("utf-8")).hexdigest()
        sign_payload = f"{method.upper()}\n{self.prefix}{path}\n{query_string}\n{body_hash}\n{timestamp}"
        signature = hmac.new(self.api_secret.encode("utf-8"), sign_payload.encode("utf-8"), hashlib.sha512).hexdigest()
        return {
            "KEY": self.api_key,
            "Timestamp": timestamp,
            "SIGN": signature,
        }

    def _request(self, method: str, path: str, params: Optional[Dict[str, Any]] = None, payload: Optional[Any] = None) -> Any:
        params = {k: v for k, v in (params or {}).items() if v not in ("", None)}
        query_string = urlencode(sorted(params.items()), doseq=True)
        body = ""
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        headers = dict(HEADERS)
        headers.update(self._sign_headers(method, path, query_string=query_string, body=body))
        url = f"{self.host}{self.prefix}{path}"
        response = self.session.request(
            method.upper(),
            url,
            params=params or None,
            data=body if body else None,
            headers=headers,
            timeout=max(REQUEST_TIMEOUT, 20),
        )
        if response.status_code >= 400:
            detail = response.text[:600]
            raise RuntimeError(f"Gate private {method.upper()} {path} failed ({response.status_code}): {detail}")
        if not response.text:
            return {}
        return response.json()

    def list_spot_accounts(self, currency: Optional[str] = None) -> List[Dict[str, Any]]:
        payload = self._request("GET", "/spot/accounts", params={"currency": currency} if currency else {})
        return payload if isinstance(payload, list) else []

    def create_market_order(self, pair: str, side: str, quote_amount: Optional[float] = None, base_amount: Optional[float] = None, slippage: float = 0.03) -> Dict[str, Any]:
        if COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING:
            raise RuntimeError("Colab test modu canlı Gate emirlerini kilitledi. Paper veya shadow modunu kullan.")
        side = str(side or "").strip().lower()
        if side not in {"buy", "sell"}:
            raise RuntimeError("Sadece buy/sell desteklenir.")
        body: Dict[str, Any] = {
            "currency_pair": str(pair or "").upper().strip(),
            "type": "market",
            "account": self.account_mode,
            "side": side,
            "text": f"t-aibot{uuid.uuid4().hex[:20]}",
            "slippage": f"{max(0.0, min(safe_float(slippage, 0.03), 0.20)):.4f}",
            "time_in_force": "ioc",
        }
        if side == "buy":
            amount = round(max(0.0, safe_float(quote_amount, 0.0)), 6)
            if amount <= 0:
                raise RuntimeError("Buy emri için quote tutarı gerekli.")
            body["amount"] = f"{amount:.6f}"
        else:
            amount = round(max(0.0, safe_float(base_amount, 0.0)), 10)
            if amount <= 0:
                raise RuntimeError("Sell emri için base miktarı gerekli.")
            body["amount"] = f"{amount:.10f}".rstrip("0").rstrip(".")
        payload = self._request("POST", "/spot/orders", payload=body)
        return payload if isinstance(payload, dict) else {"raw": payload}


def _build_live_client(bundle: Optional[Dict[str, Any]] = None) -> GatePrivateClient:
    bundle = _normalize_connector_bundle(bundle or load_connector_bundle())
    gate = bundle.get("gate") or {}
    return GatePrivateClient(
        api_key=gate.get("api_key") or "",
        api_secret=gate.get("api_secret") or "",
        base_url=gate.get("base_url") or "https://api.gateio.ws/api/v4",
        account_mode=gate.get("account_mode") or load_bot_settings().get("gate_account_mode", "unified"),
    )


def _extract_openai_text(payload: Dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str) and payload.get("output_text"):
        return str(payload.get("output_text"))
    texts: List[str] = []
    for item in payload.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        for block in item.get("content", []) or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") in {"output_text", "text"} and block.get("text"):
                texts.append(str(block.get("text")))
    return "\n".join([t for t in texts if t]).strip()


def _extract_anthropic_text(payload: Dict[str, Any]) -> str:
    texts: List[str] = []
    for block in payload.get("content", []) or []:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text") or ""))
    return "\n".join([t for t in texts if t]).strip()


def _balanced_json_slice(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start: idx + 1]
    return None


def _extract_json_payload(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
        raw = raw.strip()
    candidates = [raw]
    balanced = _balanced_json_slice(raw)
    if balanced and balanced not in candidates:
        candidates.append(balanced)
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    raise RuntimeError("LLM yanıtı JSON olarak çözülemedi.")


def _normalize_llm_output(provider: str, payload: Dict[str, Any], settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    settings = _normalize_bot_settings(settings or load_bot_settings())
    data = payload if isinstance(payload, dict) else {}
    actions: List[Dict[str, Any]] = []
    seen_pairs: set[str] = set()
    for item in data.get("actions", []) or []:
        if not isinstance(item, dict):
            continue
        pair = str(item.get("pair") or "").upper().strip()
        if not pair or pair in seen_pairs:
            continue
        action = str(item.get("action") or "WAIT").strip().upper()
        if action not in ALLOWED_LLM_ACTIONS:
            action = "WAIT"
        actions.append(
            sanitize_for_json(
                {
                    "pair": pair,
                    "action": action,
                    "score": round(clip(safe_float(item.get("score"), 0.0), 0.0, 100.0), 2),
                    "confidence": round(clip(safe_float(item.get("confidence"), 0.0), 0.0, 100.0), 2),
                    "allocation_usdt": round(max(0.0, safe_float(item.get("allocation_usdt"), settings.get("order_quote_usdt", BOT_DEFAULT_ORDER_QUOTE_USDT))), 4),
                    "size_pct": round(clip(safe_float(item.get("size_pct"), 100.0), 0.0, 100.0), 2),
                    "reasoning": str(item.get("reasoning") or item.get("rationale") or "")[:600],
                    "risk_flags": list(item.get("risk_flags") or [])[:6],
                    "provider": provider,
                }
            )
        )
        seen_pairs.add(pair)
    return sanitize_for_json(
        {
            "provider": provider,
            "portfolio_bias": str(data.get("portfolio_bias") or "balanced"),
            "summary": str(data.get("summary") or "")[:1000],
            "actions": actions,
            "global_risk_score": round(clip(safe_float(data.get("global_risk_score"), 50.0), 0.0, 100.0), 2),
        }
    )


def _call_openai_model(api_key: str, system_prompt: str, user_prompt: str, model: Optional[str] = None) -> Dict[str, Any]:
    body = {
        "model": model or OPENAI_MODEL_SPEC["model"],
        "instructions": system_prompt,
        "input": user_prompt,
        "max_output_tokens": 1800,
        "reasoning": {"effort": "high"},
    }
    response = requests.post(
        "https://api.openai.com/v1/responses",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=180,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"OpenAI hata {response.status_code}: {response.text[:500]}")
    payload = response.json()
    text = _extract_openai_text(payload)
    data = _extract_json_payload(text)
    return _normalize_llm_output("openai", data)


def _call_anthropic_model(api_key: str, system_prompt: str, user_prompt: str, model: Optional[str] = None) -> Dict[str, Any]:
    body = {
        "model": model or ANTHROPIC_MODEL_SPEC["model"],
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
        "max_tokens": 1800,
    }
    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json=body,
        timeout=180,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Anthropic hata {response.status_code}: {response.text[:500]}")
    payload = response.json()
    text = _extract_anthropic_text(payload)
    data = _extract_json_payload(text)
    return _normalize_llm_output("anthropic", data)


def _llm_system_prompt() -> str:
    return (
        "Sen Gate.io USDT spot market için çalışan otonom yürütme komitesisin. "
        "Yalnızca spot long stratejisi uygularsın; short, kaldıraç, margin veya türev emir önerme. "
        "Cevabın sadece geçerli JSON olmalı. JSON şeması: "
        "{\"portfolio_bias\":\"risk-on|balanced|defensive\","
        "\"summary\":\"kısa özet\","
        "\"global_risk_score\":0,"
        "\"actions\":[{\"pair\":\"BTC_USDT\",\"action\":\"BUY|SELL|HOLD|WAIT\",\"score\":0,\"confidence\":0,"
        "\"allocation_usdt\":0,\"size_pct\":100,\"reasoning\":\"...\",\"risk_flags\":[\"...\"]}]}. "
        "Kurallar: "
        "1) BUY için likidite zayıf, hazard yüksek, trade_status aktif değil veya ST risk bayrağı varsa BUY verme. "
        "2) SELL yalnızca elde zaten pozisyon varsa anlamlıdır; SELL görürsen boyutu size_pct ile belirt. "
        "3) HOLD mevcut pozisyon korunacaksa, WAIT ise yeni işlem açma/çıkma. "
        "4) Maksimum açık pozisyon ve bütçe kurallarına saygı göster. "
        "5) Belirsizlik yüksekse WAIT veya HOLD tercih et. "
        "6) Piyasa genişliği defansifse agresif BUY sayısını azalt. "
        "7) Her pair için yalnızca bir aksiyon yaz."
    )


def _latest_price_map(full_state: Dict[str, Any]) -> Dict[str, float]:
    price_map: Dict[str, float] = {}
    for tf, rows in (full_state.get("timeframes") or {}).items():
        for row in rows or []:
            pair = str(row.get("pair") or "").upper().strip()
            price = max(0.0, safe_float(row.get("last_close"), 0.0))
            if pair and price > 0:
                price_map[pair] = price
    return price_map


def _row_lookup(full_state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for row in full_state.get("consensus") or []:
        pair = str(row.get("pair") or "").upper().strip()
        if pair:
            lookup[pair] = row
    return lookup


def _market_regime_snapshot(full_state: Dict[str, Any]) -> Dict[str, Any]:
    regime = (full_state.get("market_regime") or {}) if isinstance(full_state, dict) else {}
    if isinstance(regime, dict):
        return sanitize_for_json(regime)
    return {}


def _candidate_from_row(row: Dict[str, Any], market_regime: Dict[str, Any], position: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    anchor_tf = str(row.get("anchor_timeframe") or "1h")
    tf_rows = row.get("timeframe_rows") or {}
    anchor = tf_rows.get(anchor_tf) or next(iter(tf_rows.values()), {}) or {}
    opportunity = safe_float(row.get("consensus_score"), 0.0)
    hazard = safe_float(row.get("hazard_score"), 50.0)
    liquidity = safe_float(row.get("liquidity_score"), 50.0)
    resilience = safe_float(row.get("resilience_score"), 50.0)
    trend_quality = safe_float(row.get("trend_quality"), 50.0)
    q_prob = safe_float(row.get("q_prob"), 50.0)
    followthrough = safe_float(anchor.get("followthrough_score"), 50.0)
    durability = safe_float(anchor.get("durability_score"), 50.0)
    fragility = safe_float(anchor.get("fragility_score"), 50.0)
    stealth = safe_float(anchor.get("stealth_accum_score"), 50.0)
    bullish_conviction = safe_float(anchor.get("bullish_conviction"), 50.0)
    bearish_conviction = safe_float(anchor.get("bearish_conviction"), 50.0)
    book_imbalance = safe_float(anchor.get("book_imbalance"), 0.0)
    breadth_mode = str((market_regime or {}).get("regime") or "balanced").strip().lower()
    regime_fit = 55.0
    label = str(row.get("consensus_label") or "KARMA")
    if breadth_mode == "trend" and label in {"KONSENSÜS LİDER", "KONSENSÜS UZUN", "YAPILANMA"}:
        regime_fit = 78.0
    elif breadth_mode == "defensive" and label in {"AYI BASKISI", "UZAK DUR"}:
        regime_fit = 82.0
    elif breadth_mode == "rotation":
        regime_fit = 68.0
    execution_readiness = clip(
        0.22 * opportunity
        + 0.10 * liquidity
        + 0.10 * resilience
        + 0.08 * q_prob
        + 0.08 * trend_quality
        + 0.08 * followthrough
        + 0.08 * durability
        + 0.06 * stealth
        + 0.05 * bullish_conviction
        + 0.04 * regime_fit
        - 0.10 * hazard
        - 0.09 * fragility,
        0.0,
        100.0,
    )
    microstructure_score = clip(
        50.0
        + 0.90 * book_imbalance
        + 0.22 * (stealth - 50.0)
        + 0.20 * (bullish_conviction - 50.0)
        - 0.18 * (bearish_conviction - 50.0),
        0.0,
        100.0,
    )
    trade_plan = {
        "side": anchor.get("plan_side"),
        "setup": anchor.get("plan_setup"),
        "entry_price_low": anchor.get("entry_price_low"),
        "entry_price_high": anchor.get("entry_price_high"),
        "stop_pct": anchor.get("stop_pct"),
        "target_1_pct": anchor.get("target_1_pct"),
        "target_2_pct": anchor.get("target_2_pct"),
        "playbook_brief": anchor.get("playbook_brief"),
    }
    return sanitize_for_json(
        {
            "pair": row.get("pair"),
            "base": row.get("base"),
            "base_name": row.get("base_name"),
            "trade_url": row.get("trade_url"),
            "held": bool(position),
            "position_qty": round(max(0.0, safe_float((position or {}).get("qty"), 0.0)), 10),
            "position_value_usdt": round(max(0.0, safe_float((position or {}).get("market_value_usdt"), 0.0)), 4),
            "avg_entry": round(max(0.0, safe_float((position or {}).get("avg_entry"), 0.0)), 10),
            "consensus_label": row.get("consensus_label"),
            "consensus_score": round(opportunity, 2),
            "bear_pressure": round(safe_float(row.get("bear_pressure"), 0.0), 2),
            "alignment_pct": round(safe_float(row.get("alignment_pct"), 0.0), 2),
            "coverage_pct": round(safe_float(row.get("coverage_pct"), 0.0), 2),
            "signal_score": round(safe_float(row.get("signal_score"), 0.0), 2),
            "confidence": round(safe_float(row.get("confidence"), 0.0), 2),
            "hazard_score": round(hazard, 2),
            "breakout_score": round(safe_float(row.get("breakout_score"), 0.0), 2),
            "bottom_score": round(safe_float(row.get("bottom_score"), 0.0), 2),
            "liquidity_score": round(liquidity, 2),
            "trend_quality": round(trend_quality, 2),
            "q_prob": round(q_prob, 2),
            "resilience_score": round(resilience, 2),
            "quality_score": round(safe_float(row.get("quality_score"), 0.0), 2),
            "followthrough_score": round(followthrough, 2),
            "durability_score": round(durability, 2),
            "fragility_score": round(fragility, 2),
            "stealth_accum_score": round(stealth, 2),
            "bullish_conviction": round(bullish_conviction, 2),
            "bearish_conviction": round(bearish_conviction, 2),
            "book_imbalance": round(book_imbalance, 2),
            "execution_readiness_score": round(execution_readiness, 2),
            "microstructure_score": round(microstructure_score, 2),
            "regime_fit_score": round(regime_fit, 2),
            "trade_status": anchor.get("trade_status"),
            "st_tag": int(safe_float(anchor.get("st_tag"), 0)),
            "pair_type": anchor.get("pair_type"),
            "anchor_timeframe": anchor_tf,
            "anchor_category": row.get("anchor_category"),
            "thesis_tags": list(row.get("thesis_tags") or [])[:6],
            "alert_flags": list(row.get("alert_flags") or [])[:6],
            "note": anchor.get("note") or row.get("anchor_note"),
            "trade_plan": trade_plan,
        }
    )


def _paper_positions_snapshot(ledger: Dict[str, Any], price_map: Dict[str, float]) -> Dict[str, Any]:
    positions: List[Dict[str, Any]] = []
    cash_usdt = round(max(0.0, safe_float(ledger.get("cash_usdt"), 0.0)), 4)
    equity = cash_usdt
    for pair, row in (ledger.get("positions") or {}).items():
        qty = max(0.0, safe_float((row or {}).get("qty"), 0.0))
        if qty <= 0:
            continue
        price = max(0.0, safe_float(price_map.get(pair), safe_float((row or {}).get("avg_entry"), 0.0)))
        market_value = price * qty
        equity += market_value
        avg_entry = max(0.0, safe_float((row or {}).get("avg_entry"), 0.0))
        pnl_pct = ((price / avg_entry) - 1.0) * 100.0 if avg_entry > 0 and price > 0 else 0.0
        positions.append(
            sanitize_for_json(
                {
                    "pair": pair,
                    "qty": round(qty, 10),
                    "avg_entry": round(avg_entry, 10),
                    "last_price": round(price, 10),
                    "market_value_usdt": round(market_value, 4),
                    "pnl_pct": round(pnl_pct, 2),
                    "opened_at": (row or {}).get("opened_at"),
                    "last_action_at": (row or {}).get("last_action_at"),
                    "provider": (row or {}).get("provider"),
                }
            )
        )
    positions = sorted(positions, key=lambda r: -safe_float(r.get("market_value_usdt"), 0.0))
    return sanitize_for_json(
        {
            "mode": "paper",
            "cash_usdt": cash_usdt,
            "positions": positions,
            "closed_trades": _trim_history(list(ledger.get("closed_trades") or []), BOT_MAX_ORDER_HISTORY),
            "equity_estimate_usdt": round(equity, 4),
        }
    )


def _live_positions_snapshot(bundle: Dict[str, Any], price_map: Dict[str, float]) -> Dict[str, Any]:
    client = _build_live_client(bundle)
    accounts = client.list_spot_accounts()
    positions: List[Dict[str, Any]] = []
    cash_usdt = 0.0
    for item in accounts or []:
        currency = str(item.get("currency") or "").upper().strip()
        available = max(0.0, safe_float(item.get("available"), 0.0))
        if available <= 0:
            continue
        if currency == "USDT":
            cash_usdt = round(available, 4)
            continue
        pair = f"{currency}_USDT"
        last_price = max(0.0, safe_float(price_map.get(pair), 0.0))
        market_value = last_price * available if last_price > 0 else 0.0
        if market_value < 2.0:
            continue
        positions.append(
            sanitize_for_json(
                {
                    "pair": pair,
                    "qty": round(available, 10),
                    "avg_entry": None,
                    "last_price": round(last_price, 10),
                    "market_value_usdt": round(market_value, 4),
                    "pnl_pct": None,
                    "opened_at": None,
                    "last_action_at": None,
                    "provider": "gate",
                }
            )
        )
    equity = cash_usdt + sum(max(0.0, safe_float(row.get("market_value_usdt"), 0.0)) for row in positions)
    return sanitize_for_json(
        {
            "mode": "live",
            "cash_usdt": round(cash_usdt, 4),
            "positions": sorted(positions, key=lambda r: -safe_float(r.get("market_value_usdt"), 0.0)),
            "closed_trades": [],
            "equity_estimate_usdt": round(equity, 4),
        }
    )


def _current_portfolio_snapshot(settings: Dict[str, Any], bundle: Dict[str, Any], price_map: Dict[str, float]) -> Dict[str, Any]:
    mode = str(settings.get("execution_mode") or "paper").strip().lower()
    if COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING and mode == "live":
        mode = COLAB_FORCE_EXECUTION_MODE
    if mode == "live":
        try:
            return _live_positions_snapshot(bundle, price_map)
        except Exception as exc:
            return sanitize_for_json(
                {
                    "mode": "live",
                    "cash_usdt": 0.0,
                    "positions": [],
                    "closed_trades": [],
                    "equity_estimate_usdt": None,
                    "error": str(exc),
                }
            )
    ledger = load_paper_ledger(settings)
    snapshot = _paper_positions_snapshot(ledger, price_map)
    if mode == "shadow":
        snapshot["mode"] = "shadow"
        snapshot["shadow_note"] = "Shadow mod: emir gönderilmez, paper ledger değiştirilmez; yalnızca olası kararlar kaydedilir."
    return sanitize_for_json(snapshot)


def _build_llm_context(settings: Dict[str, Any], bundle: Dict[str, Any]) -> Dict[str, Any]:
    full_state = STATE.read()
    health = STATE.read_health()
    summary = STATE.read_summary()
    if not summary.get("consensus"):
        raise RuntimeError("Henüz taranmış piyasa özeti yok.")
    price_map = _latest_price_map(full_state)
    row_lookup = _row_lookup(full_state)
    portfolio = _current_portfolio_snapshot(settings, bundle, price_map)
    held_positions = list(portfolio.get("positions") or [])
    market_regime = _market_regime_snapshot(full_state)
    held_lookup = {str(row.get("pair") or "").upper(): row for row in held_positions if str(row.get("pair") or "").upper()}

    candidates: List[Dict[str, Any]] = []
    seen_pairs: set[str] = set()

    for pair, position in held_lookup.items():
        row = row_lookup.get(pair)
        if row:
            candidates.append(_candidate_from_row(row, market_regime, position=position))
            seen_pairs.add(pair)

    bullish_rows = [
        row for row in (full_state.get("consensus") or [])
        if str(row.get("consensus_label") or "") in {"KONSENSÜS LİDER", "KONSENSÜS UZUN", "YAPILANMA", "ERKEN TOPARLANMA"}
        and safe_float(row.get("consensus_score"), 0.0) >= max(55.0, safe_float(settings.get("min_decision_score"), BOT_DEFAULT_MIN_DECISION_SCORE) - 8.0)
        and safe_float(row.get("hazard_score"), 100.0) < 75.0
    ]
    bearish_rows = [
        row for row in (full_state.get("consensus") or [])
        if str(row.get("consensus_label") or "") in {"AYI BASKISI", "UZAK DUR"}
        or safe_float(row.get("bear_pressure"), 0.0) >= 60.0
        or safe_float(row.get("hazard_score"), 0.0) >= 75.0
    ]

    for row in bullish_rows:
        pair = str(row.get("pair") or "").upper().strip()
        if not pair or pair in seen_pairs:
            continue
        candidates.append(_candidate_from_row(row, market_regime, position=held_lookup.get(pair)))
        seen_pairs.add(pair)
        if len(candidates) >= int(settings.get("max_candidates", BOT_DEFAULT_MAX_CANDIDATES)):
            break

    if len(candidates) < int(settings.get("max_candidates", BOT_DEFAULT_MAX_CANDIDATES)):
        for row in bearish_rows:
            pair = str(row.get("pair") or "").upper().strip()
            if not pair or pair in seen_pairs:
                continue
            candidates.append(_candidate_from_row(row, market_regime, position=held_lookup.get(pair)))
            seen_pairs.add(pair)
            if len(candidates) >= int(settings.get("max_candidates", BOT_DEFAULT_MAX_CANDIDATES)):
                break

    return sanitize_for_json(
        {
            "generated_at": now_iso(),
            "scan_health": {
                "status": health.get("status"),
                "last_success_scan": health.get("last_success_scan"),
                "scan_profile": health.get("scan_profile"),
                "effective_universe_size": health.get("effective_universe_size"),
                "data_age_sec": health.get("data_age_sec"),
            },
            "market_regime": market_regime,
            "portfolio": portfolio,
            "candidates": candidates[: int(settings.get("max_candidates", BOT_DEFAULT_MAX_CANDIDATES))],
            "settings": {
                "execution_mode": settings.get("execution_mode"),
                "max_open_positions": settings.get("max_open_positions"),
                "order_quote_usdt": settings.get("order_quote_usdt"),
                "min_decision_score": settings.get("min_decision_score"),
                "min_sell_score": settings.get("min_sell_score"),
            },
        }
    )


def _build_llm_prompt(context: Dict[str, Any]) -> str:
    return json.dumps(context, ensure_ascii=False, indent=2)


def _active_provider_specs(settings: Dict[str, Any], bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    mode = str(settings.get("llm_selection_mode") or bundle.get("llm_selection_mode") or "single").strip().lower()
    single_provider = str(settings.get("single_provider") or bundle.get("single_provider") or "openai").strip().lower()
    providers: List[str]
    if mode == "dual":
        providers = ["openai", "anthropic"]
    else:
        providers = [single_provider if single_provider in {"openai", "anthropic"} else "openai"]

    specs: List[Dict[str, Any]] = []
    for provider in providers:
        data = bundle.get(provider) or {}
        api_key = str(data.get("api_key") or "").strip()
        if not api_key:
            continue
        spec = {
            "provider": provider,
            "api_key": api_key,
            "label": data.get("label") or FIXED_LLM_MODELS[provider]["label"],
            "model": data.get("model") or FIXED_LLM_MODELS[provider]["model"],
        }
        specs.append(spec)
    return specs


def _mock_llm_committee(context: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    actions: List[Dict[str, Any]] = []
    min_buy = safe_float(settings.get("min_decision_score"), BOT_DEFAULT_MIN_DECISION_SCORE)
    min_sell = safe_float(settings.get("min_sell_score"), BOT_DEFAULT_MIN_SELL_SCORE)
    order_quote = min(
        safe_float(settings.get("order_quote_usdt"), BOT_DEFAULT_ORDER_QUOTE_USDT),
        COLAB_MAX_ORDER_QUOTE_USDT if COLAB_TEST_MODE else safe_float(settings.get("order_quote_usdt"), BOT_DEFAULT_ORDER_QUOTE_USDT),
    )
    for item in context.get("candidates", []) or []:
        pair = str(item.get("pair") or "").upper().strip()
        if not pair:
            continue
        held = bool(item.get("held"))
        score = round(max(safe_float(item.get("execution_readiness_score"), 0.0), safe_float(item.get("consensus_score"), 0.0)), 2)
        confidence = round(clip(45.0 + abs(score - 50.0) * 0.55, 35.0, 82.0), 2)
        hazard = safe_float(item.get("hazard_score"), 50.0)
        liquidity = safe_float(item.get("liquidity_score"), 50.0)
        bear_pressure = safe_float(item.get("bear_pressure"), 0.0)
        action = "WAIT"
        reason = "Colab mock-komite: güvenli test için deterministik skor kullanıldı."
        if held and (hazard >= 75.0 or bear_pressure >= 65.0 or score <= min_sell):
            action = "SELL"
            score = max(score, min_sell)
            reason = "Colab mock-komite: eldeki pozisyonda risk/bear baskısı yükseldi."
        elif held:
            action = "HOLD"
            reason = "Colab mock-komite: pozisyon korunuyor."
        elif score >= min_buy and hazard <= COLAB_MAX_BUY_HAZARD_SCORE and liquidity >= COLAB_MIN_BUY_LIQUIDITY_SCORE:
            action = "BUY"
            reason = "Colab mock-komite: skor, likidite ve hazard filtresi paper/shadow test için uygun."
        actions.append(
            sanitize_for_json(
                {
                    "pair": pair,
                    "action": action,
                    "score": score,
                    "confidence": confidence,
                    "allocation_usdt": round(max(5.0, order_quote), 4),
                    "size_pct": 100.0,
                    "reasoning": reason,
                    "risk_flags": list(item.get("alert_flags") or [])[:6],
                    "provider": "colab_mock",
                    "provider_votes": ["colab_mock"],
                }
            )
        )
    return sanitize_for_json(
        {
            "provider": "colab_mock",
            "model": "deterministic-colab-test-v1",
            "portfolio_bias": "balanced",
            "global_risk_score": 35.0,
            "summary": "LLM anahtarı olmadığı için Colab mock-komite kullanıldı; canlı emir üretmez.",
            "actions": actions,
        }
    )


def _run_llm_committee(context: Dict[str, Any], settings: Dict[str, Any], bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    specs = _active_provider_specs(settings, bundle)
    if not specs:
        if COLAB_TEST_MODE and COLAB_ENABLE_MOCK_LLM:
            return [_mock_llm_committee(context, settings)]
        raise RuntimeError("Aktif LLM bağlantısı bulunamadı.")
    system_prompt = _llm_system_prompt()
    user_prompt = _build_llm_prompt(context)
    outputs: List[Dict[str, Any]] = []
    for spec in specs:
        provider = spec["provider"]
        if provider == "openai":
            result = _call_openai_model(api_key=spec["api_key"], system_prompt=system_prompt, user_prompt=user_prompt, model=spec["model"])
        else:
            result = _call_anthropic_model(api_key=spec["api_key"], system_prompt=system_prompt, user_prompt=user_prompt, model=spec["model"])
        result["provider_label"] = spec.get("label")
        result["model"] = spec.get("model")
        outputs.append(result)
    return outputs


def _merge_committee_outputs(outputs: List[Dict[str, Any]], settings: Dict[str, Any]) -> Dict[str, Any]:
    if not outputs:
        return {"portfolio_bias": "balanced", "summary": "", "actions": [], "providers": []}
    if len(outputs) == 1:
        out = copy.deepcopy(outputs[0])
        out["providers"] = [outputs[0].get("provider")]
        return sanitize_for_json(out)

    pair_map: Dict[str, List[Dict[str, Any]]] = {}
    for out in outputs:
        for action in out.get("actions", []) or []:
            pair = str(action.get("pair") or "").upper().strip()
            if pair:
                pair_map.setdefault(pair, []).append(action)

    merged_actions: List[Dict[str, Any]] = []
    for pair, votes in pair_map.items():
        if len(votes) < 2:
            continue
        actions = [str(v.get("action") or "WAIT").upper() for v in votes]
        providers = [str(v.get("provider") or "") for v in votes]
        score = round(sum(clip(safe_float(v.get("score"), 0.0), 0.0, 100.0) for v in votes) / max(len(votes), 1), 2)
        confidence = round(sum(clip(safe_float(v.get("confidence"), 0.0), 0.0, 100.0) for v in votes) / max(len(votes), 1), 2)
        selected_action = "WAIT"
        if all(a == "BUY" for a in actions):
            selected_action = "BUY"
        elif all(a == "SELL" for a in actions):
            selected_action = "SELL"
        elif "SELL" in actions and "BUY" in actions:
            selected_action = "WAIT"
        elif all(a in {"HOLD", "WAIT"} for a in actions):
            selected_action = "HOLD" if "HOLD" in actions else "WAIT"
        allocation_usdt = round(sum(max(0.0, safe_float(v.get("allocation_usdt"), settings.get("order_quote_usdt", BOT_DEFAULT_ORDER_QUOTE_USDT))) for v in votes) / max(len(votes), 1), 4)
        size_pct = round(sum(clip(safe_float(v.get("size_pct"), 100.0), 0.0, 100.0) for v in votes) / max(len(votes), 1), 2)
        merged_actions.append(
            sanitize_for_json(
                {
                    "pair": pair,
                    "action": selected_action,
                    "score": score,
                    "confidence": confidence,
                    "allocation_usdt": allocation_usdt,
                    "size_pct": size_pct,
                    "reasoning": " | ".join([str(v.get("reasoning") or "") for v in votes if v.get("reasoning")])[:800],
                    "risk_flags": list({flag for v in votes for flag in (v.get("risk_flags") or [])})[:6],
                    "provider_votes": providers,
                }
            )
        )

    portfolio_bias = "balanced"
    biases = [str(out.get("portfolio_bias") or "balanced") for out in outputs]
    if len(set(biases)) == 1:
        portfolio_bias = biases[0]
    elif "defensive" in biases:
        portfolio_bias = "balanced"

    summary = " | ".join([str(out.get("summary") or "") for out in outputs if out.get("summary")])[:1200]
    return sanitize_for_json(
        {
            "portfolio_bias": portfolio_bias,
            "summary": summary,
            "global_risk_score": round(sum(safe_float(out.get("global_risk_score"), 50.0) for out in outputs) / max(len(outputs), 1), 2),
            "actions": merged_actions,
            "providers": [out.get("provider") for out in outputs],
            "raw_outputs": outputs,
        }
    )


def _recent_order_lookup(order_history: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for item in reversed(order_history or []):
        pair = str(item.get("pair") or "").upper().strip()
        if pair and pair not in lookup:
            lookup[pair] = item
    return lookup


def _candidate_lookup_from_context(context: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for item in context.get("candidates", []) or []:
        pair = str(item.get("pair") or "").upper().strip()
        if pair:
            out[pair] = item
    return out


def _paper_cost_model(candidate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    candidate = candidate or {}
    liquidity = safe_float(candidate.get("liquidity_score"), 50.0)
    microstructure = safe_float(candidate.get("microstructure_score"), 50.0)
    base_slippage = max(0.0, COLAB_PAPER_SLIPPAGE_BPS)
    liquidity_penalty = max(0.0, 50.0 - liquidity) * 0.25
    micro_penalty = max(0.0, 50.0 - microstructure) * 0.15
    slippage_bps = round(base_slippage + liquidity_penalty + micro_penalty, 4)
    return sanitize_for_json(
        {
            "fee_bps": round(max(0.0, COLAB_PAPER_FEE_BPS), 4),
            "slippage_bps": slippage_bps,
            "liquidity_score": round(liquidity, 2),
            "microstructure_score": round(microstructure, 2),
        }
    )


def _paper_effective_price(side: str, reference_price: float, candidate: Optional[Dict[str, Any]] = None) -> Tuple[float, Dict[str, Any]]:
    reference_price = max(0.0, safe_float(reference_price, 0.0))
    cost = _paper_cost_model(candidate)
    slippage = safe_float(cost.get("slippage_bps"), 0.0) / 10000.0
    side_l = str(side or "").lower()
    if side_l == "buy":
        return reference_price * (1.0 + slippage), cost
    return max(0.0, reference_price * (1.0 - slippage)), cost


def _apply_paper_buy(
    ledger: Dict[str, Any],
    pair: str,
    price: float,
    quote_amount: float,
    provider: str,
    candidate: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if price <= 0 or quote_amount <= 0:
        raise RuntimeError("Paper BUY için fiyat ve tutar gerekli.")
    if safe_float(ledger.get("cash_usdt"), 0.0) < quote_amount:
        raise RuntimeError("Paper portföyde yeterli USDT yok.")
    fill_price, cost = _paper_effective_price("buy", price, candidate)
    fee_usdt = quote_amount * safe_float(cost.get("fee_bps"), 0.0) / 10000.0
    net_quote = max(0.0, quote_amount - fee_usdt)
    qty = net_quote / max(fill_price, 1e-12)
    positions = dict(ledger.get("positions") or {})
    row = positions.get(pair) or {"pair": pair, "qty": 0.0, "avg_entry": 0.0, "quote_spent": 0.0, "opened_at": now_iso(), "last_action_at": None, "provider": provider}
    prev_qty = max(0.0, safe_float(row.get("qty"), 0.0))
    prev_spent = max(0.0, safe_float(row.get("quote_spent"), 0.0))
    new_qty = prev_qty + qty
    new_spent = prev_spent + quote_amount
    row["qty"] = round(new_qty, 10)
    row["quote_spent"] = round(new_spent, 10)
    row["avg_entry"] = round(new_spent / max(new_qty, 1e-12), 10)
    row["last_action_at"] = now_iso()
    row["provider"] = provider
    row["last_fee_usdt"] = round(fee_usdt, 8)
    row["last_slippage_bps"] = cost.get("slippage_bps")
    positions[pair] = row
    ledger["positions"] = positions
    ledger["cash_usdt"] = round(max(0.0, safe_float(ledger.get("cash_usdt"), 0.0) - quote_amount), 8)
    return sanitize_for_json({"qty": row["qty"], "avg_entry": row["avg_entry"], "spent": quote_amount, "fill_price": round(fill_price, 10), "fee_usdt": round(fee_usdt, 8), "cost_model": cost})


def _apply_paper_sell(
    ledger: Dict[str, Any],
    pair: str,
    price: float,
    size_pct: float,
    provider: str,
    candidate: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if price <= 0:
        raise RuntimeError("Paper SELL için fiyat gerekli.")
    positions = dict(ledger.get("positions") or {})
    row = positions.get(pair) or {}
    qty = max(0.0, safe_float(row.get("qty"), 0.0))
    if qty <= 0:
        raise RuntimeError("Satılacak paper pozisyon yok.")
    sell_qty = qty * clip(size_pct, 0.0, 100.0) / 100.0
    sell_qty = min(qty, max(0.0, sell_qty))
    if sell_qty <= 0:
        raise RuntimeError("SELL miktarı sıfır.")
    fill_price, cost = _paper_effective_price("sell", price, candidate)
    gross_proceeds = sell_qty * fill_price
    fee_usdt = gross_proceeds * safe_float(cost.get("fee_bps"), 0.0) / 10000.0
    proceeds = max(0.0, gross_proceeds - fee_usdt)
    avg_entry = max(0.0, safe_float(row.get("avg_entry"), 0.0))
    pnl_pct = ((fill_price / avg_entry) - 1.0) * 100.0 if avg_entry > 0 else None
    remaining_qty = max(0.0, qty - sell_qty)
    ledger["cash_usdt"] = round(max(0.0, safe_float(ledger.get("cash_usdt"), 0.0) + proceeds), 8)
    if remaining_qty <= 1e-12:
        positions.pop(pair, None)
    else:
        ratio = remaining_qty / max(qty, 1e-12)
        row["qty"] = round(remaining_qty, 10)
        row["quote_spent"] = round(max(0.0, safe_float(row.get("quote_spent"), 0.0) * ratio), 10)
        row["last_action_at"] = now_iso()
        row["provider"] = provider
        row["last_fee_usdt"] = round(fee_usdt, 8)
        row["last_slippage_bps"] = cost.get("slippage_bps")
        positions[pair] = row
    ledger["positions"] = positions
    closed = list(ledger.get("closed_trades") or [])
    closed.append(
        sanitize_for_json(
            {
                "pair": pair,
                "sold_at": now_iso(),
                "sell_qty": round(sell_qty, 10),
                "sell_price": round(fill_price, 10),
                "gross_proceeds_usdt": round(gross_proceeds, 4),
                "fee_usdt": round(fee_usdt, 8),
                "proceeds_usdt": round(proceeds, 4),
                "avg_entry": round(avg_entry, 10),
                "pnl_pct": round(pnl_pct, 2) if pnl_pct is not None else None,
                "provider": provider,
                "cost_model": cost,
            }
        )
    )
    ledger["closed_trades"] = _trim_history(closed, BOT_MAX_ORDER_HISTORY)
    return sanitize_for_json({"qty": sell_qty, "proceeds_usdt": proceeds, "pnl_pct": pnl_pct, "fill_price": round(fill_price, 10), "fee_usdt": round(fee_usdt, 8), "cost_model": cost})


def _colab_pretrade_guard(
    context: Dict[str, Any],
    settings: Dict[str, Any],
    candidate: Dict[str, Any],
    action: Dict[str, Any],
    side: str,
    quote_amount: float,
    size_pct: float,
    held_lookup: Dict[str, Dict[str, Any]],
    active_positions: int,
    max_open_positions: int,
    paper_ledger: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    pair = str(action.get("pair") or "").upper().strip()
    side = str(side or "").lower()
    health = context.get("scan_health") or {}
    data_age = safe_float(health.get("data_age_sec"), 0.0)
    liquidity = safe_float(candidate.get("liquidity_score"), 50.0)
    hazard = safe_float(candidate.get("hazard_score"), 50.0)
    execution_readiness = safe_float(candidate.get("execution_readiness_score"), safe_float(action.get("score"), 0.0))
    microstructure = safe_float(candidate.get("microstructure_score"), 50.0)
    reasons: List[str] = []
    if COLAB_TEST_MODE:
        if data_age > COLAB_MAX_PUBLIC_DATA_AGE_SEC:
            reasons.append("data_stale")
        if side == "buy":
            if active_positions >= max_open_positions:
                reasons.append("max_open_positions")
            if pair in held_lookup:
                reasons.append("already_held")
            if quote_amount > COLAB_MAX_ORDER_QUOTE_USDT + 1e-9:
                reasons.append("quote_amount_over_colab_cap")
            if paper_ledger is not None and safe_float(paper_ledger.get("cash_usdt"), 0.0) < quote_amount:
                reasons.append("paper_cash_low")
            if liquidity < COLAB_MIN_BUY_LIQUIDITY_SCORE:
                reasons.append("liquidity_low")
            if hazard > COLAB_MAX_BUY_HAZARD_SCORE:
                reasons.append("hazard_high")
            if execution_readiness < max(40.0, safe_float(settings.get("min_decision_score"), BOT_DEFAULT_MIN_DECISION_SCORE) - 15.0):
                reasons.append("readiness_low")
        elif side == "sell":
            if pair not in held_lookup:
                reasons.append("not_held")
            if size_pct <= 0:
                reasons.append("sell_size_zero")
    snapshot = {
        "pair": pair,
        "side": side,
        "data_age_sec": round(data_age, 2),
        "liquidity_score": round(liquidity, 2),
        "hazard_score": round(hazard, 2),
        "execution_readiness_score": round(execution_readiness, 2),
        "microstructure_score": round(microstructure, 2),
        "quote_amount": round(max(0.0, quote_amount), 4),
        "size_pct": round(max(0.0, size_pct), 2),
        "paper_cash_usdt": round(safe_float((paper_ledger or {}).get("cash_usdt"), 0.0), 4) if paper_ledger is not None else None,
        "colab_live_locked": bool(COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING),
    }
    return sanitize_for_json({"allowed": not reasons, "reasons": reasons, "snapshot": snapshot})


def _execute_committee_actions(context: Dict[str, Any], merged: Dict[str, Any], settings: Dict[str, Any], bundle: Dict[str, Any]) -> Dict[str, Any]:
    price_lookup = {}
    candidate_lookup = _candidate_lookup_from_context(context)
    for item in context.get("candidates", []) or []:
        pair = str(item.get("pair") or "").upper().strip()
        price = max(0.0, safe_float(((item.get("trade_plan") or {}).get("entry_price_high")), 0.0))
        if price <= 0:
            low = max(0.0, safe_float(((item.get("trade_plan") or {}).get("entry_price_low")), 0.0))
            high = max(0.0, safe_float(((item.get("trade_plan") or {}).get("entry_price_high")), 0.0))
            price = high or low
            if low > 0 and high > 0:
                price = (low + high) / 2.0
        if price <= 0:
            price = max(0.0, safe_float(item.get("last_price"), 0.0))
        if pair and price > 0:
            price_lookup[pair] = price

    portfolio = context.get("portfolio") or {}
    held_lookup = {str(row.get("pair") or "").upper().strip(): row for row in (portfolio.get("positions") or [])}
    recent_lookup = _recent_order_lookup(BOT_STATE.read().get("order_history") or [])
    now_ts = pd.Timestamp.utcnow()
    executed_orders: List[Dict[str, Any]] = []
    decision_records: List[Dict[str, Any]] = []
    execution_mode = str(settings.get("execution_mode") or "paper").strip().lower()
    if COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING and execution_mode == "live":
        execution_mode = COLAB_FORCE_EXECUTION_MODE

    paper_ledger = load_paper_ledger(settings) if execution_mode in {"paper", "shadow"} else None
    live_client = _build_live_client(bundle) if execution_mode == "live" else None
    max_open_positions = int(settings.get("max_open_positions", BOT_DEFAULT_MAX_OPEN_POSITIONS))
    max_orders_per_cycle = int(settings.get("max_orders_per_cycle", BOT_DEFAULT_MAX_ORDERS_PER_CYCLE))
    min_buy_score = safe_float(settings.get("min_decision_score"), BOT_DEFAULT_MIN_DECISION_SCORE)
    min_sell_score = safe_float(settings.get("min_sell_score"), BOT_DEFAULT_MIN_SELL_SCORE)
    cooldown_minutes = int(settings.get("cooldown_minutes", BOT_DEFAULT_COOLDOWN_MINUTES))
    active_positions = len(held_lookup)

    for action in merged.get("actions", []) or []:
        if len(executed_orders) >= max_orders_per_cycle:
            break
        pair = str(action.get("pair") or "").upper().strip()
        if not pair:
            continue
        candidate = candidate_lookup.get(pair) or {}
        verdict = str(action.get("action") or "WAIT").strip().upper()
        score = safe_float(action.get("score"), 0.0)
        block_reasons: List[str] = []
        recent = recent_lookup.get(pair)
        if recent and cooldown_minutes > 0:
            try:
                delta_min = (now_ts - pd.to_datetime(recent.get("created_at"), utc=True)).total_seconds() / 60.0
                if delta_min < cooldown_minutes:
                    block_reasons.append("cooldown_active")
                    verdict = "WAIT"
            except Exception:
                pass

        decision_record = sanitize_for_json(
            {
                "created_at": now_iso(),
                "pair": pair,
                "action": verdict,
                "score": round(score, 2),
                "confidence": round(safe_float(action.get("confidence"), 0.0), 2),
                "reasoning": str(action.get("reasoning") or ""),
                "risk_flags": list(action.get("risk_flags") or [])[:6],
                "execution_mode": execution_mode,
                "provider_votes": list(action.get("provider_votes") or ([action.get("provider")] if action.get("provider") else [])),
                "executed": False,
            }
        )

        intended_verdict = verdict
        quote_amount = round(max(5.0, safe_float(action.get("allocation_usdt"), settings.get("order_quote_usdt", BOT_DEFAULT_ORDER_QUOTE_USDT))), 4)
        if COLAB_TEST_MODE:
            quote_amount = round(min(quote_amount, COLAB_MAX_ORDER_QUOTE_USDT), 4)
        size_pct = round(clip(safe_float(action.get("size_pct"), 100.0), 1.0, 100.0), 2)
        if verdict in {"BUY", "SELL"}:
            guard = _colab_pretrade_guard(
                context=context,
                settings=settings,
                candidate=candidate,
                action={**action, "pair": pair},
                side=verdict.lower(),
                quote_amount=quote_amount,
                size_pct=size_pct,
                held_lookup=held_lookup,
                active_positions=active_positions,
                max_open_positions=max_open_positions,
                paper_ledger=paper_ledger,
            )
            decision_record["risk_guard"] = guard
            if not guard.get("allowed", True):
                block_reasons.extend(list(guard.get("reasons") or []))
                decision_record["action_original"] = verdict
                verdict = "WAIT"
                decision_record["action"] = "WAIT"

        if block_reasons:
            decision_record["blocked"] = True
            decision_record["block_reasons"] = block_reasons

        if verdict == "BUY" and score >= min_buy_score and pair not in held_lookup and active_positions < max_open_positions:
            price = max(0.0, safe_float(price_lookup.get(pair), 0.0))
            if execution_mode == "paper":
                if paper_ledger is not None and safe_float(paper_ledger.get("cash_usdt"), 0.0) >= quote_amount and price > 0:
                    fill = _apply_paper_buy(paper_ledger, pair, price, quote_amount, provider="committee", candidate=candidate)
                    order = {
                        "created_at": now_iso(),
                        "pair": pair,
                        "side": "buy",
                        "mode": "paper",
                        "quote_amount": quote_amount,
                        "reference_price": round(price, 10),
                        "fill_price": round(safe_float(fill.get("fill_price"), price), 10),
                        "fill": fill,
                        "decision_score": round(score, 2),
                        "risk_guard": decision_record.get("risk_guard"),
                    }
                    executed_orders.append(sanitize_for_json(order))
                    held_lookup[pair] = {"pair": pair, "qty": fill.get("qty"), "avg_entry": fill.get("avg_entry"), "market_value_usdt": quote_amount}
                    active_positions += 1
                    decision_record["executed"] = True
                    decision_record["order_side"] = "buy"
            elif execution_mode == "shadow":
                if price > 0:
                    fill_price, cost = _paper_effective_price("buy", price, candidate)
                    order = {
                        "created_at": now_iso(),
                        "pair": pair,
                        "side": "buy",
                        "mode": "shadow",
                        "would_execute": True,
                        "quote_amount": quote_amount,
                        "reference_price": round(price, 10),
                        "expected_fill_price": round(fill_price, 10),
                        "cost_model": cost,
                        "decision_score": round(score, 2),
                        "risk_guard": decision_record.get("risk_guard"),
                    }
                    executed_orders.append(sanitize_for_json(order))
                    held_lookup[pair] = {"pair": pair, "qty": quote_amount / max(fill_price, 1e-12), "avg_entry": fill_price, "market_value_usdt": quote_amount}
                    active_positions += 1
                    decision_record["shadow_would_execute"] = True
                    decision_record["order_side"] = "buy"
            else:
                if live_client is not None:
                    payload = live_client.create_market_order(pair=pair, side="buy", quote_amount=quote_amount)
                    order = {
                        "created_at": now_iso(),
                        "pair": pair,
                        "side": "buy",
                        "mode": "live",
                        "quote_amount": quote_amount,
                        "exchange_payload": payload,
                        "decision_score": round(score, 2),
                    }
                    executed_orders.append(sanitize_for_json(order))
                    active_positions += 1
                    decision_record["executed"] = True
                    decision_record["order_side"] = "buy"

        elif verdict == "SELL" and score >= min_sell_score and pair in held_lookup:
            price = max(0.0, safe_float(price_lookup.get(pair), 0.0))
            if execution_mode == "paper":
                if paper_ledger is not None and price > 0:
                    fill = _apply_paper_sell(paper_ledger, pair, price, size_pct=size_pct, provider="committee", candidate=candidate)
                    order = {
                        "created_at": now_iso(),
                        "pair": pair,
                        "side": "sell",
                        "mode": "paper",
                        "size_pct": size_pct,
                        "reference_price": round(price, 10),
                        "fill_price": round(safe_float(fill.get("fill_price"), price), 10),
                        "fill": fill,
                        "decision_score": round(score, 2),
                        "risk_guard": decision_record.get("risk_guard"),
                    }
                    executed_orders.append(sanitize_for_json(order))
                    if pair not in (paper_ledger.get("positions") or {}):
                        held_lookup.pop(pair, None)
                        active_positions = max(0, active_positions - 1)
                    decision_record["executed"] = True
                    decision_record["order_side"] = "sell"
            elif execution_mode == "shadow":
                if price > 0:
                    fill_price, cost = _paper_effective_price("sell", price, candidate)
                    order = {
                        "created_at": now_iso(),
                        "pair": pair,
                        "side": "sell",
                        "mode": "shadow",
                        "would_execute": True,
                        "size_pct": size_pct,
                        "reference_price": round(price, 10),
                        "expected_fill_price": round(fill_price, 10),
                        "cost_model": cost,
                        "decision_score": round(score, 2),
                        "risk_guard": decision_record.get("risk_guard"),
                    }
                    executed_orders.append(sanitize_for_json(order))
                    decision_record["shadow_would_execute"] = True
                    decision_record["order_side"] = "sell"
            else:
                if live_client is not None:
                    base_qty = max(0.0, safe_float((held_lookup.get(pair) or {}).get("qty"), 0.0)) * size_pct / 100.0
                    if base_qty > 0:
                        payload = live_client.create_market_order(pair=pair, side="sell", base_amount=base_qty)
                        order = {
                            "created_at": now_iso(),
                            "pair": pair,
                            "side": "sell",
                            "mode": "live",
                            "size_pct": size_pct,
                            "exchange_payload": payload,
                            "decision_score": round(score, 2),
                        }
                        executed_orders.append(sanitize_for_json(order))
                        decision_record["executed"] = True
                        decision_record["order_side"] = "sell"

        if intended_verdict in {"BUY", "SELL"} and not decision_record.get("executed") and not decision_record.get("shadow_would_execute") and not decision_record.get("blocked"):
            decision_record["not_executed_reason"] = "score_or_position_rule_not_met"
        decision_records.append(decision_record)

    if execution_mode == "paper" and paper_ledger is not None:
        save_paper_ledger(paper_ledger, settings=settings)

    return sanitize_for_json({"orders": executed_orders, "decisions": decision_records})

def run_bot_cycle(trigger: str = "scheduler") -> Dict[str, Any]:
    settings = load_bot_settings()
    bundle = load_connector_bundle()
    BOT_STATE.update({
        "status": "running",
        "message": "Karar döngüsü çalışıyor",
        "settings": settings,
        "connectors": connector_public_view(bundle),
    })

    if settings.get("auto_scan") and (STATE.read_health() or {}).get("data_age_sec") is not None:
        age = safe_float((STATE.read_health() or {}).get("data_age_sec"), 0.0)
        if age >= BOT_STALE_SCAN_AFTER_SECONDS:
            enqueue_scan_job(
                profile="full",
                source="bot",
                reason="Bot veri tazeleme",
                dedupe_key=f"bot-refresh:{int(age // 30)}",
                pair_scan_mode=settings.get("pair_scan_mode"),
                pair_scan_limit=settings.get("pair_scan_limit"),
            )
            raise RuntimeError("Tarama verisi eskidi, yeni tarama kuyruğa alındı.")

    context = _build_llm_context(settings, bundle)
    outputs = _run_llm_committee(context, settings, bundle)
    merged = _merge_committee_outputs(outputs, settings)
    execution = _execute_committee_actions(context, merged, settings, bundle)
    portfolio = _current_portfolio_snapshot(settings, bundle, _latest_price_map(STATE.read()))

    BOT_STATE.append_decisions(execution.get("decisions") or [])
    BOT_STATE.append_orders(execution.get("orders") or [])
    current = BOT_STATE.read()
    stats = dict(current.get("stats") or {})
    stats["cycles"] = int(safe_float(stats.get("cycles"), 0)) + 1

    BOT_STATE.update(
        {
            "status": "ready",
            "message": "Karar döngüsü tamamlandı",
            "last_cycle_at": now_iso(),
            "last_cycle_reference": trigger,
            "last_scan_seen": (STATE.read_health() or {}).get("last_success_scan"),
            "last_error": None,
            "active_models": [out.get("provider") for out in outputs],
            "portfolio": portfolio,
            "settings": settings,
            "connectors": connector_public_view(bundle),
            "stats": stats,
            "committee": {
                "portfolio_bias": merged.get("portfolio_bias"),
                "summary": merged.get("summary"),
                "global_risk_score": merged.get("global_risk_score"),
                "providers": merged.get("providers"),
            },
        }
    )
    return sanitize_for_json(
        {
            "ok": True,
            "trigger": trigger,
            "context": context,
            "committee": merged,
            "execution": execution,
            "portfolio": portfolio,
        }
    )


def bot_loop() -> None:
    last_cycle_marker: Optional[str] = None
    while not STOP_EVENT.is_set():
        try:
            settings = load_bot_settings()
            bundle = load_connector_bundle()
            BOT_STATE.update({"settings": settings, "connectors": connector_public_view(bundle)})
            if not settings.get("enabled"):
                time.sleep(max(1.0, BOT_LOOP_SLEEP_SECONDS))
                continue

            health = STATE.read_health()
            last_success_scan = str(health.get("last_success_scan") or "")
            data_age = safe_float(health.get("data_age_sec"), 999999.0)
            current = BOT_STATE.read()
            last_cycle_at = current.get("last_cycle_at")
            due = True
            if last_cycle_at:
                try:
                    delta = (pd.Timestamp.utcnow() - pd.to_datetime(last_cycle_at, utc=True)).total_seconds()
                    due = delta >= int(settings.get("decision_interval_seconds", BOT_DEFAULT_DECISION_INTERVAL_SECONDS))
                except Exception:
                    due = True
            marker = f"{last_success_scan}|{settings.get('execution_mode')}|{settings.get('llm_selection_mode')}|{settings.get('single_provider')}"
            if not last_success_scan or data_age >= BOT_STALE_SCAN_AFTER_SECONDS:
                if settings.get("auto_scan"):
                    enqueue_scan_job(
                        profile="full",
                        source="bot",
                        reason="Bot otomatik yenileme",
                        dedupe_key="bot:auto-refresh",
                        pair_scan_mode=settings.get("pair_scan_mode"),
                        pair_scan_limit=settings.get("pair_scan_limit"),
                    )
                    BOT_STATE.update({"status": "waiting_scan", "message": "Taze tarama bekleniyor"})
                time.sleep(max(2.0, BOT_LOOP_SLEEP_SECONDS))
                continue

            if marker != last_cycle_marker or due:
                run_bot_cycle(trigger="auto")
                last_cycle_marker = marker
            else:
                BOT_STATE.update({"status": "ready", "message": "Yeni veri veya zamanlayıcı bekleniyor"})
        except Exception as exc:
            BOT_STATE.update({"status": "error", "message": "Bot döngüsü hata verdi", "last_error": str(exc)})
        time.sleep(max(1.0, BOT_LOOP_SLEEP_SECONDS))


def start_bot_thread_if_needed() -> None:
    global BOT_THREAD
    with BOT_THREAD_GUARD:
        if BOT_THREAD is not None and BOT_THREAD.is_alive():
            return
        BOT_THREAD = threading.Thread(target=bot_loop, daemon=True, name="gateio-bot-loop")
        BOT_THREAD.start()


def _tiny_openai_test(api_key: str) -> None:
    body = {
        "model": OPENAI_MODEL_SPEC["model"],
        "instructions": "Sadece geçerli JSON dön.",
        "input": '{"ping":"pong"} için {"ok":true} döndür.',
        "max_output_tokens": 120,
    }
    response = requests.post(
        "https://api.openai.com/v1/responses",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"OpenAI bağlantı testi başarısız: {response.status_code} {response.text[:300]}")


def _tiny_anthropic_test(api_key: str) -> None:
    body = {
        "model": ANTHROPIC_MODEL_SPEC["model"],
        "system": "Sadece JSON döndür.",
        "messages": [{"role": "user", "content": '{"ping":"pong"} için {"ok":true} döndür.'}],
        "max_tokens": 120,
    }
    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json=body,
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Anthropic bağlantı testi başarısız: {response.status_code} {response.text[:300]}")


@APP.get("/api/bot/overview")
def api_bot_overview() -> JSONResponse:
    state = BOT_STATE.read()
    state["connectors"] = connector_public_view(load_connector_bundle())
    state["settings"] = load_bot_settings()
    state["colab_test"] = {
        "enabled": bool(COLAB_TEST_MODE),
        "public_token_required": bool(COLAB_REQUIRE_PUBLIC_TOKEN),
        "live_order_locked": bool(COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING),
        "force_execution_mode": COLAB_FORCE_EXECUTION_MODE,
        "mock_llm_enabled": bool(COLAB_ENABLE_MOCK_LLM),
        "paper_fee_bps": COLAB_PAPER_FEE_BPS,
        "paper_slippage_bps": COLAB_PAPER_SLIPPAGE_BPS,
        "max_order_quote_usdt": COLAB_MAX_ORDER_QUOTE_USDT,
    }
    scan_summary = STATE.read_summary()
    state["scan"] = {
        "status": scan_summary.get("status"),
        "last_success_scan": scan_summary.get("last_success_scan"),
        "scan_profile": scan_summary.get("scan_profile"),
        "effective_universe_size": scan_summary.get("effective_universe_size"),
        "universe_size": scan_summary.get("universe_size"),
        "pair_scan_mode": scan_summary.get("pair_scan_mode"),
        "pair_scan_limit": scan_summary.get("pair_scan_limit"),
        "resolved_pair_limit": scan_summary.get("resolved_pair_limit"),
        "consensus_count": scan_summary.get("consensus_count"),
        "consensus_top": list(scan_summary.get("consensus") or [])[:10],
        "market_regime": scan_summary.get("market_regime", {}),
    }
    return JSONResponse(sanitize_for_json(state))


@APP.get("/api/bot/settings")
def api_bot_settings() -> JSONResponse:
    return JSONResponse(load_bot_settings())


@APP.post("/api/bot/settings")
async def api_bot_settings_update(request: Request) -> JSONResponse:
    payload: Dict[str, Any] = {}
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    settings = save_bot_settings(payload or {})
    # keep runtime scanner settings aligned
    save_runtime_settings(pair_scan_mode=settings.get("pair_scan_mode"), pair_scan_limit=settings.get("pair_scan_limit"))
    BOT_STATE.update({"settings": settings, "message": "Bot ayarları güncellendi"})
    return JSONResponse({"ok": True, "settings": settings})


@APP.get("/api/bot/connectors")
def api_bot_connectors() -> JSONResponse:
    return JSONResponse(connector_public_view(load_connector_bundle()))


@APP.post("/api/bot/connect/gate")
async def api_bot_connect_gate(request: Request) -> JSONResponse:
    payload: Dict[str, Any] = {}
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    bundle = load_connector_bundle()
    gate = bundle.get("gate") or {}
    gate["api_key"] = str(payload.get("api_key") or gate.get("api_key") or "").strip()
    gate["api_secret"] = str(payload.get("api_secret") or gate.get("api_secret") or "").strip()
    gate["base_url"] = str(payload.get("base_url") or gate.get("base_url") or "https://api.gateio.ws/api/v4").strip()
    gate["account_mode"] = str(payload.get("account_mode") or gate.get("account_mode") or "unified").strip().lower()
    bundle["gate"] = gate
    try:
        client = _build_live_client(bundle)
        accounts = client.list_spot_accounts(currency="USDT")
        usdt_available = None
        if accounts:
            usdt_available = round(max(0.0, safe_float((accounts[0] or {}).get("available"), 0.0)), 4)
        gate["connected"] = True
        gate["last_test_at"] = now_iso()
        gate["last_error"] = None
        bundle["gate"] = gate
        save_connector_bundle(bundle)
        BOT_STATE.update({"connectors": connector_public_view(bundle), "message": "Gate bağlantısı doğrulandı"})
        return JSONResponse({"ok": True, "connected": True, "usdt_available": usdt_available, "connectors": connector_public_view(bundle)})
    except Exception as exc:
        gate["connected"] = False
        gate["last_test_at"] = now_iso()
        gate["last_error"] = str(exc)
        bundle["gate"] = gate
        save_connector_bundle(bundle)
        BOT_STATE.update({"connectors": connector_public_view(bundle), "last_error": str(exc), "message": "Gate bağlantı testi başarısız"})
        return JSONResponse({"ok": False, "connected": False, "error": str(exc), "connectors": connector_public_view(bundle)})


@APP.post("/api/bot/connect/openai")
async def api_bot_connect_openai(request: Request) -> JSONResponse:
    payload: Dict[str, Any] = {}
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    bundle = load_connector_bundle()
    provider = bundle.get("openai") or {}
    provider["api_key"] = str(payload.get("api_key") or provider.get("api_key") or "").strip()
    try:
        _tiny_openai_test(provider["api_key"])
        provider["connected"] = True
        provider["last_error"] = None
        provider["last_test_at"] = now_iso()
        bundle["openai"] = provider
        save_connector_bundle(bundle)
        BOT_STATE.update({"connectors": connector_public_view(bundle), "message": "OpenAI modeli doğrulandı"})
        return JSONResponse({"ok": True, "provider": "openai", "connectors": connector_public_view(bundle)})
    except Exception as exc:
        provider["connected"] = False
        provider["last_error"] = str(exc)
        provider["last_test_at"] = now_iso()
        bundle["openai"] = provider
        save_connector_bundle(bundle)
        BOT_STATE.update({"connectors": connector_public_view(bundle), "last_error": str(exc), "message": "OpenAI bağlantı testi başarısız"})
        return JSONResponse({"ok": False, "provider": "openai", "error": str(exc), "connectors": connector_public_view(bundle)})


@APP.post("/api/bot/connect/anthropic")
async def api_bot_connect_anthropic(request: Request) -> JSONResponse:
    payload: Dict[str, Any] = {}
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    bundle = load_connector_bundle()
    provider = bundle.get("anthropic") or {}
    provider["api_key"] = str(payload.get("api_key") or provider.get("api_key") or "").strip()
    try:
        _tiny_anthropic_test(provider["api_key"])
        provider["connected"] = True
        provider["last_error"] = None
        provider["last_test_at"] = now_iso()
        bundle["anthropic"] = provider
        save_connector_bundle(bundle)
        BOT_STATE.update({"connectors": connector_public_view(bundle), "message": "Anthropic modeli doğrulandı"})
        return JSONResponse({"ok": True, "provider": "anthropic", "connectors": connector_public_view(bundle)})
    except Exception as exc:
        provider["connected"] = False
        provider["last_error"] = str(exc)
        provider["last_test_at"] = now_iso()
        bundle["anthropic"] = provider
        save_connector_bundle(bundle)
        BOT_STATE.update({"connectors": connector_public_view(bundle), "last_error": str(exc), "message": "Anthropic bağlantı testi başarısız"})
        return JSONResponse({"ok": False, "provider": "anthropic", "error": str(exc), "connectors": connector_public_view(bundle)})


@APP.post("/api/bot/llm-mode")
async def api_bot_llm_mode(request: Request) -> JSONResponse:
    payload: Dict[str, Any] = {}
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    bundle = load_connector_bundle()
    bundle["llm_selection_mode"] = payload.get("llm_selection_mode") or bundle.get("llm_selection_mode")
    bundle["single_provider"] = payload.get("single_provider") or bundle.get("single_provider")
    bundle = save_connector_bundle(bundle)
    settings = load_bot_settings()
    settings["llm_selection_mode"] = bundle.get("llm_selection_mode")
    settings["single_provider"] = bundle.get("single_provider")
    settings = save_bot_settings(settings)
    BOT_STATE.update({"settings": settings, "connectors": connector_public_view(bundle), "message": "LLM seçim modu güncellendi"})
    return JSONResponse({"ok": True, "settings": settings, "connectors": connector_public_view(bundle)})


@APP.post("/api/bot/start")
async def api_bot_start(request: Request) -> JSONResponse:
    payload: Dict[str, Any] = {}
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    settings = load_bot_settings()
    settings.update(payload or {})
    settings["enabled"] = True
    settings = save_bot_settings(settings)
    start_bot_thread_if_needed()
    BOT_STATE.update({"status": "ready", "message": "Bot aktif", "settings": settings})
    return JSONResponse({"ok": True, "settings": settings, "state": BOT_STATE.read()})


@APP.post("/api/bot/stop")
def api_bot_stop() -> JSONResponse:
    settings = load_bot_settings()
    settings["enabled"] = False
    settings = save_bot_settings(settings)
    BOT_STATE.update({"status": "idle", "message": "Bot durduruldu", "settings": settings})
    return JSONResponse({"ok": True, "settings": settings, "state": BOT_STATE.read()})


@APP.post("/api/bot/run-cycle")
def api_bot_run_cycle() -> JSONResponse:
    try:
        result = run_bot_cycle(trigger="manual")
        return JSONResponse(result)
    except Exception as exc:
        BOT_STATE.update({"status": "error", "last_error": str(exc), "message": "Manuel karar döngüsü başarısız"})
        return JSONResponse({"ok": False, "error": str(exc), "state": BOT_STATE.read()})



INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Gate.io AI Research Trader</title>
  <style>
    :root {
      --bg: #eef5ff;
      --bg-2: #f9fbff;
      --panel: rgba(255,255,255,0.86);
      --panel-strong: rgba(255,255,255,0.96);
      --text: #18304f;
      --muted: #5a7192;
      --line: rgba(24,48,79,0.10);
      --line-strong: rgba(24,48,79,0.18);
      --accent: #2f74ff;
      --accent-soft: rgba(47,116,255,0.12);
      --green: #19a56b;
      --green-soft: rgba(25,165,107,0.12);
      --red: #d44f5c;
      --red-soft: rgba(212,79,92,0.12);
      --amber: #c6881a;
      --amber-soft: rgba(198,136,26,0.12);
      --bluebar-1: #4d8dff;
      --bluebar-2: #7db8ff;
      --shadow: 0 24px 48px rgba(31, 70, 128, 0.10);
      --radius: 18px;
      --radius-sm: 12px;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      font-family: "Segoe UI", Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(125,184,255,0.34), transparent 30%),
        radial-gradient(circle at top right, rgba(47,116,255,0.18), transparent 24%),
        linear-gradient(180deg, var(--bg) 0%, var(--bg-2) 100%);
    }
    .app-shell {
      max-width: 1720px;
      margin: 18px auto;
      padding: 0 16px 22px 16px;
    }
    .window {
      background: rgba(255,255,255,0.68);
      border: 1px solid rgba(255,255,255,0.65);
      border-radius: 24px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(18px);
      overflow: hidden;
    }
    .titlebar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 18px;
      color: #fff;
      background: linear-gradient(180deg, var(--bluebar-2) 0%, var(--bluebar-1) 100%);
      border-bottom: 1px solid rgba(255,255,255,0.22);
    }
    .titlebar-left { display: flex; align-items: center; gap: 12px; min-width: 0; }
    .win-badge {
      width: 28px; height: 28px; border-radius: 8px;
      background: rgba(255,255,255,0.20);
      display: inline-flex; align-items: center; justify-content: center;
      font-weight: 800; letter-spacing: 0.02em;
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.38);
    }
    .title-copy { min-width: 0; }
    .title-copy h1 { margin: 0; font-size: 20px; line-height: 1.2; font-weight: 700; }
    .title-copy p { margin: 2px 0 0 0; font-size: 12px; opacity: 0.88; }
    .market-narrative { max-width: 980px; line-height: 1.35; }
    .window-controls { display: flex; gap: 8px; }
    .window-controls span {
      width: 12px; height: 12px; border-radius: 50%;
      background: rgba(255,255,255,0.82);
      display: inline-block;
    }
    .workspace {
      display: grid;
      grid-template-columns: 360px minmax(0, 1fr);
      gap: 18px;
      padding: 18px;
      align-items: start;
    }
    .sidebar, .content {
      min-width: 0;
    }
    .stack { display: grid; gap: 14px; }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 16px;
      backdrop-filter: blur(10px);
      box-shadow: 0 10px 24px rgba(39,72,119,0.06);
    }
    .panel strong, .panel h2, .panel h3 { color: var(--text); }
    .panel h2 { margin: 0 0 6px 0; font-size: 16px; }
    .panel h3 { margin: 0 0 8px 0; font-size: 14px; }
    .panel p.desc {
      margin: 0 0 14px 0;
      color: var(--muted);
      line-height: 1.5;
      font-size: 13px;
    }
    .step-label {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      font-size: 12px;
      letter-spacing: .06em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 10px;
    }
    .step-dot {
      width: 10px; height: 10px; border-radius: 50%;
      background: linear-gradient(180deg, #9bc0ff 0%, #4f8eff 100%);
      box-shadow: 0 0 0 4px rgba(47,116,255,0.10);
    }
    .row, .form-row {
      display: grid;
      gap: 10px;
      margin-bottom: 12px;
    }
    .form-row.two { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .form-row.three { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    label {
      display: block;
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 5px;
      font-weight: 600;
    }
    input, select, textarea {
      width: 100%;
      border: 1px solid var(--line-strong);
      border-radius: 12px;
      padding: 10px 12px;
      background: rgba(255,255,255,0.92);
      color: var(--text);
      font-size: 14px;
      outline: none;
      transition: border-color .18s ease, box-shadow .18s ease;
    }
    input:focus, select:focus, textarea:focus {
      border-color: rgba(47,116,255,0.55);
      box-shadow: 0 0 0 4px rgba(47,116,255,0.10);
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 10px;
    }
    .btn {
      appearance: none;
      border: 1px solid var(--line-strong);
      border-radius: 12px;
      padding: 10px 14px;
      background: rgba(255,255,255,0.94);
      color: var(--text);
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 6px 14px rgba(31,70,128,0.06);
      transition: transform .12s ease, box-shadow .12s ease, border-color .12s ease, background .12s ease;
    }
    .btn:hover { transform: translateY(-1px); box-shadow: 0 10px 18px rgba(31,70,128,0.10); }
    .btn.primary { background: linear-gradient(180deg, #ffffff 0%, #dfeaff 100%); border-color: rgba(47,116,255,0.34); }
    .btn.solid { background: linear-gradient(180deg, #5d97ff 0%, #2f74ff 100%); color: white; border-color: rgba(47,116,255,0.54); }
    .btn.success { background: linear-gradient(180deg, #dff8ee 0%, #b3efd2 100%); border-color: rgba(25,165,107,0.30); }
    .btn.warn { background: linear-gradient(180deg, #fff3d8 0%, #ffe2aa 100%); border-color: rgba(198,136,26,0.28); }
    .btn.danger { background: linear-gradient(180deg, #ffe8eb 0%, #ffd1d7 100%); border-color: rgba(212,79,92,0.28); }
    .mini-note { color: var(--muted); font-size: 12px; line-height: 1.45; }
    .status-list { display: grid; gap: 10px; }
    .status-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 14px;
      background: rgba(255,255,255,0.70);
    }
    .status-meta { min-width: 0; }
    .status-meta strong { display: block; font-size: 13px; }
    .status-meta span { display: block; font-size: 12px; color: var(--muted); margin-top: 2px; }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 10px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.88);
      font-size: 12px;
      font-weight: 700;
      white-space: nowrap;
    }
    .status-pill .dot {
      width: 10px; height: 10px; border-radius: 50%;
      display: inline-block;
    }
    .status-pill.ok { color: #136b4b; background: var(--green-soft); border-color: rgba(25,165,107,0.22); }
    .status-pill.ok .dot { background: var(--green); }
    .status-pill.warn { color: #835f19; background: var(--amber-soft); border-color: rgba(198,136,26,0.22); }
    .status-pill.warn .dot { background: var(--amber); }
    .status-pill.bad { color: #9f2f45; background: var(--red-soft); border-color: rgba(212,79,92,0.22); }
    .status-pill.bad .dot { background: var(--red); }
    .status-pill.neutral { color: #32558a; background: var(--accent-soft); border-color: rgba(47,116,255,0.18); }
    .status-pill.neutral .dot { background: var(--accent); }

    .cards {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 14px;
    }
    .metric-card {
      background: var(--panel-strong);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 16px;
      box-shadow: 0 10px 22px rgba(39,72,119,0.06);
    }
    .metric-card .label { color: var(--muted); font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; }
    .metric-card .value { margin-top: 8px; font-size: 28px; font-weight: 800; line-height: 1.1; }
    .metric-card .sub { margin-top: 6px; color: var(--muted); font-size: 12px; }
    .content-grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(320px, 380px);
      gap: 14px;
      align-items: start;
    }
    .side-rail {
      min-width: 0;
      position: relative;
      z-index: 0;
    }
    .panel-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      margin-top: 14px;
    }
    .table-wrap {
      width: 100%;
      max-width: 100%;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: 16px;
      background: rgba(255,255,255,0.72);
    }
    table { width: 100%; border-collapse: collapse; min-width: 860px; }
    th, td {
      padding: 10px 10px;
      border-bottom: 1px solid rgba(24,48,79,0.08);
      text-align: left;
      font-size: 13px;
      vertical-align: top;
    }
    th {
      position: sticky;
      top: 0;
      z-index: 1;
      background: #f6f9ff;
      color: #506a8d;
      font-size: 12px;
      letter-spacing: .03em;
      text-transform: uppercase;
    }
    tr:hover td { background: rgba(47,116,255,0.04); }
    .pair-tag {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 10px;
      border-radius: 999px;
      border: 1px solid rgba(47,116,255,0.15);
      background: rgba(47,116,255,0.08);
      font-weight: 700;
      color: #214d90;
      text-decoration: none;
    }
    .pair-action-group {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      flex-wrap: nowrap;
    }
    .pair-action {
      appearance: none;
      cursor: pointer;
      font: inherit;
    }
    .pair-link-mini {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 30px;
      height: 30px;
      border-radius: 10px;
      border: 1px solid rgba(47,116,255,0.15);
      background: rgba(255,255,255,0.9);
      color: #214d90;
      text-decoration: none;
      font-weight: 800;
    }
    .matrix-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 10px;
      margin-top: 12px;
    }
    .matrix-card {
      appearance: none;
      width: 100%;
      text-align: left;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: rgba(255,255,255,0.90);
      padding: 12px;
      cursor: pointer;
      box-shadow: 0 10px 22px rgba(39,72,119,0.05);
      transition: transform .12s ease, box-shadow .12s ease, border-color .12s ease;
    }
    .matrix-card:hover {
      transform: translateY(-1px);
      box-shadow: 0 14px 24px rgba(39,72,119,0.10);
      border-color: rgba(47,116,255,0.24);
    }
    .matrix-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
    }
    .matrix-rank {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 30px;
      height: 30px;
      border-radius: 10px;
      background: rgba(47,116,255,0.08);
      color: #255497;
      font-size: 12px;
      font-weight: 800;
    }
    .matrix-pair {
      font-size: 15px;
      font-weight: 800;
      margin-bottom: 6px;
      color: var(--text);
    }
    .matrix-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 8px;
    }
    .meter-row {
      display: grid;
      grid-template-columns: 56px minmax(0, 1fr) 40px;
      gap: 8px;
      align-items: center;
      margin-top: 6px;
      font-size: 11px;
      color: var(--muted);
    }
    .meter-track {
      height: 8px;
      border-radius: 999px;
      background: rgba(47,116,255,0.08);
      overflow: hidden;
      position: relative;
    }
    .meter-track.danger {
      background: rgba(212,79,92,0.10);
    }
    .meter-fill {
      height: 100%;
      border-radius: inherit;
      background: linear-gradient(90deg, #7db8ff 0%, #4d8dff 100%);
    }
    .meter-track.danger .meter-fill {
      background: linear-gradient(90deg, #f7a3ad 0%, #d44f5c 100%);
    }
    .matrix-note {
      margin-top: 8px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.4;
      min-height: 34px;
    }
    .pair-modal {
      position: fixed;
      inset: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 28px 18px;
      z-index: 60;
    }
    .pair-modal.hidden { display: none; }
    .pair-modal-backdrop {
      position: absolute;
      inset: 0;
      background: rgba(12, 28, 49, 0.32);
      backdrop-filter: blur(7px);
    }
    .pair-modal-window {
      position: relative;
      width: min(1180px, 100%);
      max-height: min(92vh, 980px);
      border-radius: 24px;
      overflow: hidden;
      border: 1px solid rgba(255,255,255,0.65);
      background: rgba(255,255,255,0.92);
      box-shadow: 0 28px 56px rgba(20, 45, 78, 0.20);
    }
    .pair-modal-titlebar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 16px;
      color: #fff;
      background: linear-gradient(180deg, var(--bluebar-2) 0%, var(--bluebar-1) 100%);
      border-bottom: 1px solid rgba(255,255,255,0.18);
    }
    .pair-modal-titlecopy strong {
      display: block;
      font-size: 18px;
      line-height: 1.2;
    }
    .pair-modal-titlecopy span {
      display: block;
      font-size: 12px;
      opacity: 0.90;
      margin-top: 2px;
    }
    .pair-modal-actions {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .win-close {
      appearance: none;
      width: 36px;
      height: 36px;
      border-radius: 10px;
      border: 1px solid rgba(255,255,255,0.26);
      background: rgba(255,255,255,0.20);
      color: white;
      font-size: 22px;
      line-height: 1;
      cursor: pointer;
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.24);
    }
    .pair-modal-body {
      padding: 16px;
      overflow: auto;
      max-height: calc(92vh - 64px);
      background:
        radial-gradient(circle at top left, rgba(125,184,255,0.20), transparent 30%),
        linear-gradient(180deg, rgba(249,251,255,1) 0%, rgba(238,245,255,1) 100%);
    }
    .pair-modal-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.18fr) minmax(280px, 0.82fr);
      gap: 14px;
      align-items: start;
      margin-top: 14px;
    }
    .pair-stat-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .stat-tile {
      padding: 12px;
      border-radius: 16px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.88);
      box-shadow: 0 8px 18px rgba(39,72,119,0.05);
    }
    .stat-tile span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: .03em;
    }
    .stat-tile strong {
      display: block;
      font-size: 18px;
      line-height: 1.15;
    }
    .stat-tile small {
      display: block;
      color: var(--muted);
      font-size: 11px;
      margin-top: 4px;
      line-height: 1.35;
    }
    .pair-timeframe-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
    }
    .tf-chip {
      appearance: none;
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 7px 11px;
      font-size: 12px;
      font-weight: 700;
      color: #345b8e;
      background: rgba(255,255,255,0.88);
      cursor: pointer;
    }
    .tf-chip.active {
      background: rgba(47,116,255,0.12);
      border-color: rgba(47,116,255,0.22);
      color: #214d90;
    }
    .detail-chart {
      width: 100%;
      height: 260px;
      display: block;
      border-radius: 14px;
      background: rgba(255,255,255,0.78);
      border: 1px solid rgba(24,48,79,0.08);
    }
    .chart-caption {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
      margin-top: 10px;
    }
    .chart-hover-time {
      margin-top: 8px;
      padding: 8px 10px;
      border-radius: 12px;
      border: 1px solid rgba(47,116,255,0.16);
      background: linear-gradient(180deg, rgba(47,116,255,0.08), rgba(255,255,255,0.78));
      color: #214d90;
      font-size: 12px;
      line-height: 1.35;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .chart-hover-time span {
      color: var(--muted);
      font-weight: 700;
    }
    .chart-hover-time strong {
      color: #163a70;
      font-weight: 800;
    }
    .title-soft {
      color: var(--muted);
      font-size: 11px;
      font-weight: 700;
    }
    .pair-mini-table {
      min-width: 0;
      width: 100%;
    }
    .pair-mini-table th, .pair-mini-table td {
      font-size: 12px;
      padding: 8px 9px;
    }
    .pair-mini-note {
      margin-top: 8px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }
    .label-badge, .score-chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      border: 1px solid transparent;
      white-space: nowrap;
    }
    .label-badge.good { background: rgba(25,165,107,0.12); color: #0f8155; border-color: rgba(25,165,107,0.18); }
    .label-badge.warn { background: rgba(198,136,26,0.12); color: #94671b; border-color: rgba(198,136,26,0.18); }
    .label-badge.bad { background: rgba(212,79,92,0.12); color: #b63849; border-color: rgba(212,79,92,0.18); }
    .label-badge.flat { background: rgba(47,116,255,0.10); color: #255497; border-color: rgba(47,116,255,0.18); }
    .score-chip { background: rgba(255,255,255,0.82); border-color: var(--line); color: #425c7f; }
    .chip-grid { display: flex; flex-wrap: wrap; gap: 8px; }
    .note-box {
      padding: 12px 14px;
      border: 1px solid var(--line);
      border-radius: 14px;
      background: rgba(255,255,255,0.80);
      color: var(--muted);
      line-height: 1.55;
      font-size: 13px;
    }
    .guide-box {
      background: linear-gradient(180deg, rgba(255,255,255,0.88), rgba(241,247,255,0.84));
    }
    .guide-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-top: 10px;
    }
    .guide-item {
      padding: 10px;
      border-radius: 12px;
      border: 1px solid rgba(47,116,255,0.12);
      background: rgba(255,255,255,0.72);
    }
    .guide-item b {
      display: block;
      color: var(--text);
      margin-bottom: 4px;
      font-size: 12px;
    }
    .guide-item span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }
    .universe-control-card {
      min-height: 190px;
    }
    .universe-controls {
      display: grid;
      gap: 7px;
      margin-top: 10px;
    }
    .universe-controls .quick-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 96px;
      gap: 7px;
      align-items: center;
    }
    .universe-controls input,
    .universe-controls select {
      min-height: 34px;
      padding: 7px 9px;
      border-radius: 10px;
      font-size: 12px;
    }
    .tiny-btn {
      width: 100%;
      justify-content: center;
      padding: 8px 10px;
      font-size: 12px;
    }
    .universe-status {
      font-size: 11px;
      line-height: 1.35;
      color: var(--muted);
    }
    @media (max-width: 760px) {
      .guide-grid { grid-template-columns: 1fr; }
      .universe-controls .quick-row { grid-template-columns: 1fr; }
    }
    .model-card {
      padding: 12px;
      border-radius: 16px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.84);
      margin-top: 10px;
    }
    .model-card strong { display: block; font-size: 13px; margin-bottom: 4px; }
    .model-card .meta { color: var(--muted); font-size: 12px; }
    .toast {
      position: fixed;
      right: 18px;
      bottom: 18px;
      max-width: 420px;
      padding: 12px 14px;
      border-radius: 14px;
      background: rgba(255,255,255,0.94);
      border: 1px solid var(--line-strong);
      box-shadow: 0 14px 28px rgba(31,70,128,0.14);
      color: var(--text);
      display: none;
      z-index: 30;
    }
    .toast.bad { border-color: rgba(212,79,92,0.26); background: #fff5f6; }
    .muted { color: var(--muted); }
    .tiny { font-size: 11px; color: var(--muted); }
    .hidden { display: none !important; }

    @media (max-width: 1480px) {
      .workspace { grid-template-columns: 1fr; }
      .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .content-grid { grid-template-columns: 1fr; }
      .panel-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 980px) {
      .pair-modal-grid { grid-template-columns: 1fr; }
      .pair-stat-grid { grid-template-columns: 1fr; }
      .pair-modal-actions .btn { padding-inline: 10px; }
    }
    @media (max-width: 760px) {
      .cards { grid-template-columns: 1fr; }
      .form-row.two, .form-row.three { grid-template-columns: 1fr; }
      .title-copy h1 { font-size: 18px; }
      .titlebar { padding: 12px 14px; }
      .pair-modal { padding: 12px; }
      .pair-modal-window { width: 100%; border-radius: 18px; }
      .pair-modal-titlebar { padding: 10px 12px; }
      .pair-modal-actions { gap: 8px; }
      .pair-modal-actions .btn { display: none; }
    }

    /* Otomatik açılıp kapanan yan menüler */
    body { overflow-x: hidden; }
    .workspace {
      display: block !important;
      grid-template-columns: minmax(0, 1fr) !important;
      position: relative;
    }
    .content {
      width: 100%;
      min-width: 0;
    }
    .content-grid {
      grid-template-columns: minmax(0, 1fr) !important;
    }
    .drawer-panel {
      position: fixed;
      top: 86px;
      width: min(410px, calc(100vw - 58px));
      max-height: calc(100vh - 106px);
      overflow-y: auto;
      overscroll-behavior: contain;
      z-index: 45;
      transition: transform .32s ease, opacity .24s ease, box-shadow .24s ease;
      will-change: transform;
      scrollbar-width: thin;
    }
    .left-drawer {
      left: 16px;
      transform: translateX(0);
    }
    .right-drawer {
      right: 16px;
      transform: translateX(0);
    }
    body.drawer-left-collapsed .left-drawer {
      transform: translateX(calc(-100% - 34px));
      pointer-events: none;
      opacity: .98;
    }
    body.drawer-right-collapsed .right-drawer {
      transform: translateX(calc(100% + 34px));
      pointer-events: none;
      opacity: .98;
    }
    body.drawer-left-open .left-drawer,
    body.drawer-right-open .right-drawer {
      pointer-events: auto;
    }
    .drawer-tab {
      position: fixed;
      top: 50%;
      z-index: 56;
      border: 1px solid rgba(47,116,255,0.28);
      background: linear-gradient(180deg, #ffffff 0%, #dfeaff 100%);
      color: #214d90;
      border-radius: 999px;
      padding: 10px 12px;
      box-shadow: 0 12px 26px rgba(31,70,128,0.14);
      cursor: pointer;
      font-size: 12px;
      font-weight: 800;
      letter-spacing: .02em;
      white-space: nowrap;
      writing-mode: vertical-rl;
      transition: transform .18s ease, box-shadow .18s ease, opacity .18s ease;
    }
    .drawer-tab:hover {
      box-shadow: 0 16px 30px rgba(31,70,128,0.20);
    }
    .drawer-tab-left {
      left: 5px;
      transform: translateY(-50%) rotate(180deg);
    }
    .drawer-tab-right {
      right: 5px;
      transform: translateY(-50%);
    }
    .side-rail .panel {
      width: 100%;
    }
    .drawer-panel .panel {
      box-shadow: 0 14px 32px rgba(31,70,128,0.12);
    }
    .drawer-panel {
      background: linear-gradient(180deg, rgba(11, 24, 47, 0.97), rgba(20, 39, 74, 0.96));
      border: 1px solid rgba(137, 180, 255, 0.28);
      border-radius: 24px;
      padding: 10px;
      box-shadow: 0 26px 62px rgba(7, 18, 38, 0.32);
    }
    .drawer-panel .panel {
      background: linear-gradient(180deg, rgba(255,255,255,0.10), rgba(255,255,255,0.055));
      border-color: rgba(172, 202, 255, 0.20);
      color: rgba(240, 246, 255, 0.92);
      box-shadow: 0 12px 28px rgba(0, 0, 0, 0.16);
    }
    .drawer-panel .panel h2,
    .drawer-panel .panel h3,
    .drawer-panel .panel strong,
    .drawer-panel .matrix-pair {
      color: #f7fbff;
    }
    .drawer-panel .panel p.desc,
    .drawer-panel label,
    .drawer-panel .mini-note,
    .drawer-panel .step-label,
    .drawer-panel .status-meta,
    .drawer-panel .status-meta .meta,
    .drawer-panel .model-card .meta,
    .drawer-panel .meter-row,
    .drawer-panel .matrix-meta,
    .drawer-panel .matrix-note {
      color: rgba(224, 236, 255, 0.76);
    }
    .drawer-panel .step-dot {
      background: linear-gradient(180deg, #8bd7ff 0%, #5b8cff 100%);
      box-shadow: 0 0 0 4px rgba(93, 150, 255, 0.18);
    }
    .drawer-panel input,
    .drawer-panel select,
    .drawer-panel textarea {
      background: rgba(255,255,255,0.10);
      color: #f7fbff;
      border-color: rgba(174, 205, 255, 0.25);
    }
    .drawer-panel input::placeholder,
    .drawer-panel textarea::placeholder {
      color: rgba(224, 236, 255, 0.56);
    }
    .drawer-panel option {
      color: #14223a;
    }
    .drawer-panel .btn {
      background: rgba(255,255,255,0.12);
      color: #f7fbff;
      border-color: rgba(174,205,255,0.24);
      box-shadow: 0 10px 20px rgba(0,0,0,0.16);
    }
    .drawer-panel .btn.primary,
    .drawer-panel .btn.solid,
    .drawer-panel .btn.success,
    .drawer-panel .btn.warn,
    .drawer-panel .btn.danger {
      color: #fff;
    }
    .drawer-tab {
      background: linear-gradient(180deg, #152a52 0%, #264f91 100%);
      border-color: rgba(179, 209, 255, 0.34);
      color: #f8fbff;
      box-shadow: 0 16px 34px rgba(7, 18, 38, 0.24);
    }
    @media (max-width: 760px) {
      .drawer-panel {
        top: 70px;
        width: min(360px, calc(100vw - 44px));
        max-height: calc(100vh - 88px);
      }
      .drawer-tab {
        padding: 9px 10px;
        font-size: 11px;
      }
    }

  </style>
</head>
<body>
  <div class="app-shell">
    <div class="window">
      <div class="titlebar">
        <div class="titlebar-left">
          <div class="win-badge">AI</div>
          <div class="title-copy">
            <h1>Gate.io AI Research Trader</h1>
            <p id="marketNarrative" class="market-narrative">Piyasa koşulu ölçülüyor; trend yönü, LR-RSI mini backtest sonucu ve ilerleyen dönem beklentisi tarama sonrası burada görünecek.</p>
          </div>
        </div>
        <div class="window-controls"><span></span><span></span><span></span></div>
      </div>

      <button id="setupDrawerToggle" class="drawer-tab drawer-tab-left" type="button" aria-controls="setupDrawer" aria-expanded="true" onclick="toggleDrawer('left')" title="Kurulum, bağlantı ve risk menüsü">☰ Kurulum</button>
      <button id="portfolioDrawerToggle" class="drawer-tab drawer-tab-right" type="button" aria-controls="portfolioDrawer" aria-expanded="true" onclick="toggleDrawer('right')" title="Bot özeti, pozisyonlar ve emir geçmişi">☰ Özet</button>

      <div class="workspace">
        <aside id="setupDrawer" class="sidebar drawer-panel left-drawer" aria-label="Sistem durumu, bağlantı, LLM ve risk paneli">
          <div class="stack">
            <section class="panel">
              <div class="step-label"><span class="step-dot"></span> Sistem Durumu</div>
              <div class="status-list">
                <div class="status-row">
                  <div class="status-meta">
                    <strong>Gate.io API</strong>
                    <span id="gateStatusMeta">Henüz doğrulanmadı</span>
                  </div>
                  <div id="gateStatusPill" class="status-pill neutral"><span class="dot"></span>Bekliyor</div>
                </div>
                <div class="status-row">
                  <div class="status-meta">
                    <strong>OpenAI GPT-5.2 Pro</strong>
                    <span id="openaiStatusMeta">Henüz doğrulanmadı</span>
                  </div>
                  <div id="openaiStatusPill" class="status-pill neutral"><span class="dot"></span>Bekliyor</div>
                </div>
                <div class="status-row">
                  <div class="status-meta">
                    <strong>Anthropic Claude Sonnet 4</strong>
                    <span id="anthropicStatusMeta">Henüz doğrulanmadı</span>
                  </div>
                  <div id="anthropicStatusPill" class="status-pill neutral"><span class="dot"></span>Bekliyor</div>
                </div>
                <div class="status-row">
                  <div class="status-meta">
                    <strong>Bot Motoru</strong>
                    <span id="botLoopMeta">Kurulum bekliyor</span>
                  </div>
                  <div id="botLoopPill" class="status-pill neutral"><span class="dot"></span>Hazır Değil</div>
                </div>
              </div>
            </section>

            <section class="panel">
              <div class="step-label"><span class="step-dot"></span> 1. Gate.io bağlantısı</div>
              <p class="desc">Gate.io içinde API anahtarını üret, spot/unified işlem yetkisini ver, ardından burada doğrula. Başarılı olduğunda yanında tik göreceksin.</p>
              <div class="form-row">
                <div>
                  <label for="gateApiKey">Gate API Key</label>
                  <input id="gateApiKey" type="password" placeholder="gate key" />
                </div>
                <div>
                  <label for="gateApiSecret">Gate API Secret</label>
                  <input id="gateApiSecret" type="password" placeholder="gate secret" />
                </div>
                <div class="form-row two">
                  <div>
                    <label for="gateAccountMode">Hesap modu</label>
                    <select id="gateAccountMode">
                      <option value="unified">Unified</option>
                      <option value="spot">Spot</option>
                    </select>
                  </div>
                  <div>
                    <label for="gateBaseUrl">Base URL</label>
                    <input id="gateBaseUrl" type="text" value="https://api.gateio.ws/api/v4" />
                  </div>
                </div>
              </div>
              <div class="toolbar">
                <button class="btn solid" onclick="connectGate()">Gate'i Doğrula</button>
              </div>
              <div class="mini-note" id="gateHint">Anahtarlar yalnızca bu sunucuda yerel dosyaya kaydedilir. Panelden maskeli hali gösterilir.</div>
            </section>

            <section class="panel">
              <div class="step-label"><span class="step-dot"></span> 2. Tarayıcı eşleşmesi</div>
              <p class="desc">Tarama modu artık sabit 120 pair değil. Tüm market, otomatik pencere veya manuel sınır seçebilirsin.</p>
              <div class="form-row two">
                <div>
                  <label for="pairScanMode">Taranacak pair modu</label>
                  <select id="pairScanMode" onchange="toggleManualPairLimit()">
                    <option value="auto">Auto</option>
                    <option value="manual">Manual</option>
                    <option value="all">All market</option>
                  </select>
                </div>
                <div>
                  <label for="pairScanLimit">Manuel pair sayısı</label>
                  <input id="pairScanLimit" type="number" min="1" max="600" value="180" />
                </div>
              </div>
              <div class="toolbar">
                <button class="btn primary" onclick="saveBotSettings()">Tarama ayarlarını kaydet</button>
                <button class="btn warn" onclick="triggerScan()">Tarama başlat</button>
              </div>
            </section>

            <section class="panel">
              <div class="step-label"><span class="step-dot"></span> 3. Karar LLM modu</div>
              <p class="desc">Tek model ya da iki model komitesi seçebilirsin. İki modelde emir ancak skor/oy birliğiyle daha sıkı geçer.</p>
              <div class="form-row two">
                <div>
                  <label for="llmSelectionMode">Karar yapısı</label>
                  <select id="llmSelectionMode" onchange="toggleSingleProvider()">
                    <option value="single">Tek model</option>
                    <option value="dual">Çift model komitesi</option>
                  </select>
                </div>
                <div>
                  <label for="singleProvider">Tek model sağlayıcı</label>
                  <select id="singleProvider">
                    <option value="openai">OpenAI GPT-5.2 Pro</option>
                    <option value="anthropic">Anthropic Claude Sonnet 4</option>
                  </select>
                </div>
              </div>

              <div class="model-card">
                <strong>OpenAI GPT-5.2 Pro</strong>
                <div class="meta">Sabit model kimliği: <code>gpt-5.2-pro</code></div>
                <div style="margin-top: 10px;">
                  <label for="openaiApiKey">OpenAI API Key</label>
                  <input id="openaiApiKey" type="password" placeholder="sk-..." />
                </div>
                <div class="toolbar">
                  <button class="btn primary" onclick="connectOpenAI()">OpenAI'ı Doğrula</button>
                </div>
              </div>

              <div class="model-card">
                <strong>Anthropic Claude Sonnet 4</strong>
                <div class="meta">Sabit model kimliği: <code>claude-sonnet-4-20250514</code></div>
                <div style="margin-top: 10px;">
                  <label for="anthropicApiKey">Anthropic API Key</label>
                  <input id="anthropicApiKey" type="password" placeholder="sk-ant-..." />
                </div>
                <div class="toolbar">
                  <button class="btn primary" onclick="connectAnthropic()">Anthropic'i Doğrula</button>
                </div>
              </div>

              <div class="toolbar">
                <button class="btn primary" onclick="saveLlmMode()">LLM modunu kaydet</button>
              </div>
            </section>

            <section class="panel">
              <div class="step-label"><span class="step-dot"></span> 4. Yürütme ve risk</div>
              <p class="desc">Varsayılan güvenli mod paper/shadow'dur. Colab test profilinde live emir varsayılan olarak kilitlidir.</p>
              <div class="form-row two">
                <div>
                  <label for="executionMode">İşlem modu</label>
                  <select id="executionMode">
                    <option value="paper">Paper</option>
                    <option value="shadow">Shadow / emir yok</option>
                    <option value="live">Live (Colab testte kilitli)</option>
                  </select>
                </div>
                <div>
                  <label for="decisionInterval">Karar aralığı (sn)</label>
                  <input id="decisionInterval" type="number" min="60" max="3600" value="300" />
                </div>
              </div>
              <div class="form-row two">
                <div>
                  <label for="orderQuoteUsdt">İşlem başı bütçe (USDT)</label>
                  <input id="orderQuoteUsdt" type="number" min="5" step="0.1" value="25" />
                </div>
                <div>
                  <label for="startingCashUsdt">Paper başlangıç nakdi (USDT)</label>
                  <input id="startingCashUsdt" type="number" min="50" step="1" value="1000" />
                </div>
              </div>
              <div class="form-row three">
                <div>
                  <label for="maxOpenPositions">Maks açık pozisyon</label>
                  <input id="maxOpenPositions" type="number" min="1" max="30" value="5" />
                </div>
                <div>
                  <label for="maxOrdersPerCycle">Döngü başı emir</label>
                  <input id="maxOrdersPerCycle" type="number" min="1" max="10" value="2" />
                </div>
                <div>
                  <label for="maxCandidates">LLM aday sayısı</label>
                  <input id="maxCandidates" type="number" min="3" max="20" value="8" />
                </div>
              </div>
              <div class="form-row three">
                <div>
                  <label for="minDecisionScore">Min BUY skoru</label>
                  <input id="minDecisionScore" type="number" min="40" max="95" value="68" />
                </div>
                <div>
                  <label for="minSellScore">Min SELL skoru</label>
                  <input id="minSellScore" type="number" min="40" max="95" value="62" />
                </div>
                <div>
                  <label for="cooldownMinutes">Cooldown (dk)</label>
                  <input id="cooldownMinutes" type="number" min="0" max="1440" value="45" />
                </div>
              </div>
              <div class="toolbar">
                <button class="btn primary" onclick="saveBotSettings()">Bot ayarlarını kaydet</button>
                <button class="btn success" onclick="startBot()">Botu Başlat</button>
                <button class="btn danger" onclick="stopBot()">Botu Durdur</button>
                <button class="btn warn" onclick="runCycle()">Tek Döngü Çalıştır</button>
              </div>
              <div class="mini-note">Live modda sistem spot market emri verir. Short/kaldıraç/margin tarafı bu sürümde kapalı tutuldu.</div>
            </section>
          </div>
        </aside>

        <main class="content">
          <section class="cards">
            <div class="metric-card">
              <div class="label">Tarama Durumu</div>
              <div class="value" id="scanStatusValue">—</div>
              <div class="sub" id="scanStatusSub">Veri bekleniyor</div>
            </div>
            <div class="metric-card universe-control-card">
              <div class="label">Taranan Evren</div>
              <div class="value" id="universeValue">0</div>
              <div class="sub" id="universeSub">Aktif pair sayısı</div>
              <div class="universe-controls" aria-label="Hızlı evren taraması">
                <div class="quick-row">
                  <select id="quickUniverseMode" onchange="toggleQuickUniverseLimit()" aria-label="Evren modu">
                    <option value="manual">Girilen adet</option>
                    <option value="auto">Auto pencere</option>
                    <option value="all">Tüm market</option>
                  </select>
                  <input id="quickUniverseLimit" type="number" min="1" max="600" value="180" aria-label="Taranacak pair sayısı" />
                </div>
                <button class="btn tiny-btn" id="quickUniverseScanBtn" type="button" onclick="quickUniverseScan()">Bu evreni hızlı tara</button>
                <div class="universe-status" id="quickUniverseHint">Girilen değeri kullanarak yeni tarama başlatır.</div>
              </div>
            </div>
            <div class="metric-card">
              <div class="label">Komite Kararı</div>
              <div class="value" id="committeeValue">—</div>
              <div class="sub" id="committeeSub">LLM portföy bias</div>
            </div>
            <div class="metric-card">
              <div class="label">Portföy Özsermaye</div>
              <div class="value" id="equityValue">—</div>
              <div class="sub" id="equitySub">Paper/live tahmini</div>
            </div>
          </section>

          <section class="content-grid">
            <div class="stack">
              <section class="panel">
                <div style="display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:10px;">
                  <div>
                    <h2>Top fırsatlar ve piyasa matrisi</h2>
                    <p class="desc" style="margin-bottom:0;">Tarayıcı tüm marketi gezer, burada LLM'e gidecek en kuvvetli kurulumları ve riskli alanları görürsün.</p>
                  </div>
                  <div class="toolbar" style="margin-top:0;">
                    <button class="btn" id="refreshAllBtn" onclick="refreshAll()">Yenile</button>
                    <a class="btn" href="/api/export_consensus.csv" target="_blank" rel="noopener">CSV indir</a>
                  </div>
                </div>
                <div class="chip-grid" id="regimeChips"></div>
                <div class="matrix-grid" id="marketMatrixGrid" style="margin-top:12px;">
                  <div class="note-box muted">Piyasa matrisi için veri bekleniyor…</div>
                </div>
                <div class="table-wrap" style="margin-top:12px;">
                  <table>
                    <thead>
                      <tr>
                        <th>Pair</th>
                        <th>Etiket</th>
                        <th>Konsensüs</th>
                        <th>Hazard</th>
                        <th>Likidite</th>
                        <th>Q / Resilience</th>
                        <th>Not</th>
                      </tr>
                    </thead>
                    <tbody id="consensusTableBody">
                      <tr><td colspan="7" class="muted">Veri bekleniyor…</td></tr>
                    </tbody>
                  </table>
                </div>
              </section>

              <section class="panel">
                <h2>Komite karar geçmişi</h2>
                <p class="desc">Tek model ya da çift model modundan çıkan en son kararlar burada tutulur. Çift model modunda BUY/SELL daha sıkı filtrelenir.</p>
                <div class="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Zaman</th>
                        <th>Pair</th>
                        <th>Aksiyon</th>
                        <th>Skor</th>
                        <th>Yürütme</th>
                        <th>Model oyları</th>
                        <th>Gerekçe</th>
                      </tr>
                    </thead>
                    <tbody id="decisionTableBody">
                      <tr><td colspan="7" class="muted">Karar bekleniyor…</td></tr>
                    </tbody>
                  </table>
                </div>
              </section>
            </div>

            <div id="portfolioDrawer" class="stack side-rail drawer-panel right-drawer" aria-label="Bot özeti, pozisyonlar ve emir geçmişi paneli">
              <section class="panel">
                <h2>Bot özeti</h2>
                <div class="status-list">
                  <div class="status-row">
                    <div class="status-meta">
                      <strong>Çalışma durumu</strong>
                      <span id="botStatusMeta">—</span>
                    </div>
                    <div id="botStatusPill" class="status-pill neutral"><span class="dot"></span>—</div>
                  </div>
                  <div class="status-row">
                    <div class="status-meta">
                      <strong>Son tarama</strong>
                      <span id="lastScanMeta">—</span>
                    </div>
                    <div id="scanAgePill" class="status-pill neutral"><span class="dot"></span>—</div>
                  </div>
                  <div class="status-row">
                    <div class="status-meta">
                      <strong>Aktif modeller</strong>
                      <span id="activeModelsMeta">—</span>
                    </div>
                    <div id="activeModelsPill" class="status-pill neutral"><span class="dot"></span>—</div>
                  </div>
                </div>
                <div class="note-box" style="margin-top:12px;" id="committeeSummaryBox">Komite özeti bekleniyor…</div>
              </section>

              <section class="panel">
                <h2>Pozisyonlar ve nakit</h2>
                <div class="chip-grid" id="portfolioChips"></div>
                <div class="table-wrap" style="margin-top:12px;">
                  <table>
                    <thead>
                      <tr>
                        <th>Pair</th>
                        <th>Miktar</th>
                        <th>Ort. Giriş</th>
                        <th>Son Fiyat</th>
                        <th>Değer</th>
                        <th>PnL %</th>
                      </tr>
                    </thead>
                    <tbody id="positionsTableBody">
                      <tr><td colspan="6" class="muted">Açık pozisyon yok…</td></tr>
                    </tbody>
                  </table>
                </div>
              </section>

              <section class="panel">
                <h2>Emir geçmişi</h2>
                <div class="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Zaman</th>
                        <th>Pair</th>
                        <th>Yön</th>
                        <th>Mod</th>
                        <th>Tutar / Boyut</th>
                        <th>Fiyat</th>
                      </tr>
                    </thead>
                    <tbody id="ordersTableBody">
                      <tr><td colspan="6" class="muted">Henüz emir yok…</td></tr>
                    </tbody>
                  </table>
                </div>
              </section>
            </div>
          </section>

          <section class="panel-grid">
            <section class="panel">
              <h2>İş kuyruğu ve ilerleme</h2>
              <div class="chip-grid" id="jobChips"></div>
              <div class="note-box" id="jobProgressBox" style="margin-top:12px;">Tarama kuyruğu bekleniyor…</div>
            </section>
            <section class="panel">
              <h2>Canlı kullanım rehberi</h2>
              <div class="note-box guide-box">
                <strong>Skorları nasıl okumalı?</strong>
                <div class="guide-grid">
                  <div class="guide-item"><b>Sinyal / Güven</b><span>Sinyal, kurulumun yön ve fırsat gücünü; güven ise modelin bu okumaya ne kadar emin yaklaştığını gösterir. Sinyal yüksek ama güven düşükse pozisyon boyutu azaltılmalı.</span></div>
                  <div class="guide-item"><b>Quality</b><span>Trend kalitesi, q-prob, resilience, likidite ve hazard dengesiyle oluşan birleşik kalite puanıdır. 65+ değerlerde kurulum izleme listesine alınır.</span></div>
                  <div class="guide-item"><b>Risk / Hazard</b><span>Pump riski, düşüş eğilimi, kırılgan hacim ve likidite zayıflığı birlikte ölçülür. Hazard 65 üstündeyse canlı emir yerine paper/doğrulama önerilir.</span></div>
                  <div class="guide-item"><b>Fragility</b><span>Kurulumun bozulma hassasiyetidir. Fragility yüksek, Durability düşük ise stop alanı genişlemeyebilir; işlem yerine bekleme daha sağlıklıdır.</span></div>
                  <div class="guide-item"><b>Takip gücü</b><span>Fiyatın sinyali devam ettirme ihtimalini gösterir. Followthrough 60+ ve LR-RSI yukarı eğimli ise breakout/retest daha anlamlı olur.</span></div>
                  <div class="guide-item"><b>Durability</b><span>Kurulumun farklı mumlarda korunma gücüdür. Q-prob ve resilience ile birlikte okunur; tek başına alım emri sebebi değildir.</span></div>
                  <div class="guide-item"><b>Trend / Kurulum</b><span>Trend kalitesi ile breakout potansiyelini birlikte gösterir. İlk sayı trend yapısı, ikinci sayı kurulum tetik yoğunluğu olarak okunur.</span></div>
                  <div class="guide-item"><b>Dip</b><span>Dipten toparlanma olasılığıdır. Dip puanı yüksekken Hazard da yüksekse “düşen bıçak” riski vardır; dönüş teyidi beklenmelidir.</span></div>
                </div>
                <div class="pair-mini-note">Grafiklerde imleci hareket ettirdiğinde ilgili mumun tarih-saat bilgisini ve o andaki değerleri grafiğin altında görebilirsin. Taranan Evren kartındaki hızlı tarama alanı girilen pair sayısına göre yeni bir full scan kuyruğa alır.</div>
              </div>
            </section>
          </section>
        </main>
      </div>
    </div>
  </div>


  <div id="pairModal" class="pair-modal hidden" aria-hidden="true">
    <div class="pair-modal-backdrop" onclick="closePairModal()"></div>
    <div class="pair-modal-window" role="dialog" aria-modal="true" aria-labelledby="pairModalTitle">
      <div class="pair-modal-titlebar">
        <div class="pair-modal-titlecopy">
          <strong id="pairModalTitle">Pair detayı</strong>
          <span id="pairModalSubtitle">Veri bekleniyor…</span>
        </div>
        <div class="pair-modal-actions">
          <button id="pairModalRefreshBtn" class="btn" type="button" onclick="refreshActivePairModal(true)">Canlı yenile</button>
          <a id="pairModalTradeLink" class="btn" href="#" target="_blank" rel="noopener">Gate sayfası</a>
          <button class="win-close" type="button" aria-label="Kapat" onclick="closePairModal()">×</button>
        </div>
      </div>
      <div class="pair-modal-body">
        <div class="chip-grid" id="pairModalChips"></div>
        <div class="pair-timeframe-tabs" id="pairModalTimeframes"></div>
        <div class="pair-modal-grid">
          <div class="stack">
            <div class="note-box" id="pairModalOpinion">Detay yükleniyor…</div>
            <section class="panel">
              <h3>Q-ağırlıklı LR-RSI ve regresyon bantları</h3>
              <canvas id="pairRsiCanvas" class="detail-chart"></canvas>
              <div class="chart-hover-time" id="pairRsiHoverTime"><span>İmleç zamanı</span><strong>Son mum bekleniyor</strong></div>
              <div class="chart-caption" id="pairRsiCaption">—</div>
            </section>
            <section class="panel">
              <h3>Lineer regresyon destekli Bollinger fiyat kanalı <span class="title-soft">(LR-RSI kaynaklı)</span></h3>
              <canvas id="pairPriceCanvas" class="detail-chart"></canvas>
              <div class="chart-hover-time" id="pairPriceHoverTime"><span>İmleç zamanı</span><strong>Son mum bekleniyor</strong></div>
              <div class="chart-caption" id="pairPriceCaption">—</div>
            </section>
          </div>
          <div class="stack">
            <section class="panel">
              <h3>İlgili temel skorlar</h3>
              <div class="pair-stat-grid" id="pairModalStats"></div>
            </section>
            <section class="panel">
              <h3>Timeframe matrisi</h3>
              <div class="table-wrap">
                <table class="pair-mini-table">
                  <thead>
                    <tr>
                      <th>TF</th>
                      <th>Kategori</th>
                      <th>Skor</th>
                      <th>Risk</th>
                      <th>Takip</th>
                      <th>Day.</th>
                    </tr>
                  </thead>
                  <tbody id="pairModalFrameBody">
                    <tr><td colspan="6" class="muted">Detay bekleniyor…</td></tr>
                  </tbody>
                </table>
              </div>
              <div class="pair-mini-note" id="pairModalFrameNote">Bu panel, tarayıcının timeframe bazlı görünümünü ve LR-RSI grafiğinin kaynak metriklerini birlikte gösterir.</div>
            </section>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div id="toast" class="toast"></div>


  <script>
    const COLAB_API_TOKEN = "__COLAB_API_TOKEN__";
    const state = {
      summary: null,
      bot: null,
      jobs: null,
      connectors: null,
      settings: null,
      consensus: [],
      pairDetail: null,
      pairDetailCache: {},
      activePair: null,
      refreshBusy: false,
      eventSource: null,
      drawerManual: { left: false, right: false },
      drawerTimers: { left: null, right: null }
    };

    function $(id) { return document.getElementById(id); }

    function setDrawer(side, open, manual) {
      const isLeft = side === "left";
      const body = document.body;
      const panel = $(isLeft ? "setupDrawer" : "portfolioDrawer");
      const toggle = $(isLeft ? "setupDrawerToggle" : "portfolioDrawerToggle");
      const openClass = isLeft ? "drawer-left-open" : "drawer-right-open";
      const collapsedClass = isLeft ? "drawer-left-collapsed" : "drawer-right-collapsed";
      if (manual) {
        state.drawerManual[side] = true;
        if (state.drawerTimers[side]) {
          clearTimeout(state.drawerTimers[side]);
          state.drawerTimers[side] = null;
        }
      }
      body.classList.toggle(openClass, !!open);
      body.classList.toggle(collapsedClass, !open);
      if (panel) panel.setAttribute("aria-hidden", open ? "false" : "true");
      if (toggle) {
        toggle.setAttribute("aria-expanded", open ? "true" : "false");
        toggle.title = open ? "Menüyü kapat" : "Menüyü aç";
      }
    }

    function toggleDrawer(side) {
      const collapsedClass = side === "left" ? "drawer-left-collapsed" : "drawer-right-collapsed";
      const isCollapsed = document.body.classList.contains(collapsedClass);
      setDrawer(side, isCollapsed, true);
    }

    function startAutoDrawers() {
      setDrawer("left", true, false);
      setDrawer("right", true, false);
      ["left", "right"].forEach((side) => {
        state.drawerManual[side] = false;
        if (state.drawerTimers[side]) clearTimeout(state.drawerTimers[side]);
      });
      state.drawerTimers.left = setTimeout(() => {
        if (!state.drawerManual.left) setDrawer("left", false, false);
      }, 3000);
      state.drawerTimers.right = setTimeout(() => {
        if (!state.drawerManual.right) setDrawer("right", false, false);
      }, 5000);
    }

    function escapeHtml(value) {
      return String(value == null ? "" : value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function clampPct(value) {
      const n = Number(value);
      if (!Number.isFinite(n)) return 0;
      return Math.max(0, Math.min(100, n));
    }

    function setStatusPill(id, kind, text) {
      const el = $(id);
      if (!el) return;
      el.className = `status-pill ${kind || "neutral"}`;
      el.innerHTML = `<span class="dot"></span>${escapeHtml(text || "—")}`;
    }

    function pairButtonHtml(pair, tradeUrl) {
      const safePair = escapeHtml(pair || "—");
      const url = String(tradeUrl || "#");
      const action = pair ? `openPairModal(${JSON.stringify(String(pair))})` : "";
      return `
        <div class="pair-action-group">
          <button type="button" class="pair-tag pair-action" onclick='${escapeHtml(action)}'>${safePair}</button>
          ${tradeUrl ? `<a class="pair-link-mini" href="${escapeHtml(url)}" target="_blank" rel="noopener" title="Gate sayfası">↗</a>` : ""}
        </div>
      `;
    }

    function meterRow(label, value, danger) {
      const safeValue = clampPct(value);
      return `
        <div class="meter-row">
          <span>${escapeHtml(label)}</span>
          <div class="meter-track ${danger ? "danger" : ""}"><div class="meter-fill" style="width:${safeValue}%;"></div></div>
          <strong>${numberFmt(safeValue, 0)}</strong>
        </div>
      `;
    }

    function statTile(label, value, meta) {
      return `
        <div class="stat-tile">
          <span>${escapeHtml(label)}</span>
          <strong>${escapeHtml(value == null || value === "" ? "—" : value)}</strong>
          <small>${escapeHtml(meta || "")}</small>
        </div>
      `;
    }

    function showToast(message, bad) {
      const el = $("toast");
      if (!el) return;
      el.textContent = message || "";
      el.className = "toast" + (bad ? " bad" : "");
      el.style.display = "block";
      clearTimeout(showToast._timer);
      showToast._timer = setTimeout(() => { el.style.display = "none"; }, 3200);
    }

    function apiHeaders(extra) {
      const headers = Object.assign({}, extra || {});
      if (COLAB_API_TOKEN && COLAB_API_TOKEN !== "__COLAB_API_TOKEN__") headers["X-Colab-API-Token"] = COLAB_API_TOKEN;
      return headers;
    }

    async function getJSON(url) {
      const res = await fetch(url, { cache: "no-store", headers: apiHeaders() });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || data.ok === false) {
        const msg = data.error || data.detail || (url + " " + res.status);
        throw new Error(msg);
      }
      return data;
    }

    async function postJSON(url, payload) {
      const res = await fetch(url, {
        method: "POST",
        headers: apiHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(payload || {})
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || data.ok === false) {
        const msg = data.error || data.detail || (url + " failed");
        throw new Error(msg);
      }
      return data;
    }

    function numberFmt(value, digits) {
      const n = Number(value);
      if (!Number.isFinite(n)) return "—";
      return n.toLocaleString("tr-TR", { maximumFractionDigits: digits == null ? 2 : digits, minimumFractionDigits: digits == null ? 0 : Math.min(digits, 2) });
    }

    function usdFmt(value) {
      const n = Number(value);
      if (!Number.isFinite(n)) return "—";
      return n.toLocaleString("tr-TR", { style: "currency", currency: "USD", maximumFractionDigits: 2 });
    }

    function buildStatusPill(kind, text) {
      const cls = kind || "neutral";
      return `<span class="status-pill ${cls}"><span class="dot"></span>${escapeHtml(text || "—")}</span>`;
    }

    function labelBadge(label) {
      const text = String(label || "—");
      let cls = "flat";
      if (["KONSENSÜS LİDER", "KONSENSÜS UZUN", "YAPILANMA", "ERKEN TOPARLANMA", "BUY"].includes(text)) cls = "good";
      else if (["AYI BASKISI", "UZAK DUR", "SELL"].includes(text)) cls = "bad";
      else if (["WAIT", "HOLD", "KARMA"].includes(text)) cls = "warn";
      return `<span class="label-badge ${cls}">${escapeHtml(text)}</span>`;
    }

    function setStatusBlock(prefix, connected, meta) {
      const metaEl = $(prefix + "StatusMeta");
      if (metaEl) metaEl.textContent = meta || (connected ? "Bağlandı" : "Bağlı değil");
      setStatusPill(prefix + "StatusPill", connected ? "ok" : "bad", connected ? "Bağlı" : "Bağlı Değil");
    }

    function toggleManualPairLimit() {
      const mode = $("pairScanMode").value;
      $("pairScanLimit").disabled = mode !== "manual";
    }

    function toggleQuickUniverseLimit() {
      const modeEl = $("quickUniverseMode");
      const limitEl = $("quickUniverseLimit");
      if (!modeEl || !limitEl) return;
      const manual = modeEl.value === "manual";
      limitEl.disabled = !manual;
      const hint = $("quickUniverseHint");
      if (hint) {
        hint.textContent = manual
          ? "Girilen pair sayısı ile yeni ve zorunlu full scan başlatır."
          : (modeEl.value === "all" ? "Limit yok: Gate.io USDT evreninin tamamı taranır." : "Auto pencere: sistem likidite ve hacme göre hızlı evren seçer.");
      }
    }

    function syncQuickUniverseControls(settings) {
      if (!settings) return;
      const mode = settings.pair_scan_mode || "auto";
      const limit = settings.pair_scan_limit != null ? settings.pair_scan_limit : 180;
      if ($("quickUniverseMode")) $("quickUniverseMode").value = mode;
      if ($("quickUniverseLimit")) $("quickUniverseLimit").value = limit;
      toggleQuickUniverseLimit();
    }

    function toggleSingleProvider() {
      const mode = $("llmSelectionMode").value;
      $("singleProvider").disabled = mode !== "single";
    }

    function collectSettings() {
      return {
        execution_mode: $("executionMode").value,
        llm_selection_mode: $("llmSelectionMode").value,
        single_provider: $("singleProvider").value,
        pair_scan_mode: $("pairScanMode").value,
        pair_scan_limit: Number($("pairScanLimit").value || 0),
        decision_interval_seconds: Number($("decisionInterval").value || 300),
        order_quote_usdt: Number($("orderQuoteUsdt").value || 25),
        starting_cash_usdt: Number($("startingCashUsdt").value || 1000),
        max_open_positions: Number($("maxOpenPositions").value || 5),
        max_orders_per_cycle: Number($("maxOrdersPerCycle").value || 2),
        max_candidates: Number($("maxCandidates").value || 8),
        min_decision_score: Number($("minDecisionScore").value || 68),
        min_sell_score: Number($("minSellScore").value || 62),
        cooldown_minutes: Number($("cooldownMinutes").value || 45)
      };
    }

    function applySettings(settings) {
      if (!settings) return;
      state.settings = settings;
      $("executionMode").value = settings.execution_mode || "paper";
      $("llmSelectionMode").value = settings.llm_selection_mode || "single";
      $("singleProvider").value = settings.single_provider || "openai";
      $("pairScanMode").value = settings.pair_scan_mode || "auto";
      $("pairScanLimit").value = settings.pair_scan_limit != null ? settings.pair_scan_limit : 180;
      $("decisionInterval").value = settings.decision_interval_seconds != null ? settings.decision_interval_seconds : 300;
      $("orderQuoteUsdt").value = settings.order_quote_usdt != null ? settings.order_quote_usdt : 25;
      $("startingCashUsdt").value = settings.starting_cash_usdt != null ? settings.starting_cash_usdt : 1000;
      $("maxOpenPositions").value = settings.max_open_positions != null ? settings.max_open_positions : 5;
      $("maxOrdersPerCycle").value = settings.max_orders_per_cycle != null ? settings.max_orders_per_cycle : 2;
      $("maxCandidates").value = settings.max_candidates != null ? settings.max_candidates : 8;
      $("minDecisionScore").value = settings.min_decision_score != null ? settings.min_decision_score : 68;
      $("minSellScore").value = settings.min_sell_score != null ? settings.min_sell_score : 62;
      $("cooldownMinutes").value = settings.cooldown_minutes != null ? settings.cooldown_minutes : 45;
      syncQuickUniverseControls(settings);
      toggleManualPairLimit();
      toggleSingleProvider();
    }

    function renderMarketNarrative(summary) {
      const el = $("marketNarrative");
      if (!el) return;
      const regime = (summary && summary.market_regime) || {};
      const label = regime.label || regime.regime || "Piyasa ölçülüyor";
      const current = regime.current_sentence || "Genel piyasa yönü henüz yeterli veriyle ölçülmedi.";
      const expectation = regime.expectation_sentence || "İlerleyen döneme dair beklenti için önce yeni bir full scan tamamlanmalı.";
      const psychology = regime.psychology_sentence || "Disiplinli trader, sinyal yokken beklemeyi de pozisyon kabul eder.";
      const bt = regime.backtest_trades
        ? ` Mini backtest: ${numberFmt(regime.backtest_win_rate, 1)}% win-rate, ${numberFmt(regime.backtest_edge_pct, 2)}% edge, ${numberFmt(regime.backtest_trades, 0)} sinyal.`
        : " Mini backtest için yeterli geçmiş sinyal bekleniyor.";
      el.innerHTML = `<strong>${escapeHtml(label)}:</strong> ${escapeHtml(current)} ${escapeHtml(psychology)} <strong>İlerleyen dönem beklentisi:</strong> ${escapeHtml(expectation)}${escapeHtml(bt)}`;
    }

    function renderRegime(summary) {
      const regime = (summary && summary.market_regime) || {};
      const items = [
        ["Piyasa rejimi", regime.label || regime.regime || "—"],
        ["Trend yönü", regime.trend_direction || "—"],
        ["Bullish %", numberFmt(regime.bullish_pct, 1)],
        ["Bearish %", numberFmt(regime.bearish_pct, 1)],
        ["Avg signal", numberFmt(regime.avg_signal, 1)],
        ["Avg hazard", numberFmt(regime.avg_hazard, 1)],
        ["LR-RSI backtest", regime.backtest_trades ? `${numberFmt(regime.backtest_win_rate, 1)}% / ${numberFmt(regime.backtest_edge_pct, 2)}%` : "—"]
      ];
      $("regimeChips").innerHTML = items.map(([k, v]) => `<span class="score-chip"><strong>${k}:</strong>&nbsp;${v}</span>`).join("");
      renderMarketNarrative(summary);
    }

    function renderMarketMatrix(rows) {
      const grid = $("marketMatrixGrid");
      if (!grid) return;
      if (!rows || !rows.length) {
        grid.innerHTML = `<div class="note-box muted">Piyasa matrisi için veri bekleniyor…</div>`;
        return;
      }
      const leaders = rows.slice(0, 10);
      grid.innerHTML = leaders.map((row, index) => {
        const note = escapeHtml(((row.playbook_brief || row.anchor_note || "").slice(0, 88)) || "Kurulum notu bekleniyor.");
        return `
          <button type="button" class="matrix-card" onclick='openPairModal(${JSON.stringify(String(row.pair || ""))})'>
            <div class="matrix-top">
              <span class="matrix-rank">#${index + 1}</span>
              ${labelBadge(row.consensus_label)}
            </div>
            <div class="matrix-pair">${escapeHtml(row.pair || "—")}</div>
            <div class="matrix-meta">
              <span>Skor ${numberFmt(row.consensus_score, 1)}</span>
              <span>Q ${numberFmt(row.q_prob, 1)}</span>
              <span>Res ${numberFmt(row.resilience_score, 1)}</span>
            </div>
            ${meterRow("Edge", row.consensus_score, false)}
            ${meterRow("Risk", row.hazard_score, true)}
            ${meterRow("Day.", row.stability_score != null ? row.stability_score : row.resilience_score, false)}
            <div class="matrix-note">${note}</div>
          </button>
        `;
      }).join("");
    }

    function renderConsensus(rows) {
      const body = $("consensusTableBody");
      renderMarketMatrix(rows || []);
      if (!rows || !rows.length) {
        body.innerHTML = `<tr><td colspan="7" class="muted">Konsensüs sonucu henüz yok.</td></tr>`;
        return;
      }
      body.innerHTML = rows.map((row) => {
        const note = escapeHtml(((row.anchor_note || row.playbook_brief || "").slice(0, 160)) || "—");
        return `
          <tr>
            <td>${pairButtonHtml(row.pair, row.trade_url)}</td>
            <td>${labelBadge(row.consensus_label)}</td>
            <td>
              <div>${numberFmt(row.consensus_score, 2)}</div>
              <div class="tiny">align ${numberFmt(row.alignment_pct, 1)}% • cov ${numberFmt(row.coverage_pct, 1)}%</div>
            </td>
            <td>${numberFmt(row.hazard_score, 2)}</td>
            <td>${numberFmt(row.liquidity_score, 2)}</td>
            <td>${numberFmt(row.q_prob, 1)} / ${numberFmt(row.resilience_score, 1)}</td>
            <td class="tiny">${note}</td>
          </tr>
        `;
      }).join("");
    }

    function renderDecisions(rows) {
      const body = $("decisionTableBody");
      if (!rows || !rows.length) {
        body.innerHTML = `<tr><td colspan="7" class="muted">Karar geçmişi henüz oluşmadı.</td></tr>`;
        return;
      }
      body.innerHTML = rows.slice().reverse().map((row) => `
        <tr>
          <td>${row.created_at || "—"}</td>
          <td>${row.pair || "—"}</td>
          <td>${labelBadge(row.action)}</td>
          <td>${numberFmt(row.score, 1)} / ${numberFmt(row.confidence, 1)}</td>
          <td>${row.executed ? labelBadge(String(row.execution_mode || "paper").toUpperCase()) : (row.shadow_would_execute ? labelBadge("SHADOW") : labelBadge("WAIT"))}</td>
          <td class="tiny">${(row.provider_votes || []).join(", ") || "—"}</td>
          <td class="tiny">${(row.reasoning || "").slice(0, 220) || "—"}</td>
        </tr>
      `).join("");
    }

    function renderOrders(rows) {
      const body = $("ordersTableBody");
      if (!rows || !rows.length) {
        body.innerHTML = `<tr><td colspan="6" class="muted">Henüz emir yok.</td></tr>`;
        return;
      }
      body.innerHTML = rows.slice().reverse().map((row) => {
        const amount = row.quote_amount != null ? usdFmt(row.quote_amount) : (row.size_pct != null ? numberFmt(row.size_pct, 1) + "%" : "—");
        const price = row.fill_price != null ? numberFmt(row.fill_price, 6) : "—";
        return `
          <tr>
            <td>${row.created_at || "—"}</td>
            <td>${pairButtonHtml(row.pair, row.trade_url)}</td>
            <td>${labelBadge((row.side || "").toUpperCase())}</td>
            <td>${row.mode || "—"}</td>
            <td>${amount}</td>
            <td>${price}</td>
          </tr>
        `;
      }).join("");
    }

    function renderPositions(portfolio) {
      const chips = $("portfolioChips");
      const body = $("positionsTableBody");
      const positions = (portfolio && portfolio.positions) || [];
      chips.innerHTML = `
        <span class="score-chip"><strong>Mod:</strong>&nbsp;${(portfolio && portfolio.mode) || "—"}</span>
        <span class="score-chip"><strong>Nakit:</strong>&nbsp;${usdFmt(portfolio && portfolio.cash_usdt)}</span>
        <span class="score-chip"><strong>Özsermaye:</strong>&nbsp;${usdFmt(portfolio && portfolio.equity_estimate_usdt)}</span>
      `;
      if (!positions.length) {
        body.innerHTML = `<tr><td colspan="6" class="muted">Açık pozisyon yok.</td></tr>`;
        return;
      }
      body.innerHTML = positions.map((row) => `
        <tr>
          <td>${pairButtonHtml(row.pair, row.trade_url)}</td>
          <td>${numberFmt(row.qty, 6)}</td>
          <td>${numberFmt(row.avg_entry, 6)}</td>
          <td>${numberFmt(row.last_price, 6)}</td>
          <td>${usdFmt(row.market_value_usdt)}</td>
          <td>${row.pnl_pct == null ? "—" : numberFmt(row.pnl_pct, 2) + "%"}</td>
        </tr>
      `).join("");
    }

    function renderJobs(jobs) {
      const chips = $("jobChips");
      const box = $("jobProgressBox");
      const current = (jobs && jobs.current_job) || null;
      const progress = (jobs && jobs.scan_progress) || {};
      const queued = ((jobs && jobs.queued_jobs) || []).length;
      chips.innerHTML = `
        <span class="score-chip"><strong>Queued:</strong>&nbsp;${queued}</span>
        <span class="score-chip"><strong>Current:</strong>&nbsp;${current ? (current.profile || "job") : "—"}</span>
        <span class="score-chip"><strong>Aşama:</strong>&nbsp;${progress.phase || "—"}</span>
        <span class="score-chip"><strong>%:</strong>&nbsp;${numberFmt(progress.percent, 1)}</span>
      `;
      box.innerHTML = `
        <strong>${progress.message || "İlerleme bekleniyor"}</strong><br/>
        <span class="muted">Aktif iş: ${current ? JSON.stringify(current) : "Yok"}</span>
      `;
    }

    function refreshMetricCards(botOverview) {
      const scan = (botOverview && botOverview.scan) || {};
      const portfolio = (botOverview && botOverview.portfolio) || {};
      const committee = (botOverview && botOverview.committee) || {};
      $("scanStatusValue").textContent = (scan.status || "—").toUpperCase();
      $("scanStatusSub").textContent = `Son tarama: ${scan.last_success_scan || "—"}`;
      $("universeValue").textContent = numberFmt(scan.effective_universe_size, 0);
      $("universeSub").textContent = `${numberFmt(scan.consensus_count, 0)} consensus satırı`;
      if ($("quickUniverseHint")) {
        const mode = (state.settings && state.settings.pair_scan_mode) || scan.pair_scan_mode || ($("quickUniverseMode") && $("quickUniverseMode").value) || "auto";
        const limit = (state.settings && state.settings.pair_scan_limit) || scan.pair_scan_limit || ($("quickUniverseLimit") && $("quickUniverseLimit").value) || 0;
        $("quickUniverseHint").textContent = `Son etkin evren: ${numberFmt(scan.effective_universe_size, 0)} • Mod: ${mode} • Limit: ${limit || "—"}`;
      }
      $("committeeValue").textContent = (committee.portfolio_bias || "—").toUpperCase();
      $("committeeSub").textContent = (committee.providers || []).join(", ") || "LLM committee bekleniyor";
      $("equityValue").textContent = usdFmt(portfolio.equity_estimate_usdt);
      $("equitySub").textContent = `${(portfolio.mode || "—").toUpperCase()} portföy`;

      renderRegime(scan);
      renderPositions(portfolio);
      renderDecisions(botOverview && botOverview.decision_history);
      renderOrders(botOverview && botOverview.order_history);

      const botStatusText = botOverview ? (botOverview.status || "idle") : "idle";
      const statusKind = botStatusText === "ready" ? "ok" : (botStatusText === "error" ? "bad" : (botStatusText === "running" ? "neutral" : "warn"));
      $("botStatusMeta").textContent = botOverview && botOverview.message ? botOverview.message : "—";
      setStatusPill("botStatusPill", statusKind, botStatusText.toUpperCase());

      const scanAgeText = scan.last_success_scan || "Henüz yok";
      $("lastScanMeta").textContent = scanAgeText;
      setStatusPill("scanAgePill", scan.status === "ready" ? "ok" : "warn", scan.scan_profile || "scan");
      const activeModels = (botOverview && botOverview.active_models) || [];
      $("activeModelsMeta").textContent = activeModels.length ? activeModels.join(", ") : "Henüz aktif model yok";
      setStatusPill("activeModelsPill", activeModels.length ? "ok" : "warn", activeModels.length ? `${activeModels.length} model` : "0 model");
      $("committeeSummaryBox").textContent = (committee.summary || botOverview.message || "Komite özeti henüz oluşmadı.");

      const botLoopKind = botOverview && botOverview.settings && botOverview.settings.enabled ? "ok" : "warn";
      $("botLoopMeta").textContent = botOverview && botOverview.message ? botOverview.message : "—";
      setStatusPill("botLoopPill", botLoopKind, botOverview && botOverview.settings && botOverview.settings.enabled ? "Aktif" : "Pasif");
    }

    function renderConnectorStatus(connectors) {
      if (!connectors) return;
      const gateMeta = connectors.gate && connectors.gate.connected
        ? `Doğrulandı • ${connectors.gate.api_key_masked || "anahtar gizli"}`
        : (connectors.gate && connectors.gate.last_error) || "Henüz doğrulanmadı";
      $("gateStatusMeta").textContent = gateMeta;
      setStatusPill("gateStatusPill", connectors.gate && connectors.gate.connected ? "ok" : "bad", connectors.gate && connectors.gate.connected ? "Bağlı" : "Bağlı Değil");

      const openaiMeta = connectors.openai && connectors.openai.connected
        ? `${connectors.openai.label} • ${connectors.openai.api_key_masked || ""}`
        : (connectors.openai && connectors.openai.last_error) || "Henüz doğrulanmadı";
      $("openaiStatusMeta").textContent = openaiMeta;
      setStatusPill("openaiStatusPill", connectors.openai && connectors.openai.connected ? "ok" : "bad", connectors.openai && connectors.openai.connected ? "Bağlı" : "Bağlı Değil");

      const anthropicMeta = connectors.anthropic && connectors.anthropic.connected
        ? `${connectors.anthropic.label} • ${connectors.anthropic.api_key_masked || ""}`
        : (connectors.anthropic && connectors.anthropic.last_error) || "Henüz doğrulanmadı";
      $("anthropicStatusMeta").textContent = anthropicMeta;
      setStatusPill("anthropicStatusPill", connectors.anthropic && connectors.anthropic.connected ? "ok" : "bad", connectors.anthropic && connectors.anthropic.connected ? "Bağlı" : "Bağlı Değil");

      if (connectors.gate) {
        $("gateBaseUrl").value = connectors.gate.base_url || "https://api.gateio.ws/api/v4";
        $("gateAccountMode").value = connectors.gate.account_mode || "unified";
      }
      if (connectors.llm_selection_mode) $("llmSelectionMode").value = connectors.llm_selection_mode;
      if (connectors.single_provider) $("singleProvider").value = connectors.single_provider;
      toggleSingleProvider();
    }

    function closePairModal() {
      const modal = $("pairModal");
      if (!modal) return;
      modal.classList.add("hidden");
      modal.setAttribute("aria-hidden", "true");
      state.activePair = null;
      document.body.style.overflow = "";
    }

    function resizeCanvas(canvas, heightPx) {
      if (!canvas) return null;
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(320, Math.floor(canvas.clientWidth || canvas.parentElement?.clientWidth || 720));
      const height = heightPx || 260;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.height = `${height}px`;
      canvas.style.width = `${width}px`;
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { ctx, width, height };
    }

    function clearDetailChart(canvasId, message) {
      const canvas = $(canvasId);
      const view = resizeCanvas(canvas, 260);
      if (!view) return;
      const { ctx } = view;
      ctx.clearRect(0, 0, view.width, view.height);
      ctx.fillStyle = "#5a7192";
      ctx.font = "13px Segoe UI";
      ctx.fillText(message || "Grafik verisi hazırlanıyor…", 14, 28);
    }

    function drawBandChart(canvasId, payload, options) {
      const canvas = $(canvasId);
      if (!canvas) return;
      options = options || {};
      const hoverEl = options.hoverId ? $(options.hoverId) : null;
      if (!payload) {
        clearDetailChart(canvasId, options.emptyMessage || "Grafik verisi henüz hazır değil.");
        if (hoverEl) hoverEl.innerHTML = `<span>İmleç zamanı</span><strong>Veri bekleniyor</strong>`;
        canvas.onmousemove = null;
        canvas.onmouseleave = null;
        return;
      }

      const view = resizeCanvas(canvas, options.height || 260);
      if (!view) return;
      const { ctx, width, height } = view;
      const values = (payload.values || []).map((v) => Number.isFinite(Number(v)) ? Number(v) : null);
      const basis = (payload.basis || []).map((v) => Number.isFinite(Number(v)) ? Number(v) : null);
      const upper = (payload.upper || []).map((v) => Number.isFinite(Number(v)) ? Number(v) : null);
      const lower = (payload.lower || []).map((v) => Number.isFinite(Number(v)) ? Number(v) : null);
      const timestamps = (options.timestamps || payload.timestamps || []).map((x) => String(x || ""));
      const series = [values, basis, upper, lower];
      const finite = [];
      series.forEach((arr) => arr.forEach((v) => { if (v != null && Number.isFinite(v)) finite.push(v); }));
      ctx.clearRect(0, 0, width, height);
      if (!finite.length || values.length < 2) {
        ctx.fillStyle = "#5a7192";
        ctx.font = "13px Segoe UI";
        ctx.fillText("Grafik verisi henüz hazır değil.", 14, 28);
        if (hoverEl) hoverEl.innerHTML = `<span>İmleç zamanı</span><strong>Veri bekleniyor</strong>`;
        canvas.onmousemove = null;
        canvas.onmouseleave = null;
        return;
      }

      let min = Math.min.apply(null, finite);
      let max = Math.max.apply(null, finite);
      if (!Number.isFinite(min) || !Number.isFinite(max)) return;
      if (Math.abs(max - min) < 1e-9) {
        const pad = Math.max(1, Math.abs(max) * 0.04);
        min -= pad;
        max += pad;
      }
      const padY = (max - min) * 0.12;
      min -= padY;
      max += padY;
      const left = 46;
      const right = width - 16;
      const top = 16;
      const bottom = height - 28;
      const chartW = Math.max(10, right - left);
      const chartH = Math.max(10, bottom - top);
      const n = values.length;
      const xAt = (i) => left + (i / Math.max(1, n - 1)) * chartW;
      const yAt = (v) => bottom - ((v - min) / (max - min)) * chartH;
      const digits = options.digits != null ? options.digits : 2;
      const valueName = options.valueName || "Değer";
      const basisName = options.basisName || "Baz";
      const bandName = options.bandName || "Bant";
      const hoverPrefix = options.hoverPrefix || "İmleç zamanı";

      function fmt(v, d) {
        const num = Number(v);
        if (!Number.isFinite(num)) return "—";
        const fixedDigits = d != null ? d : digits;
        return num.toLocaleString("tr-TR", {
          maximumFractionDigits: fixedDigits,
          minimumFractionDigits: Math.min(Math.max(fixedDigits, 0), 2)
        });
      }

      function drawLine(arr, style, lineWidth, dashed) {
        ctx.save();
        ctx.strokeStyle = style;
        ctx.lineWidth = lineWidth || 2;
        if (dashed) ctx.setLineDash([6, 5]);
        ctx.beginPath();
        let moved = false;
        for (let i = 0; i < n; i += 1) {
          if (arr[i] == null) continue;
          const x = xAt(i);
          const y = yAt(arr[i]);
          if (!moved) {
            ctx.moveTo(x, y);
            moved = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
        ctx.restore();
      }

      function updateHoverText(idx) {
        if (!hoverEl) return;
        const i = Math.max(0, Math.min(n - 1, Number.isFinite(Number(idx)) ? Number(idx) : n - 1));
        const time = timestamps[i] || timestamps[timestamps.length - 1] || "Tarih-saat yok";
        const value = fmt(values[i], digits);
        const base = fmt(basis[i], digits);
        const lo = fmt(lower[i], digits);
        const hi = fmt(upper[i], digits);
        hoverEl.innerHTML = `<span>${escapeHtml(hoverPrefix)}</span><strong>${escapeHtml(time)} • ${escapeHtml(valueName)} ${value} • ${escapeHtml(basisName)} ${base} • ${escapeHtml(bandName)} ${lo}/${hi}</strong>`;
      }

      function render(hoverIndex) {
        ctx.clearRect(0, 0, width, height);
        ctx.strokeStyle = "rgba(24,48,79,0.09)";
        ctx.lineWidth = 1;
        for (let j = 0; j < 4; j += 1) {
          const y = top + (chartH / 3) * j;
          ctx.beginPath();
          ctx.moveTo(left, y);
          ctx.lineTo(right, y);
          ctx.stroke();
        }

        const labelColor = "#5a7192";
        ctx.fillStyle = labelColor;
        ctx.font = "11px Segoe UI";
        [max, (max + min) / 2, min].forEach((v, idx) => {
          const y = idx === 0 ? top : (idx === 1 ? (top + bottom) / 2 : bottom);
          ctx.fillText(Number(v).toFixed(digits), 6, y + 4);
        });

        ctx.beginPath();
        let started = false;
        for (let i = 0; i < n; i += 1) {
          if (upper[i] == null || lower[i] == null) continue;
          const x = xAt(i);
          const y = yAt(upper[i]);
          if (!started) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        for (let i = n - 1; i >= 0; i -= 1) {
          if (upper[i] == null || lower[i] == null) continue;
          ctx.lineTo(xAt(i), yAt(lower[i]));
        }
        ctx.closePath();
        ctx.fillStyle = options.fillStyle || "rgba(77,141,255,0.10)";
        ctx.fill();

        drawLine(upper, options.bandColor || "rgba(47,116,255,0.45)", 1.4, true);
        drawLine(lower, options.bandColor || "rgba(47,116,255,0.45)", 1.4, true);
        drawLine(basis, options.basisColor || "#214d90", 1.8, true);
        drawLine(values, options.valueColor || "#2f74ff", 2.4, false);

        const lastVal = values.slice().reverse().find((v) => v != null);
        if (lastVal != null) {
          const y = yAt(lastVal);
          ctx.strokeStyle = "rgba(24,48,79,0.14)";
          ctx.beginPath();
          ctx.moveTo(left, y);
          ctx.lineTo(right, y);
          ctx.stroke();
        }

        if (hoverIndex != null && hoverIndex >= 0 && hoverIndex < n) {
          const x = xAt(hoverIndex);
          ctx.save();
          ctx.strokeStyle = "rgba(22,58,112,0.35)";
          ctx.lineWidth = 1.2;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(x, top);
          ctx.lineTo(x, bottom);
          ctx.stroke();
          ctx.setLineDash([]);
          const v = values[hoverIndex];
          if (v != null) {
            const y = yAt(v);
            ctx.fillStyle = options.valueColor || "#2f74ff";
            ctx.beginPath();
            ctx.arc(x, y, 4.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = "rgba(255,255,255,0.92)";
            ctx.lineWidth = 2;
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      render(null);
      updateHoverText(n - 1);

      canvas.onmousemove = function(evt) {
        const rect = canvas.getBoundingClientRect();
        const x = Math.max(left, Math.min(right, evt.clientX - rect.left));
        const idx = Math.max(0, Math.min(n - 1, Math.round(((x - left) / chartW) * (n - 1))));
        render(idx);
        updateHoverText(idx);
      };
      canvas.onmouseleave = function() {
        render(null);
        updateHoverText(n - 1);
      };
    }

    function renderPairModal(detail) {
      state.pairDetail = detail;
      state.activePair = { pair: detail.pair, timeframe: detail.timeframe };
      $("pairModalTitle").textContent = `${detail.pair || "—"} ${detail.base_name ? "· " + detail.base_name : ""}`;
      $("pairModalSubtitle").textContent = `${detail.timeframe || "—"} • ${detail.generated_at || "şimdi"} • ${detail.data_source || "tarayıcı + canlı market"}`;
      $("pairModalTradeLink").href = detail.trade_url || "#";
      $("pairModalTradeLink").style.visibility = detail.trade_url ? "visible" : "hidden";
      $("pairModalChips").innerHTML = [
        labelBadge(detail.consensus_label || detail.category || "NÖTR"),
        `<span class="score-chip"><strong>Konsensüs:</strong>&nbsp;${numberFmt(detail.consensus_score, 1)}</span>`,
        `<span class="score-chip"><strong>Q prob:</strong>&nbsp;${numberFmt(detail.analysis && detail.analysis.q_prob, 1)}</span>`,
        `<span class="score-chip"><strong>Resilience:</strong>&nbsp;${numberFmt(detail.analysis && detail.analysis.resilience_score, 1)}</span>`,
        `<span class="score-chip"><strong>LR-RSI:</strong>&nbsp;${numberFmt(detail.analysis && detail.analysis.transformed_rsi_last, 1)}</span>`,
        `<span class="score-chip"><strong>Band pos:</strong>&nbsp;${numberFmt(detail.analysis && detail.analysis.price_band_position_pct, 0)}%</span>`
      ].join("");

      const warningHtml = Array.isArray(detail.warnings) && detail.warnings.length
        ? `<div class="pair-mini-note"><strong>Uyarı:</strong> ${escapeHtml(detail.warnings.join(" | "))}</div>`
        : "";
      $("pairModalOpinion").innerHTML = `
        <strong>Token görüşü</strong><br/>
        ${escapeHtml(detail.story || detail.note || "Görüş üretilemedi.").replace(/\n/g, "<br/>")}
        <div class="pair-mini-note">${escapeHtml(detail.story_note || "Grafikler, q-prob ağırlıklı lineer regresyon RSI ve regresyon bazlı bantlardan üretilir.")}</div>
        ${warningHtml}
      `;

      $("pairModalStats").innerHTML = [
        statTile("Son fiyat", numberFmt(detail.analysis && detail.analysis.last_close, 6), `${numberFmt(detail.analysis && detail.analysis.change_24h, 2)}% ${detail.analysis && detail.analysis.change_label ? detail.analysis.change_label : "24s"}`),
        statTile("Kategori", detail.category || "—", detail.consensus_label || "—"),
        statTile("Sinyal / Güven", `${numberFmt(detail.analysis && detail.analysis.signal_score, 1)} / ${numberFmt(detail.analysis && detail.analysis.confidence, 1)}`, `Quality ${numberFmt(detail.analysis && detail.analysis.quality_score, 1)}`),
        statTile("Risk / Hazard", numberFmt(detail.analysis && detail.analysis.hazard_score, 1), `Fragility ${numberFmt(detail.analysis && detail.analysis.fragility_score, 1)}`),
        statTile("Takip gücü", numberFmt(detail.analysis && detail.analysis.followthrough_score, 1), `Durability ${numberFmt(detail.analysis && detail.analysis.durability_score, 1)}`),
        statTile("Trend / Kurulum", `${numberFmt(detail.analysis && detail.analysis.trend_quality, 1)} / ${numberFmt(detail.analysis && detail.analysis.breakout_score, 1)}`, `Dip ${numberFmt(detail.analysis && detail.analysis.bottom_score, 1)}`),
        statTile("Q-ağırlıklı LR-RSI", numberFmt(detail.analysis && detail.analysis.transformed_rsi_last, 1), `Klasik RSI ${numberFmt(detail.analysis && detail.analysis.rsi14, 1)}`),
        statTile("Reg. Bollinger", `${numberFmt(detail.analysis && detail.analysis.price_band_position_pct, 0)}%`, `LR kaynak ${numberFmt(detail.analysis && detail.analysis.price_channel_source_weight_pct, 0)}% • Baskı ${numberFmt(detail.analysis && detail.analysis.lr_rsi_pressure, 1)}`),
        statTile("Likidite", numberFmt(detail.analysis && detail.analysis.liquidity_score, 1), `Spread/derinlik etkisi`),
        statTile("Bull / Bear", `${numberFmt(detail.analysis && detail.analysis.bullish_conviction, 1)} / ${numberFmt(detail.analysis && detail.analysis.bear_pressure_score, 1)}`, `Karşı yön ${numberFmt(detail.analysis && detail.analysis.bearish_conviction, 1)}`)
      ].join("");

      const frameRows = Array.isArray(detail.timeframe_rows) ? detail.timeframe_rows : [];
      $("pairModalTimeframes").innerHTML = frameRows.map((row) => `
        <button type="button" class="tf-chip ${row.timeframe === detail.timeframe ? "active" : ""}" onclick='openPairModal(${JSON.stringify(String(detail.pair || ""))}, ${JSON.stringify(String(row.timeframe || ""))})'>
          ${escapeHtml(row.timeframe || "—")} · ${numberFmt(row.research_score, 0)}
        </button>
      `).join("");

      $("pairModalFrameBody").innerHTML = frameRows.length ? frameRows.map((row) => `
        <tr>
          <td>${escapeHtml(row.timeframe || "—")}</td>
          <td>${labelBadge(row.category || "NÖTR")}</td>
          <td>${numberFmt(row.research_score, 1)}</td>
          <td>${numberFmt(row.hazard_score, 1)}</td>
          <td>${numberFmt(row.followthrough_score, 1)}</td>
          <td>${numberFmt(row.durability_score, 1)}</td>
        </tr>
      `).join("") : `<tr><td colspan="6" class="muted">Timeframe matrisi henüz boş.</td></tr>`;

      $("pairModalFrameNote").textContent = detail.timeframe_note || "Timeframe matrisi, tarayıcı state içindeki tüm dilimlerin skor özetini gösterir.";

      const chartTimes = detail.charts && detail.charts.timestamps ? detail.charts.timestamps : [];
      drawBandChart("pairRsiCanvas", detail.charts && detail.charts.transformed_rsi, {
        digits: 1,
        timestamps: chartTimes,
        hoverId: "pairRsiHoverTime",
        hoverPrefix: "LR-RSI mum zamanı",
        valueName: "LR-RSI",
        basisName: "Reg. baz",
        bandName: "Alt/üst",
        fillStyle: "rgba(77,141,255,0.12)",
        basisColor: "#214d90",
        valueColor: "#2f74ff",
        bandColor: "rgba(47,116,255,0.42)"
      });
      drawBandChart("pairPriceCanvas", detail.charts && detail.charts.price_channel, {
        digits: 8,
        timestamps: chartTimes,
        hoverId: "pairPriceHoverTime",
        hoverPrefix: "Fiyat kanalı mum zamanı",
        valueName: "Fiyat",
        basisName: "LR kaynak baz",
        bandName: "Alt/üst",
        fillStyle: "rgba(25,165,107,0.10)",
        basisColor: "#215f4f",
        valueColor: "#19a56b",
        bandColor: "rgba(25,165,107,0.38)"
      });

      $("pairRsiCaption").textContent = detail.rsi_caption || "LR-RSI, klasik RSI'yı lineer regresyon, artık bantları ve q-prob ağırlığı ile daha dayanıklı hale getirir.";
      $("pairPriceCaption").textContent = detail.price_caption || "Fiyat kanalı, LR-RSI band pozisyonunu fiyat regresyon kanalına projekte ederek yön/baskı bilgisini fiyat seviyesine taşır.";
    }

    async function openPairModal(pair, timeframe) {
      if (!pair) return;
      const modal = $("pairModal");
      if (!modal) return;
      modal.classList.remove("hidden");
      modal.setAttribute("aria-hidden", "false");
      document.body.style.overflow = "hidden";
      $("pairModalTitle").textContent = pair;
      $("pairModalSubtitle").textContent = "Detay yükleniyor…";
      $("pairModalOpinion").textContent = "Detay yükleniyor…";
      $("pairModalStats").innerHTML = statTile("Yükleniyor", "…", "Canlı veri çekiliyor");
      $("pairModalTimeframes").innerHTML = "";
      $("pairModalFrameBody").innerHTML = `<tr><td colspan="6" class="muted">Detay yükleniyor…</td></tr>`;
      $("pairRsiCaption").textContent = "Q-ağırlıklı LR-RSI verisi hazırlanıyor…";
      $("pairPriceCaption").textContent = "Regresyon fiyat kanalı hazırlanıyor…";
      $("pairRsiHoverTime").innerHTML = `<span>İmleç zamanı</span><strong>Veri yükleniyor</strong>`;
      $("pairPriceHoverTime").innerHTML = `<span>İmleç zamanı</span><strong>Veri yükleniyor</strong>`;
      clearDetailChart("pairRsiCanvas", "LR-RSI verisi yükleniyor…");
      clearDetailChart("pairPriceCanvas", "Fiyat kanalı verisi yükleniyor…");
      try {
        const tfParam = timeframe ? `&timeframe=${encodeURIComponent(timeframe)}` : "";
        const data = await getJSON(`/api/pair-detail?pair=${encodeURIComponent(pair)}${tfParam}`);
        state.pairDetailCache[`${pair}|${data.timeframe || ""}`] = data;
        renderPairModal(data);
      } catch (err) {
        console.error(err);
        $("pairModalOpinion").textContent = err.message || "Pair detayı yüklenemedi.";
        showToast(err.message || "Pair detayı alınamadı", true);
      }
    }

    async function refreshActivePairModal(force) {
      if (!state.activePair || !state.activePair.pair) return;
      const modal = $("pairModal");
      if (!modal || modal.classList.contains("hidden")) return;
      try {
        const forceParam = force ? "&force=true" : "";
        const data = await getJSON(`/api/pair-detail?pair=${encodeURIComponent(state.activePair.pair)}&timeframe=${encodeURIComponent(state.activePair.timeframe || "")}${forceParam}`);
        state.pairDetailCache[`${state.activePair.pair}|${data.timeframe || ""}`] = data;
        renderPairModal(data);
        if (force) showToast("Pair detayı canlı veriden yenilendi.");
      } catch (err) {
        console.error(err);
        if (force) showToast(err.message || "Pair detayı yenilenemedi", true);
      }
    }

    async function refreshBotOverview() {
      const bot = await getJSON("/api/bot/overview");
      state.bot = bot;
      refreshMetricCards(bot);
      renderConsensus((bot.scan && bot.scan.consensus_top) || state.consensus || []);
    }

    async function refreshConsensus() {
      const data = await getJSON("/api/consensus?limit=40");
      state.consensus = data.rows || [];
      renderConsensus(state.consensus);
    }

    async function refreshJobs() {
      const jobs = await getJSON("/api/jobs");
      state.jobs = jobs;
      renderJobs(jobs);
    }

    async function refreshConnectors() {
      const connectors = await getJSON("/api/bot/connectors");
      state.connectors = connectors;
      renderConnectorStatus(connectors);
    }

    async function refreshSettings() {
      const settings = await getJSON("/api/bot/settings");
      applySettings(settings);
    }

    async function refreshAll() {
      if (state.refreshBusy) return;
      state.refreshBusy = true;
      const refreshBtn = $("refreshAllBtn");
      if (refreshBtn) refreshBtn.disabled = true;
      try {
        await Promise.all([refreshSettings(), refreshConnectors(), refreshJobs(), refreshConsensus(), refreshBotOverview()]);
        await refreshActivePairModal();
      } catch (err) {
        console.error(err);
        showToast(err.message || "Yenileme başarısız", true);
      } finally {
        state.refreshBusy = false;
        if (refreshBtn) refreshBtn.disabled = false;
      }
    }

    async function connectGate() {
      try {
        const data = await postJSON("/api/bot/connect/gate", {
          api_key: $("gateApiKey").value,
          api_secret: $("gateApiSecret").value,
          base_url: $("gateBaseUrl").value,
          account_mode: $("gateAccountMode").value
        });
        renderConnectorStatus(data.connectors);
        showToast("Gate bağlantısı doğrulandı.");
      } catch (err) {
        showToast(err.message || "Gate bağlantısı başarısız", true);
      }
    }

    async function connectOpenAI() {
      try {
        const data = await postJSON("/api/bot/connect/openai", {
          api_key: $("openaiApiKey").value
        });
        renderConnectorStatus(data.connectors);
        showToast("OpenAI modeli doğrulandı.");
      } catch (err) {
        showToast(err.message || "OpenAI doğrulaması başarısız", true);
      }
    }

    async function connectAnthropic() {
      try {
        const data = await postJSON("/api/bot/connect/anthropic", {
          api_key: $("anthropicApiKey").value
        });
        renderConnectorStatus(data.connectors);
        showToast("Anthropic modeli doğrulandı.");
      } catch (err) {
        showToast(err.message || "Anthropic doğrulaması başarısız", true);
      }
    }

    async function saveLlmMode() {
      try {
        const data = await postJSON("/api/bot/llm-mode", {
          llm_selection_mode: $("llmSelectionMode").value,
          single_provider: $("singleProvider").value
        });
        applySettings(data.settings);
        renderConnectorStatus(data.connectors);
        showToast("LLM modu güncellendi.");
      } catch (err) {
        showToast(err.message || "LLM modu kaydedilemedi", true);
      }
    }

    async function saveBotSettings() {
      try {
        const settings = collectSettings();
        const data = await postJSON("/api/bot/settings", settings);
        applySettings(data.settings);
        await saveLlmMode();
        showToast("Bot ve tarama ayarları kaydedildi.");
      } catch (err) {
        showToast(err.message || "Ayarlar kaydedilemedi", true);
      }
    }

    async function enqueueScanFromControls(options) {
      options = options || {};
      const mode = options.mode || $("pairScanMode").value;
      const limit = Number(options.limit != null ? options.limit : ($("pairScanLimit").value || 0));
      const payload = {
        pair_scan_mode: mode,
        pair_scan_limit: limit,
        force_new: !!options.forceNew,
        dedupe_nonce: options.forceNew ? String(Date.now()) : ""
      };
      const data = await postJSON("/api/trigger-scan?profile=full", payload);
      await Promise.all([refreshJobs(), refreshBotOverview().catch(() => null)]);
      return data;
    }

    async function triggerScan() {
      try {
        const data = await enqueueScanFromControls({ forceNew: false });
        showToast((data.created ? "Tarama kuyruğa alındı." : "Benzer tarama zaten kuyrukta.") + " Pair modu: " + data.pair_scan_mode);
      } catch (err) {
        showToast(err.message || "Tarama başlatılamadı", true);
      }
    }

    async function quickUniverseScan() {
      const btn = $("quickUniverseScanBtn");
      try {
        const mode = $("quickUniverseMode") ? $("quickUniverseMode").value : "manual";
        const limit = Number($("quickUniverseLimit") ? $("quickUniverseLimit").value || 0 : 0);
        if ($("pairScanMode")) $("pairScanMode").value = mode;
        if ($("pairScanLimit") && limit > 0) $("pairScanLimit").value = limit;
        toggleManualPairLimit();
        toggleQuickUniverseLimit();
        if (btn) btn.disabled = true;
        const data = await enqueueScanFromControls({ mode, limit, forceNew: true });
        const label = mode === "all" ? "tüm market" : (mode === "auto" ? "auto pencere" : `${numberFmt(limit, 0)} pair`);
        showToast(`Hızlı evren taraması kuyruğa alındı: ${label}.`);
        const hint = $("quickUniverseHint");
        if (hint) hint.textContent = `Kuyruk: ${data.queue_size || 0} • Mod: ${data.pair_scan_mode} • Limit: ${data.pair_scan_limit || "—"}`;
      } catch (err) {
        showToast(err.message || "Hızlı evren taraması başlatılamadı", true);
      } finally {
        if (btn) btn.disabled = false;
      }
    }

    async function startBot() {
      try {
        await saveBotSettings();
        await postJSON("/api/bot/start", collectSettings());
        await refreshAll();
        showToast("Bot aktif edildi.");
      } catch (err) {
        showToast(err.message || "Bot başlatılamadı", true);
      }
    }

    async function stopBot() {
      try {
        await postJSON("/api/bot/stop", {});
        await refreshAll();
        showToast("Bot durduruldu.");
      } catch (err) {
        showToast(err.message || "Bot durdurulamadı", true);
      }
    }

    async function runCycle() {
      try {
        const data = await postJSON("/api/bot/run-cycle", {});
        await refreshAll();
        showToast(data.ok ? "Karar döngüsü tamamlandı." : "Karar döngüsü hata verdi.", !data.ok);
      } catch (err) {
        showToast(err.message || "Karar döngüsü başarısız", true);
      }
    }

    function startEvents() {
      if (state.eventSource) {
        try { state.eventSource.close(); } catch (e) {}
      }
      const esUrl = COLAB_API_TOKEN && COLAB_API_TOKEN !== "__COLAB_API_TOKEN__" ? "/api/events?token=" + encodeURIComponent(COLAB_API_TOKEN) : "/api/events";
      const es = new EventSource(esUrl);
      es.addEventListener("state", function() {
        refreshJobs().catch(console.error);
        refreshConsensus().catch(console.error);
        refreshBotOverview().catch(console.error);
      });
      es.addEventListener("ping", function() {});
      es.onerror = function() {
        try { es.close(); } catch (e) {}
        setTimeout(startEvents, 4000);
      };
      state.eventSource = es;
    }

    document.addEventListener("keydown", function(event) {
      if (event.key !== "Escape") return;
      const modal = $("pairModal");
      if (modal && !modal.classList.contains("hidden")) {
        closePairModal();
        return;
      }
      setDrawer("left", false, true);
      setDrawer("right", false, true);
    });

    window.addEventListener("resize", function() {
      if (state.pairDetail && state.activePair) {
        renderPairModal(state.pairDetail);
      }
    });

    window.addEventListener("load", function() {
      toggleManualPairLimit();
      toggleQuickUniverseLimit();
      toggleSingleProvider();
      startAutoDrawers();
      refreshAll();
      startEvents();
      setInterval(function() {
        refreshBotOverview().catch(console.error);
        refreshJobs().catch(console.error);
      }, 15000);
    });
  </script>
</body>
</html>
"""


PAIR_DETAIL_CACHE_LOCK = threading.Lock()
PAIR_DETAIL_CACHE: Dict[str, Dict[str, Any]] = {}
PAIR_DETAIL_TTL_SECONDS = 90
PAIR_DETAIL_HISTORY_LIMIT = 160


def _timeframe_sort_key(tf: str) -> int:
    order = list(TIMEFRAME_LIMITS.keys())
    try:
        return order.index(tf)
    except Exception:
        return len(order) + abs(hash(tf)) % 1000


def _series_to_json_list(series: Any, digits: int = 4) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for value in pd.Series(series).tolist():
        fv = safe_float(value, float("nan"))
        if not math.isfinite(fv):
            out.append(None)
        else:
            out.append(round(float(fv), digits))
    return out


def _rolling_linreg_series(series: pd.Series, window: int = 18) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").astype(float)
    if len(s) < max(5, window):
        return s.copy()
    values = s.values.astype(float)
    arr = np.full(len(values), np.nan, dtype=float)
    x = np.arange(window, dtype=float)
    x_mean = float(np.mean(x))
    denom = float(np.sum((x - x_mean) ** 2)) + 1e-12
    for i in range(window - 1, len(values)):
        y = values[i - window + 1 : i + 1]
        if not np.isfinite(y).all():
            continue
        y_mean = float(np.mean(y))
        slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
        intercept = y_mean - slope * x_mean
        arr[i] = intercept + slope * (window - 1)
    out = pd.Series(arr, index=s.index, dtype=float)
    return out.bfill().fillna(s)


def _regression_band_bundle(series: pd.Series, window: int = 20, num_std: float = 2.0) -> Dict[str, pd.Series]:
    s = pd.to_numeric(series, errors="coerce").astype(float)
    basis = _rolling_linreg_series(s, window=window).bfill().fillna(s)
    resid = s - basis
    sigma = resid.rolling(window, min_periods=max(6, window // 2)).std(ddof=0).replace(0, np.nan)
    sigma = sigma.bfill().fillna(float(np.nanstd(resid.values)) if len(resid) else 0.0)
    upper = basis + num_std * sigma
    lower = basis - num_std * sigma
    return {
        "basis": basis,
        "upper": upper,
        "lower": lower,
        "sigma": sigma,
    }


def _build_transformed_rsi_bundle(df: pd.DataFrame, q_prob: Optional[float] = None) -> Dict[str, Any]:
    close = pd.to_numeric(df.get("close"), errors="coerce").astype(float)
    base_rsi = rsi(close, 14).clip(0.0, 100.0)
    reg_rsi = _rolling_linreg_series(base_rsi, window=12).clip(0.0, 100.0)
    resid = base_rsi - reg_rsi
    resid_sigma = resid.rolling(18, min_periods=7).std(ddof=0).replace(0, np.nan)
    resid_z = (resid / resid_sigma).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-2.5, 2.5)
    slope = reg_rsi.diff(3).fillna(0.0)
    q_shift = (clip(safe_float(q_prob, 50.0), 0.0, 100.0) - 50.0) / 6.0
    transformed = (
        50.0
        + 0.62 * (reg_rsi - 50.0)
        + 8.5 * resid_z
        + 3.6 * np.tanh(slope / 1.75)
        + q_shift
    ).clip(0.0, 100.0)
    bands = _regression_band_bundle(transformed, window=20, num_std=2.0)
    span = (bands["upper"] - bands["lower"]).replace(0, np.nan)
    band_pos = ((transformed - bands["lower"]) / span).replace([np.inf, -np.inf], np.nan).fillna(0.5).clip(0.0, 1.0)
    return {
        "values": transformed,
        "basis": bands["basis"],
        "upper": bands["upper"],
        "lower": bands["lower"],
        "raw_rsi": base_rsi,
        "raw_rsi_last": round(safe_float(base_rsi.iloc[-1]), 3) if len(base_rsi) else None,
        "last": round(safe_float(transformed.iloc[-1]), 3) if len(transformed) else None,
        "band_position_pct": round(100.0 * safe_float(band_pos.iloc[-1], 0.5), 2) if len(band_pos) else None,
        "caption": "LR-RSI, klasik RSI serisini lineer regresyon tabanı, artık bantları ve q-prob ağırlığı ile daha kararlı hale getirir.",
    }


def _build_price_channel_bundle(df: pd.DataFrame, rsi_bundle: Optional[Dict[str, Any]] = None, q_prob: Optional[float] = None) -> Dict[str, Any]:
    """LR-RSI kaynaklı fiyat kanalı.

    Klasik fiyat regresyon bandı önce çıkarılır; ardından Q-ağırlıklı LR-RSI'nin kendi
    regresyon bandındaki konumu fiyat bandına projekte edilir. Böylece fiyat grafiği,
    yalnızca close serisini değil LR-RSI'nin seviye ve yön baskısını da gösterir.
    """
    close = pd.to_numeric(df.get("close"), errors="coerce").astype(float).ffill().bfill()
    base_bands = _regression_band_bundle(close, window=24, num_std=2.15)
    base_span = (base_bands["upper"] - base_bands["lower"]).replace(0, np.nan)
    q_strength = clip(safe_float(q_prob, 50.0), 0.0, 100.0) / 100.0
    source_weight = 0.58 + 0.24 * q_strength
    lr_pressure = 0.0
    lr_slope_last = 0.0
    lr_band_pos_last = 50.0

    try:
        if not rsi_bundle:
            raise ValueError("rsi_bundle_missing")
        lr = pd.Series(rsi_bundle.get("values"), index=close.index, dtype=float).ffill().bfill()
        lr_basis = pd.Series(rsi_bundle.get("basis"), index=close.index, dtype=float).ffill().bfill()
        lr_upper = pd.Series(rsi_bundle.get("upper"), index=close.index, dtype=float).ffill().bfill()
        lr_lower = pd.Series(rsi_bundle.get("lower"), index=close.index, dtype=float).ffill().bfill()
        lr_span = (lr_upper - lr_lower).replace(0, np.nan)
        lr_band_pos = ((lr - lr_lower) / lr_span).replace([np.inf, -np.inf], np.nan).fillna(0.5).clip(0.0, 1.0)
        lr_slope = lr.diff(3).fillna(0.0)
        lr_pressure_series = (
            0.52 * ((lr - 50.0) / 50.0)
            + 0.34 * ((lr_band_pos - 0.5) * 2.0)
            + 0.14 * np.tanh(lr_slope / 3.0)
        ).clip(-1.0, 1.0)

        # LR-RSI band pozisyonunu mevcut fiyat bandının içine projekte et.
        rsi_projected_price = base_bands["lower"] + lr_band_pos * base_span
        projected_basis = _rolling_linreg_series(rsi_projected_price, window=14).bfill().fillna(base_bands["basis"])
        sigma = base_bands["sigma"].replace(0, np.nan).bfill().fillna(float(np.nanstd((close - base_bands["basis"]).values)) if len(close) else 0.0)
        tilt = sigma * 0.55 * lr_pressure_series.ewm(span=7, adjust=False).mean()
        basis = ((1.0 - source_weight) * base_bands["basis"] + source_weight * projected_basis + tilt).bfill().fillna(base_bands["basis"])
        adaptive_sigma = sigma * (1.72 + 0.34 * lr_pressure_series.abs().ewm(span=10, adjust=False).mean())
        upper = basis + adaptive_sigma
        lower = basis - adaptive_sigma
        lr_pressure = safe_float(lr_pressure_series.iloc[-1], 0.0) * 100.0
        lr_slope_last = safe_float(lr_slope.iloc[-1], 0.0)
        lr_band_pos_last = 100.0 * safe_float(lr_band_pos.iloc[-1], 0.5)
    except Exception:
        basis = base_bands["basis"]
        upper = base_bands["upper"]
        lower = base_bands["lower"]
        source_weight = 0.0

    span = (upper - lower).replace(0, np.nan)
    band_pos = ((close - lower) / span).replace([np.inf, -np.inf], np.nan).fillna(0.5).clip(0.0, 1.0)
    source_pct = round(100.0 * source_weight, 2)
    direction_text = "yukarı baskı" if lr_pressure >= 12.0 else ("aşağı baskı" if lr_pressure <= -12.0 else "nötr/geçiş baskısı")
    return {
        "values": close,
        "basis": basis,
        "upper": upper,
        "lower": lower,
        "last": round(safe_float(close.iloc[-1]), 10) if len(close) else None,
        "band_position_pct": round(100.0 * safe_float(band_pos.iloc[-1], 0.5), 2) if len(band_pos) else None,
        "source_weight_pct": source_pct,
        "lr_rsi_pressure": round(lr_pressure, 2),
        "lr_rsi_slope": round(lr_slope_last, 4),
        "lr_rsi_band_position_pct": round(lr_band_pos_last, 2),
        "caption": (
            f"Bu fiyat kanalı %{source_pct} oranında Q-ağırlıklı LR-RSI band konumundan beslenir; "
            f"son LR-RSI baskısı {round(lr_pressure, 1)} ({direction_text}), LR-RSI band konumu %{round(lr_band_pos_last, 1)}."
        ),
    }



def _build_pair_public_client() -> GateClient:
    bundle = _normalize_connector_bundle(load_connector_bundle())
    gate = bundle.get("gate") or {}
    preferred = str(STATE.read_health().get("active_base_url") or gate.get("base_url") or PREFERRED_BASE).strip() or PREFERRED_BASE
    fallbacks = [preferred] + list(API_BASE_CANDIDATES or [])
    return GateClient(preferred, fallbacks)


def _find_pair_rows(pair: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    payload = STATE.read()
    pair_upper = str(pair or "").upper().strip()
    consensus_row = None
    for row in payload.get("consensus") or []:
        if str(row.get("pair") or "").upper() == pair_upper:
            consensus_row = row
            break
    rows_by_tf: Dict[str, Dict[str, Any]] = {}
    if consensus_row and isinstance(consensus_row.get("timeframe_rows"), dict):
        for tf_name, tf_row in (consensus_row.get("timeframe_rows") or {}).items():
            if isinstance(tf_row, dict) and tf_row:
                rows_by_tf[tf_name] = tf_row
    if not rows_by_tf:
        for tf_name, rows in (payload.get("timeframes") or {}).items():
            for row in rows or []:
                if str(row.get("pair") or "").upper() == pair_upper:
                    rows_by_tf[tf_name] = row
                    break
    if consensus_row is None and rows_by_tf:
        first_tf = sorted(rows_by_tf.keys(), key=_timeframe_sort_key)[0]
        first_row = rows_by_tf[first_tf]
        consensus_row = sanitize_for_json(
            {
                "pair": pair_upper,
                "base": first_row.get("base"),
                "base_name": first_row.get("base_name"),
                "trade_url": first_row.get("trade_url", ""),
                "consensus_label": first_row.get("category"),
                "consensus_score": first_row.get("research_score", first_row.get("quality_score", first_row.get("confidence"))),
                "hazard_score": first_row.get("hazard_score"),
                "q_prob": first_row.get("q_prob"),
                "resilience_score": first_row.get("resilience_score"),
                "anchor_timeframe": first_tf,
                "anchor_note": first_row.get("note"),
                "playbook_brief": first_row.get("playbook_brief"),
            }
        )
    return payload, consensus_row, rows_by_tf


def _pair_story(consensus_row: Dict[str, Any], tf_row: Dict[str, Any], analysis: Dict[str, Any]) -> str:
    pair = str((consensus_row or {}).get("pair") or (tf_row or {}).get("pair") or "PAIR")
    category = str((tf_row or {}).get("category") or (consensus_row or {}).get("consensus_label") or "NÖTR")
    followthrough = safe_float(analysis.get("followthrough_score"), 50.0)
    durability = safe_float(analysis.get("durability_score"), 50.0)
    fragility = safe_float(analysis.get("fragility_score"), 50.0)
    hazard = safe_float(analysis.get("hazard_score"), 50.0)
    q_prob = safe_float(analysis.get("q_prob"), 50.0)
    lr_rsi = safe_float(analysis.get("transformed_rsi_last"), 50.0)
    price_band_pos = safe_float(analysis.get("price_band_position_pct"), 50.0)
    note = str((tf_row or {}).get("note") or (consensus_row or {}).get("anchor_note") or "").strip()

    if category in {"YÜKSELEN", "YÜKSELİŞE HAZIR", "DİPTEN TOPARLANAN"} or str((consensus_row or {}).get("consensus_label") or "") in {"KONSENSÜS LİDER", "KONSENSÜS UZUN", "YAPILANMA", "ERKEN TOPARLANMA"}:
        direction = f"{pair} için görünüm yukarı yönlü. Takip gücü {round(followthrough, 1)}, dayanıklılık {round(durability, 1)} ve q-prob {round(q_prob, 1)} olduğu için kurulum momentumunu korumaya daha yakın görünüyor."
    elif category in {"DÜŞÜŞ EĞİLİMİ", "AVOID"} or str((consensus_row or {}).get("consensus_label") or "") in {"AYI BASKISI", "UZAK DUR"}:
        direction = f"{pair} için görünüm savunmacı. Hazard {round(hazard, 1)} ve kırılganlık {round(fragility, 1)} yüksek kaldığı için model bu bölgeyi daha çok satış/bekleme tarafına iter."
    else:
        direction = f"{pair} şu an geçiş rejiminde. Sinyal ile risk birbirine yakın olduğu için sistem bunu net bir kırılım yerine seçici izleme alanı olarak okuyor."

    structure = f"Q-ağırlıklı LR-RSI {round(lr_rsi, 1)} seviyesinde; regresyon kanalındaki fiyat konumu %{round(price_band_pos, 1)}. Bu, fiyatın bant içinde {'üst yarıda' if price_band_pos >= 50.0 else 'alt yarıda'} kaldığını ve momentuma {'destek' if lr_rsi >= 55.0 else 'temkin'} verdiğini gösteriyor."
    if note:
        return f"{direction} {structure} Tarayıcı notu: {note}"
    return f"{direction} {structure}"


def _build_pair_detail_payload(pair: str, timeframe: Optional[str] = None, force_refresh: bool = False) -> Dict[str, Any]:
    pair_upper = str(pair or "").upper().strip().replace("/", "_").replace("-", "_")
    if not pair_upper:
        raise RuntimeError("Pair boş olamaz.")
    cache_key = f"{pair_upper}|{str(timeframe or '').strip().lower()}"
    now_ts = time.time()
    if not force_refresh:
        with PAIR_DETAIL_CACHE_LOCK:
            cached = PAIR_DETAIL_CACHE.get(cache_key)
            if cached and (now_ts - safe_float(cached.get("ts"), 0.0)) <= PAIR_DETAIL_TTL_SECONDS:
                return copy.deepcopy(cached.get("payload") or {})

    payload, consensus_row, rows_by_tf = _find_pair_rows(pair_upper)
    live_only = False
    if not rows_by_tf and not consensus_row:
        base_symbol = pair_upper.split("_")[0] if "_" in pair_upper else pair_upper
        consensus_row = {
            "pair": pair_upper,
            "base": base_symbol,
            "base_name": base_symbol,
            "trade_url": f"https://www.gate.io/trade/{pair_upper}",
            "consensus_label": "CANLI DETAY",
            "consensus_score": 50.0,
            "q_prob": 50.0,
            "resilience_score": 50.0,
            "anchor_timeframe": None,
            "anchor_note": "Bu pair henüz tarayıcı state içinde yok; modal canlı candle verisiyle temel teknik görünüm üretir.",
        }
        live_only = True

    available_timeframes = sorted(rows_by_tf.keys(), key=_timeframe_sort_key)
    selected_tf = str(timeframe or "").strip()
    default_tf = "15m" if "15m" in TIMEFRAME_LIMITS else (next(iter(TIMEFRAME_LIMITS.keys())) if TIMEFRAME_LIMITS else "")
    if selected_tf not in rows_by_tf and selected_tf not in TIMEFRAME_LIMITS:
        selected_tf = str((consensus_row or {}).get("anchor_timeframe") or "")
    if selected_tf not in rows_by_tf and selected_tf not in TIMEFRAME_LIMITS:
        selected_tf = available_timeframes[0] if available_timeframes else default_tf
    if not selected_tf:
        selected_tf = default_tf
    if selected_tf and selected_tf not in available_timeframes:
        available_timeframes = [selected_tf] + [tf for tf in available_timeframes if tf != selected_tf]
    tf_row = rows_by_tf.get(selected_tf) or {}

    q_prob_seed = safe_float(tf_row.get("q_prob"), safe_float((consensus_row or {}).get("q_prob"), 50.0))
    data_source = "canlı candle" if live_only else "scanner state + canlı candle"
    candle_error = None
    live_change_pct = None
    charts = {
        "timestamps": [],
        "transformed_rsi": {"values": [], "basis": [], "upper": [], "lower": []},
        "price_channel": {"values": [], "basis": [], "upper": [], "lower": []},
    }
    rsi_bundle: Dict[str, Any] = {"last": safe_float(tf_row.get("rsi14"), 50.0), "band_position_pct": 50.0, "caption": ""}
    price_bundle: Dict[str, Any] = {"last": safe_float(tf_row.get("last_close"), 0.0), "band_position_pct": 50.0, "caption": ""}

    try:
        tf_cfg = TIMEFRAME_LIMITS.get(selected_tf) or next(iter(TIMEFRAME_LIMITS.values()))
        interval = tf_cfg[0]
        history_limit = max(PAIR_DETAIL_HISTORY_LIMIT, int(safe_float(tf_cfg[1], PAIR_DETAIL_HISTORY_LIMIT)))
        client = _build_pair_public_client()
        candles = client.fetch_candles(pair_upper, interval, history_limit).tail(PAIR_DETAIL_HISTORY_LIMIT).reset_index(drop=True)
        if candles is None or candles.empty or len(candles) < 24:
            raise RuntimeError("candle verisi yetersiz")
        q_overlay = quantum_metrics(candles)
        q_prob_live = safe_float(q_overlay.get("q_prob"), q_prob_seed)
        rsi_bundle = _build_transformed_rsi_bundle(candles, q_prob=q_prob_live)
        price_bundle = _build_price_channel_bundle(candles, rsi_bundle=rsi_bundle, q_prob=q_prob_live)
        close_series = pd.to_numeric(candles.get("close"), errors="coerce").dropna().astype(float)
        if len(close_series) >= 2 and safe_float(close_series.iloc[0], 0.0) > 0:
            live_change_pct = ((safe_float(close_series.iloc[-1]) / safe_float(close_series.iloc[0])) - 1.0) * 100.0
        charts = {
            "timestamps": [ts.strftime("%Y-%m-%d %H:%M") if pd.notna(ts) else "" for ts in candles["timestamp"].tolist()],
            "transformed_rsi": {
                "values": _series_to_json_list(rsi_bundle.get("values"), 2),
                "basis": _series_to_json_list(rsi_bundle.get("basis"), 2),
                "upper": _series_to_json_list(rsi_bundle.get("upper"), 2),
                "lower": _series_to_json_list(rsi_bundle.get("lower"), 2),
            },
            "price_channel": {
                "values": _series_to_json_list(price_bundle.get("values"), 8),
                "basis": _series_to_json_list(price_bundle.get("basis"), 8),
                "upper": _series_to_json_list(price_bundle.get("upper"), 8),
                "lower": _series_to_json_list(price_bundle.get("lower"), 8),
                "source_weight_pct": round(safe_float(price_bundle.get("source_weight_pct"), 0.0), 2),
                "lr_rsi_pressure": round(safe_float(price_bundle.get("lr_rsi_pressure"), 0.0), 2),
                "lr_rsi_band_position_pct": round(safe_float(price_bundle.get("lr_rsi_band_position_pct"), 50.0), 2),
            },
        }
        q_prob_seed = q_prob_live
    except Exception as exc:
        candle_error = str(exc)
        data_source = "scanner state"
        if price_bundle.get("last") is None:
            price_bundle["last"] = safe_float(tf_row.get("last_close"), 0.0)

    timeframe_rows = [
        sanitize_for_json(
            {
                "timeframe": tf_name,
                "category": row.get("category"),
                "research_score": round(safe_float(row.get("research_score"), safe_float(row.get("quality_score"), safe_float(row.get("confidence"), 0.0))), 2),
                "hazard_score": round(safe_float(row.get("hazard_score")), 2),
                "followthrough_score": round(safe_float(row.get("followthrough_score")), 2),
                "durability_score": round(safe_float(row.get("durability_score")), 2),
                "fragility_score": round(safe_float(row.get("fragility_score")), 2),
                "note": row.get("note", ""),
            }
        )
        for tf_name, row in sorted(rows_by_tf.items(), key=lambda item: _timeframe_sort_key(item[0]))
    ]

    analysis = sanitize_for_json(
        {
            "last_close": round(safe_float(price_bundle.get("last"), safe_float(tf_row.get("last_close"), 0.0)), 10),
            "change_24h": round(safe_float(tf_row.get("change_24h"), safe_float(live_change_pct, 0.0)), 3),
            "change_label": "24s" if tf_row.get("change_24h") is not None else "pencere",
            "signal_score": round(safe_float(tf_row.get("signal_score"), safe_float((consensus_row or {}).get("signal_score"), safe_float((consensus_row or {}).get("consensus_score"), 50.0))), 2),
            "confidence": round(safe_float(tf_row.get("confidence"), safe_float((consensus_row or {}).get("confidence"), 50.0)), 2),
            "quality_score": round(safe_float(tf_row.get("quality_score"), safe_float((consensus_row or {}).get("quality_score"), safe_float((consensus_row or {}).get("consensus_score"), 50.0))), 2),
            "trend_quality": round(safe_float(tf_row.get("trend_quality"), safe_float((consensus_row or {}).get("trend_quality"), 50.0)), 2),
            "breakout_score": round(safe_float(tf_row.get("breakout_score"), safe_float((consensus_row or {}).get("breakout_score"), 50.0)), 2),
            "bottom_score": round(safe_float(tf_row.get("bottom_score"), safe_float((consensus_row or {}).get("bottom_score"), 50.0)), 2),
            "hazard_score": round(safe_float(tf_row.get("hazard_score"), safe_float((consensus_row or {}).get("hazard_score"), 0.0)), 2),
            "liquidity_score": round(safe_float(tf_row.get("liquidity_score"), safe_float((consensus_row or {}).get("liquidity_score"), 0.0)), 2),
            "q_prob": round(q_prob_seed, 2),
            "resilience_score": round(safe_float(tf_row.get("resilience_score"), safe_float((consensus_row or {}).get("resilience_score"), 50.0)), 2),
            "rsi14": round(safe_float(tf_row.get("rsi14"), safe_float(rsi_bundle.get("raw_rsi_last"), safe_float(rsi_bundle.get("last"), 50.0))), 2),
            "transformed_rsi_last": round(safe_float(rsi_bundle.get("last"), 50.0), 2),
            "transformed_rsi_band_position_pct": round(safe_float(rsi_bundle.get("band_position_pct"), 50.0), 2),
            "price_band_position_pct": round(safe_float(price_bundle.get("band_position_pct"), 50.0), 2),
            "price_channel_source_weight_pct": round(safe_float(price_bundle.get("source_weight_pct"), 0.0), 2),
            "lr_rsi_pressure": round(safe_float(price_bundle.get("lr_rsi_pressure"), 0.0), 2),
            "lr_rsi_slope": round(safe_float(price_bundle.get("lr_rsi_slope"), 0.0), 4),
            "lr_rsi_band_position_pct": round(safe_float(price_bundle.get("lr_rsi_band_position_pct"), 50.0), 2),
            "followthrough_score": round(safe_float(tf_row.get("followthrough_score"), safe_float((consensus_row or {}).get("consensus_score"), 50.0)), 2),
            "durability_score": round(safe_float(tf_row.get("durability_score"), safe_float((consensus_row or {}).get("resilience_score"), 50.0)), 2),
            "fragility_score": round(safe_float(tf_row.get("fragility_score"), 100.0 - safe_float((consensus_row or {}).get("resilience_score"), 50.0)), 2),
            "bullish_conviction": round(safe_float(tf_row.get("bullish_conviction"), safe_float((consensus_row or {}).get("bias"), 0.0) * 50.0 + 50.0), 2),
            "bearish_conviction": round(safe_float(tf_row.get("bearish_conviction"), safe_float((consensus_row or {}).get("bear_pressure"), 50.0)), 2),
            "bear_pressure_score": round(safe_float(tf_row.get("bear_pressure_score"), safe_float((consensus_row or {}).get("bear_pressure"), 50.0)), 2),
        }
    )

    if not timeframe_rows:
        timeframe_rows = [
            sanitize_for_json(
                {
                    "timeframe": selected_tf or "live",
                    "category": tf_row.get("category") or (consensus_row or {}).get("consensus_label") or "CANLI DETAY",
                    "research_score": analysis.get("signal_score"),
                    "hazard_score": analysis.get("hazard_score"),
                    "followthrough_score": analysis.get("followthrough_score"),
                    "durability_score": analysis.get("durability_score"),
                    "fragility_score": analysis.get("fragility_score"),
                    "note": "State satırı yok; canlı candle fallback satırı.",
                }
            )
        ]

    if live_only and not tf_row:
        lr_rsi_live = safe_float(analysis.get("transformed_rsi_last"), 50.0)
        band_pos_live = safe_float(analysis.get("price_band_position_pct"), 50.0)
        q_prob_live = safe_float(analysis.get("q_prob"), 50.0)
        derived_signal = clip(0.42 * lr_rsi_live + 0.33 * band_pos_live + 0.25 * q_prob_live, 0.0, 100.0)
        derived_follow = clip(0.55 * lr_rsi_live + 0.45 * band_pos_live, 0.0, 100.0)
        derived_hazard = clip(100.0 - (0.54 * derived_signal + 0.46 * q_prob_live), 0.0, 100.0)
        analysis.update(
            {
                "signal_score": round(derived_signal, 2),
                "confidence": round(max(35.0, min(82.0, 45.0 + abs(derived_signal - 50.0) * 0.65)), 2),
                "quality_score": round((derived_signal + q_prob_live) / 2.0, 2),
                "trend_quality": round(derived_follow, 2),
                "breakout_score": round(max(0.0, band_pos_live - 48.0) * 1.45, 2),
                "bottom_score": round(max(0.0, 52.0 - band_pos_live) * 1.35, 2),
                "hazard_score": round(derived_hazard, 2),
                "followthrough_score": round(derived_follow, 2),
                "durability_score": round(q_prob_live, 2),
                "fragility_score": round(100.0 - q_prob_live, 2),
                "bullish_conviction": round(max(0.0, derived_signal - 40.0) * 1.15, 2),
                "bearish_conviction": round(max(0.0, 60.0 - derived_signal) * 1.10, 2),
                "bear_pressure_score": round(max(0.0, 100.0 - derived_signal), 2),
            }
        )

    story = _pair_story(consensus_row or {}, tf_row, analysis)
    result = sanitize_for_json(
        {
            "pair": pair_upper,
            "base": (consensus_row or {}).get("base") or tf_row.get("base"),
            "base_name": (consensus_row or {}).get("base_name") or tf_row.get("base_name"),
            "trade_url": (consensus_row or {}).get("trade_url") or tf_row.get("trade_url", ""),
            "timeframe": selected_tf,
            "available_timeframes": available_timeframes,
            "consensus_label": (consensus_row or {}).get("consensus_label") or tf_row.get("category"),
            "consensus_score": round(safe_float((consensus_row or {}).get("consensus_score"), safe_float(tf_row.get("research_score"), 0.0)), 2),
            "category": tf_row.get("category") or (consensus_row or {}).get("consensus_label"),
            "note": tf_row.get("note") or (consensus_row or {}).get("anchor_note") or "",
            "story": story,
            "story_note": "Not: burada kullanılan “Q-ağırlıklı” katman, scanner içindeki q-prob olasılık metriğini kullanır; gerçek kuantum donanımı kullanılmaz.",
            "generated_at": now_iso(),
            "data_source": data_source,
            "timeframe_rows": timeframe_rows,
            "timeframe_note": "Satırlar, bu pair için state içinde bulunan tüm timeframe skor özetlerini gösterir.",
            "analysis": analysis,
            "charts": charts,
            "rsi_caption": rsi_bundle.get("caption") or "LR-RSI grafiği hazır.",
            "price_caption": price_bundle.get("caption") or "Regresyon fiyat kanalı hazır.",
            "warnings": [candle_error] if candle_error else [],
            "scan_last_success": payload.get("last_success_scan"),
        }
    )
    with PAIR_DETAIL_CACHE_LOCK:
        PAIR_DETAIL_CACHE[cache_key] = {"ts": now_ts, "payload": copy.deepcopy(result)}
    return result




@APP.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    if COLAB_TEST_MODE and COLAB_REQUIRE_PUBLIC_TOKEN and COLAB_API_TOKEN and not _colab_token_authorized(request):
        token_required_html = """
<!DOCTYPE html>
<html lang="tr">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Gate.io AI Research Trader - Colab token gerekli</title></head>
<body style="font-family:Arial,sans-serif;background:#0f172a;color:#e5eefb;padding:32px">
  <div style="max-width:760px;margin:auto;border:1px solid rgba(255,255,255,.16);border-radius:18px;padding:24px;background:#111827">
    <h1>Gate.io AI Research Trader</h1>
    <p>Bu Colab test dashboard'u public tünelde token ile korunuyor.</p>
    <p>Notebook'taki tünel hücresinde verilen <strong>tokenli linki</strong> aç.</p>
    <p style="opacity:.75">Canlı Gate emirleri bu test profilinde varsayılan olarak kilitlidir.</p>
  </div>
</body>
</html>
"""
        return HTMLResponse(token_required_html)
    html = INDEX_HTML.replace("__COLAB_API_TOKEN__", COLAB_API_TOKEN)
    response = HTMLResponse(html)
    if COLAB_API_TOKEN:
        response.set_cookie("colab_api_token", COLAB_API_TOKEN, httponly=False, samesite="lax")
    return response


@APP.get("/api/state")
def api_state() -> JSONResponse:
    return JSONResponse(STATE.read())


@APP.get("/api/summary")
def api_summary() -> JSONResponse:
    return JSONResponse(STATE.read_summary())


@APP.get("/api/timeframe/{timeframe}")
def api_timeframe(timeframe: str) -> JSONResponse:
    rows = STATE.read_timeframe(timeframe)
    return JSONResponse({"timeframe": timeframe, "rows": rows, "count": len(rows)})



@APP.get("/api/consensus")
def api_consensus(limit: int = Query(default=50, ge=0)) -> JSONResponse:
    payload = STATE.read_summary()
    rows = list(payload.get("consensus", []) or [])
    if limit:
        rows = rows[:limit]
    return JSONResponse({
        "rows": rows,
        "count": len(rows),
        "market_regime": payload.get("market_regime", {}),
        "consensus_count": payload.get("consensus_count", len(rows)),
        "truncated": payload.get("consensus_truncated", False),
    })


@APP.get("/api/pair-detail")
def api_pair_detail(
    pair: str = Query(..., min_length=3),
    timeframe: Optional[str] = Query(default=None),
    force: bool = Query(default=False),
) -> JSONResponse:
    try:
        payload = _build_pair_detail_payload(pair=pair, timeframe=timeframe, force_refresh=force)
        return JSONResponse(payload)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc), "pair": pair, "timeframe": timeframe}, status_code=404)


@APP.get("/api/export_consensus.csv")
def api_export_consensus(limit: int = Query(default=0, ge=0)) -> Response:
    payload = STATE.read_summary()
    rows = list(payload.get("consensus", []) or [])
    if limit:
        rows = rows[:limit]
    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    headers = {
        "Content-Disposition": 'attachment; filename="gateio_consensus.csv"'
    }
    return Response(content=csv_bytes, media_type="text/csv; charset=utf-8", headers=headers)


@APP.get("/api/export.csv")
def api_export_csv(
    timeframe: str = Query(default="15m"),
    category: str = Query(default=""),
    limit: int = Query(default=0, ge=0),
) -> Response:
    rows = STATE.read_timeframe(timeframe)
    if category:
        rows = [row for row in rows if str(row.get("category", "")) == category]
    if limit:
        rows = rows[:limit]
    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    headers = {
        "Content-Disposition": f'attachment; filename="gateio_scan_{timeframe}.csv"'
    }
    return Response(content=csv_bytes, media_type="text/csv; charset=utf-8", headers=headers)


@APP.get("/api/runtime-settings")
def api_runtime_settings() -> JSONResponse:
    return JSONResponse(get_runtime_settings())


@APP.post("/api/runtime-settings")
async def api_runtime_settings_update(request: Request) -> JSONResponse:
    payload: Dict[str, Any] = {}
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    settings = save_runtime_settings(
        pair_scan_mode=payload.get("pair_scan_mode"),
        pair_scan_limit=payload.get("pair_scan_limit"),
    )
    if "STATE" in globals():
        current = STATE.read()
        current.update(
            {
                "pair_scan_mode": settings.get("pair_scan_mode"),
                "pair_scan_limit": settings.get("pair_scan_limit"),
            }
        )
        STATE.update(current)
    return JSONResponse({"ok": True, **settings})


@APP.post("/api/trigger-scan")
async def api_trigger_scan(request: Request, profile: str = Query(default="full")) -> Dict[str, Any]:
    start_scan_thread_if_needed()
    profile = "bootstrap" if str(profile).strip().lower() == "bootstrap" else "full"
    body: Dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        body = {}

    next_settings = get_runtime_settings()
    requested_mode = body.get("pair_scan_mode") if isinstance(body, dict) else None
    requested_limit = body.get("pair_scan_limit") if isinstance(body, dict) else None
    force_new = safe_bool(body.get("force_new"), False) if isinstance(body, dict) else False
    dedupe_nonce = str(body.get("dedupe_nonce") or "").strip() if isinstance(body, dict) else ""
    if requested_mode is not None or requested_limit is not None:
        next_settings = save_runtime_settings(pair_scan_mode=requested_mode, pair_scan_limit=requested_limit)

    job_mode = str(next_settings.get("pair_scan_mode") or "auto")
    job_limit = int(safe_float(next_settings.get("pair_scan_limit"), 0))
    base_key = f"manual:{profile}:{job_mode}:{job_limit if job_mode == 'manual' else job_mode}"
    dedupe_key = f"{base_key}:{dedupe_nonce or uuid.uuid4().hex[:8]}" if force_new else base_key

    job, created, reason = enqueue_scan_job(
        profile=profile,
        source="manual",
        reason="Dashboard hızlı evren taraması" if force_new else "Dashboard tetikleyicisi",
        dedupe_key=dedupe_key,
        pair_scan_mode=job_mode,
        pair_scan_limit=job_limit,
    )
    payload = STATE.read_health()
    if "STATE" in globals():
        current = STATE.read()
        current.update(
            {
                "pair_scan_mode": job_mode,
                "pair_scan_limit": job_limit,
            }
        )
        STATE.update(current)
    return {
        "queued": bool(job),
        "created": bool(created),
        "reason": reason,
        "requested_at": now_iso(),
        "status": payload.get("status"),
        "last_scan": payload.get("last_scan"),
        "scan_profile": payload.get("scan_profile"),
        "last_success_scan": payload.get("last_success_scan"),
        "job": job,
        "queue_size": len(_queued_jobs_snapshot()),
        "current_job": _current_job_snapshot(),
        "pair_scan_mode": job_mode,
        "pair_scan_limit": job_limit,
        "force_new": bool(force_new),
    }


@APP.get("/api/jobs")
def api_jobs() -> JSONResponse:
    return JSONResponse(
        {
            "current_job": _current_job_snapshot(),
            "queued_jobs": _queued_jobs_snapshot(),
            "job_history": _job_history_snapshot(),
            "scan_progress": (STATE.read_health() or {}).get("scan_progress", {}),
        }
    )


@APP.get("/api/events")
def api_events() -> StreamingResponse:
    subscriber = _subscribe_events()

    def event_stream():
        try:
            initial = {
                "summary": STATE.read_summary(),
                "health": STATE.read_health(),
                "jobs": {
                    "current_job": _current_job_snapshot(),
                    "queued_jobs": _queued_jobs_snapshot(),
                    "job_history": _job_history_snapshot(),
                },
            }
            yield f"event: state\ndata: {json.dumps(sanitize_for_json(initial), ensure_ascii=False)}\n\n"
            while True:
                try:
                    item = subscriber.get(timeout=EVENT_HEARTBEAT_SECONDS)
                    event_name = str(item.get("event") or "state")
                    payload = sanitize_for_json(item.get("payload") or {})
                except queue.Empty:
                    event_name = "ping"
                    payload = {"ts": now_iso()}
                yield f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except GeneratorExit:
            return
        finally:
            _unsubscribe_events(subscriber)

    headers = {
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    }
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)


@APP.get("/api/colab-test-status")
def api_colab_test_status() -> Dict[str, Any]:
    return sanitize_for_json({
        "ok": True,
        "colab_test_mode": bool(COLAB_TEST_MODE),
        "public_token_required": bool(COLAB_REQUIRE_PUBLIC_TOKEN),
        "live_order_locked": bool(COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING),
        "force_execution_mode": COLAB_FORCE_EXECUTION_MODE,
        "mock_llm_enabled": bool(COLAB_ENABLE_MOCK_LLM),
        "paper_fee_bps": COLAB_PAPER_FEE_BPS,
        "paper_slippage_bps": COLAB_PAPER_SLIPPAGE_BPS,
        "max_order_quote_usdt": COLAB_MAX_ORDER_QUOTE_USDT,
    })


@APP.get("/api/health")
def api_health() -> Dict[str, Any]:
    health = STATE.read_health()
    health["colab_test_mode"] = bool(COLAB_TEST_MODE)
    health["live_order_locked"] = bool(COLAB_TEST_MODE and not COLAB_ALLOW_LIVE_TRADING)
    return health





# ===== Research dashboard + adaptive scoring patch (v11) =====

SCAN_HISTORY_LIMIT = int(CONFIG.get("SCAN_HISTORY_LIMIT", 16))
TOP_ALERTS_LIMIT = int(CONFIG.get("TOP_ALERTS_LIMIT", 18))
SUMMARY_CONSENSUS_LIMIT = int(CONFIG.get("SUMMARY_CONSENSUS_LIMIT", 60))
OPPORTUNITY_SIGNAL_CUT = float(CONFIG.get("OPPORTUNITY_SIGNAL_CUT", 68.0))
DEFENSIVE_SIGNAL_CUT = float(CONFIG.get("DEFENSIVE_SIGNAL_CUT", 66.0))
AUTO_ALERT_DELTA_CUT = float(CONFIG.get("AUTO_ALERT_DELTA_CUT", 8.0))


def _pct_rank_values(values: List[float]) -> List[float]:
    s = pd.Series(values, dtype=float)
    if len(s.dropna()) < 3:
        return [50.0 for _ in values]
    ranked = (s.rank(method="average", pct=True).fillna(0.5) * 100.0).tolist()
    return [round(float(v), 2) for v in ranked]


def _safe_pct_from_unit(value: float) -> float:
    v = safe_float(value)
    if abs(v) <= 1.5:
        return clip(v * 100.0, 0.0, 100.0)
    return clip(v, 0.0, 100.0)


def _tf_regime_mode(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "balanced"
    n = max(len(rows), 1)
    bull = sum(1 for row in rows if str(row.get("category")) in BULLISH_CATEGORIES) * 100.0 / n
    bear = sum(1 for row in rows if str(row.get("category")) in BEARISH_CATEGORIES) * 100.0 / n
    avg_signal = float(np.mean([safe_float(row.get("signal_score")) for row in rows]))
    avg_hazard = float(np.mean([safe_float(row.get("hazard_score")) for row in rows]))
    breakout_ready = float(np.mean([1.0 if safe_float(row.get("breakout_score")) >= 68.0 else 0.0 for row in rows])) * 100.0
    if bear >= 42.0 or avg_hazard >= 66.0:
        return "defensive"
    if bull >= 44.0 and avg_signal >= 8.0 and avg_hazard < 58.0:
        return "trend"
    if breakout_ready >= 20.0:
        return "rotation"
    return "balanced"


def _setup_bucket(row: Dict[str, Any]) -> str:
    category = str(row.get("category") or "NÖTR")
    if safe_float(row.get("hazard_score")) >= 80.0 or category == "AVOID":
        return "uzak-dur"
    if category == "YÜKSELİŞE HAZIR" or int(row.get("breakout_trigger", 0)) == 1 or int(row.get("squeeze_release_up", 0)) == 1:
        return "breakout"
    if category == "YÜKSELEN":
        return "trend"
    if category == "DİPTEN TOPARLANAN" or safe_float(row.get("bottom_score")) >= 64.0:
        return "toparlanma"
    if safe_float(row.get("defensive_score"), 0.0) >= DEFENSIVE_SIGNAL_CUT and safe_float(row.get("resilience_score")) >= 64.0:
        return "defansif"
    if category == "DÜŞÜŞ EĞİLİMİ":
        return "ayı"
    return "denge"


def _thesis_tags(row: Dict[str, Any], is_consensus: bool = False) -> List[str]:
    tags: List[str] = []
    if safe_float(row.get("q_prob"), 50.0) >= 68.0 and _safe_pct_from_unit(row.get("q_coh", 0.0)) >= 55.0:
        tags.append("akış")
    if safe_float(row.get("resilience_score"), 50.0) >= 68.0:
        tags.append("resilience")
    if safe_float(row.get("durability_score"), 50.0) >= 68.0:
        tags.append("dayanıklı")
    if safe_float(row.get("followthrough_score"), 50.0) >= 68.0:
        tags.append("takip")
    if safe_float(row.get("stealth_accum_score"), 50.0) >= 64.0:
        tags.append("sessiz-birikim")
    if safe_float(row.get("liquidity_score"), 50.0) >= 70.0:
        tags.append("likidite")
    if safe_float(row.get("trend_quality"), 50.0) >= 66.0:
        tags.append("trend")
    if safe_float(row.get("timing_score"), safe_float(row.get("breakout_score"), 0.0)) >= 70.0:
        tags.append("zamanlama")
    if safe_float(row.get("opportunity_score"), safe_float(row.get("consensus_score"), 0.0)) >= 72.0:
        tags.append("yüksek-konviksyon")
    if safe_float(row.get("defensive_score"), 0.0) >= 72.0:
        tags.append("defansif")
    if safe_float(row.get("crowding_risk"), 0.0) >= 74.0:
        tags.append("kalabalık")
    if safe_float(row.get("fragility_score"), 0.0) >= 74.0 or safe_float(row.get("hazard_score"), 0.0) >= 76.0:
        tags.append("risk")
    if is_consensus and safe_float(row.get("alignment_pct"), 0.0) >= 68.0:
        tags.append("konsensüs")
    bucket = str(row.get("setup_bucket") or "").strip()
    if bucket and bucket not in {"denge", "uzak-dur"}:
        tags.append(bucket)
    seen = set()
    out: List[str] = []
    for tag in tags:
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
        if len(out) >= 6:
            break
    return out


def _row_alerts(row: Dict[str, Any]) -> List[str]:
    alerts: List[str] = []
    if safe_float(row.get("factor_stack_score"), 0.0) >= 74.0 and safe_float(row.get("hazard_score"), 100.0) < 50.0:
        alerts.append("factor stack hizalı")
    if safe_float(row.get("followthrough_score"), 0.0) >= 70.0 and safe_float(row.get("durability_score"), 0.0) >= 66.0:
        alerts.append("takip + dayanıklılık güçlü")
    if safe_float(row.get("timing_score"), 0.0) >= 72.0 and safe_float(row.get("breakout_score"), 0.0) >= 68.0:
        alerts.append("breakout ateşleniyor")
    if safe_float(row.get("stealth_accum_score"), 0.0) >= 66.0 and safe_float(row.get("absorption_score"), 0.0) >= 62.0:
        alerts.append("sessiz birikim algısı")
    if safe_float(row.get("rank_score_delta"), 0.0) >= AUTO_ALERT_DELTA_CUT:
        alerts.append("skor hızlı yükseliyor")
    if safe_float(row.get("defensive_score"), 0.0) >= 72.0 and safe_float(row.get("resilience_score"), 0.0) >= 68.0 and safe_float(row.get("hazard_score"), 100.0) < 52.0:
        alerts.append("defansif lider")
    if safe_float(row.get("crowding_risk"), 0.0) >= 78.0:
        alerts.append("crowding / pump riski")
    if safe_float(row.get("fragility_score"), 0.0) >= 78.0 or safe_float(row.get("hazard_score"), 0.0) >= 80.0:
        alerts.append("fragility çok yüksek")
    if safe_float(row.get("liquidity_score"), 100.0) < 30.0:
        alerts.append("likidite zayıf")
    return alerts[:4]


def _enrich_timeframe_rows(
    rows: List[Dict[str, Any]],
    timeframe: str,
    previous_rows: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    if not rows:
        return []
    previous_lookup = {str(r.get("pair")): r for r in (previous_rows or []) if str(r.get("pair"))}
    out = [dict(row) for row in rows]
    mode = _tf_regime_mode(out)

    signal_long_values = [clip((safe_float(r.get("signal_score")) + 100.0) / 2.0, 0.0, 100.0) for r in out]
    hazard_safe_values = [clip(100.0 - safe_float(r.get("hazard_score")), 0.0, 100.0) for r in out]
    q_values = [clip(safe_float(r.get("q_prob"), 50.0), 0.0, 100.0) for r in out]
    r_values = [clip(safe_float(r.get("resilience_score"), 50.0), 0.0, 100.0) for r in out]
    quality_values = [clip(safe_float(r.get("quality_score"), 50.0), 0.0, 100.0) for r in out]
    liquidity_values = [clip(safe_float(r.get("liquidity_score"), 50.0), 0.0, 100.0) for r in out]
    breakout_values = [clip(safe_float(r.get("breakout_score"), 50.0), 0.0, 100.0) for r in out]
    alpha_values = [safe_float(r.get("alpha_score"), 0.0) for r in out]
    volume_values = [safe_float(r.get("quote_volume_24h"), 0.0) for r in out]
    independence_values = [clip(safe_float(r.get("independence"), 50.0), 0.0, 100.0) for r in out]

    signal_pct = _pct_rank_values(signal_long_values)
    hazard_safe_pct = _pct_rank_values(hazard_safe_values)
    q_pct = _pct_rank_values(q_values)
    r_pct = _pct_rank_values(r_values)
    quality_pct = _pct_rank_values(quality_values)
    breakout_pct = _pct_rank_values(breakout_values)
    alpha_pct = _pct_rank_values(alpha_values)
    volume_pct = _pct_rank_values(volume_values)
    independence_pct = _pct_rank_values(independence_values)

    for idx, row in enumerate(out):
        signal_long = signal_long_values[idx]
        hazard_safe = hazard_safe_values[idx]
        adx_scaled = clip(safe_float(row.get("adx14"), 0.0) * (100.0 / 36.0), 0.0, 100.0)
        q_coh_scaled = _safe_pct_from_unit(row.get("q_coh", 0.0))
        trend_r2_scaled = _safe_pct_from_unit(row.get("trend_r2", 0.0))
        trend_quality = clip(safe_float(row.get("trend_quality"), 50.0), 0.0, 100.0)
        trend_eff = clip(safe_float(row.get("trend_efficiency"), 50.0), 0.0, 100.0)
        vol_persist = clip(safe_float(row.get("volume_persistence"), 50.0), 0.0, 100.0)
        vol_surprise = clip(safe_float(row.get("volume_surprise_score"), 50.0), 0.0, 100.0)
        local_resilience = clip(safe_float(row.get("local_resilience_score"), 50.0), 0.0, 100.0)
        consolidation = clip(safe_float(row.get("consolidation_score"), 50.0), 0.0, 100.0)
        q_prob = q_values[idx]
        resilience = r_values[idx]
        liquidity = liquidity_values[idx]
        quality = quality_values[idx]
        breakout = breakout_values[idx]
        followthrough = clip(safe_float(row.get("followthrough_score"), 50.0), 0.0, 100.0)
        durability = clip(safe_float(row.get("durability_score"), 50.0), 0.0, 100.0)
        stealth = clip(safe_float(row.get("stealth_accum_score"), 50.0), 0.0, 100.0)
        fragility = clip(safe_float(row.get("fragility_score"), 50.0), 0.0, 100.0)
        crowding_risk = clip(
            0.24 * clip(safe_float(row.get("pump_risk"), 0.0), 0.0, 100.0)
            + 0.18 * clip(safe_float(row.get("exhaustion_score"), 0.0), 0.0, 100.0)
            + 0.12 * vol_surprise
            + 0.10 * clip(safe_float(row.get("volatility_regime"), 50.0), 0.0, 100.0)
            + 0.10 * fragility
            + 0.08 * max(0.0, safe_float(row.get("price_vs_ema_pct"), 0.0) * 14.0)
            + 0.08 * max(0.0, safe_float(row.get("change_24h"), 0.0) * 3.0)
            + 0.10 * (100.0 - clip(safe_float(row.get("illiq_score"), 50.0), 0.0, 100.0)),
            0.0,
            100.0,
        )
        stability_score = clip(
            0.18 * trend_quality
            + 0.12 * trend_eff
            + 0.10 * vol_persist
            + 0.10 * hazard_safe
            + 0.10 * resilience
            + 0.10 * durability
            + 0.10 * followthrough
            + 0.07 * trend_r2_scaled
            + 0.05 * q_coh_scaled
            + 0.08 * local_resilience
            + 0.08 * stealth
            - 0.08 * fragility,
            0.0,
            100.0,
        )
        timing_score = clip(
            0.22 * breakout
            + 0.14 * vol_surprise
            + 0.10 * vol_persist
            + 0.10 * consolidation
            + 0.10 * trend_eff
            + 0.08 * adx_scaled
            + 0.12 * followthrough
            + 0.08 * stealth
            + 0.06 * (100.0 if int(row.get("breakout_trigger", 0)) == 1 else 0.0)
            + 0.06 * (100.0 if int(row.get("squeeze_release_up", 0)) == 1 else 0.0)
            - 0.08 * fragility,
            0.0,
            100.0,
        )
        relative_strength_score = clip(
            0.42 * alpha_pct[idx]
            + 0.24 * signal_pct[idx]
            + 0.14 * q_pct[idx]
            + 0.12 * r_pct[idx]
            + 0.08 * independence_pct[idx],
            0.0,
            100.0,
        )
        factor_stack_score = clip(
            0.14 * q_prob
            + 0.16 * resilience
            + 0.14 * quality
            + 0.10 * liquidity
            + 0.12 * stability_score
            + 0.10 * signal_long
            + 0.08 * breakout
            + 0.08 * followthrough
            + 0.08 * durability
            + 0.06 * stealth
            + 0.04 * hazard_safe
            - 0.08 * fragility,
            0.0,
            100.0,
        )
        opportunity_score = clip(
            0.18 * quality
            + 0.12 * signal_long
            + 0.09 * breakout
            + 0.08 * q_prob
            + 0.08 * resilience
            + 0.06 * liquidity
            + 0.08 * stability_score
            + 0.07 * relative_strength_score
            + 0.08 * timing_score
            + 0.10 * followthrough
            + 0.08 * durability
            + 0.06 * stealth
            + 0.04 * hazard_safe
            - 0.10 * crowding_risk
            - 0.08 * fragility,
            0.0,
            100.0,
        )
        defensive_score = clip(
            0.22 * resilience
            + 0.14 * hazard_safe
            + 0.12 * liquidity
            + 0.10 * stability_score
            + 0.08 * clip(safe_float(row.get("independence"), 50.0), 0.0, 100.0)
            + 0.08 * quality
            + 0.10 * local_resilience
            + 0.10 * durability
            + 0.06 * followthrough
            - 0.08 * fragility,
            0.0,
            100.0,
        )
        if mode == "trend":
            research_score = clip(
                0.38 * opportunity_score
                + 0.18 * timing_score
                + 0.16 * quality
                + 0.14 * stability_score
                + 0.14 * defensive_score,
                0.0,
                100.0,
            )
        elif mode == "defensive":
            research_score = clip(
                0.38 * defensive_score
                + 0.18 * stability_score
                + 0.16 * liquidity
                + 0.14 * quality
                + 0.14 * opportunity_score,
                0.0,
                100.0,
            )
        elif mode == "rotation":
            research_score = clip(
                0.30 * opportunity_score
                + 0.22 * timing_score
                + 0.18 * quality
                + 0.16 * defensive_score
                + 0.14 * stability_score,
                0.0,
                100.0,
            )
        else:
            research_score = clip(
                0.33 * opportunity_score
                + 0.18 * timing_score
                + 0.18 * quality
                + 0.16 * defensive_score
                + 0.15 * stability_score,
                0.0,
                100.0,
            )

        prev_row = previous_lookup.get(str(row.get("pair")) or "")
        prev_score = safe_float((prev_row or {}).get("research_score"), safe_float((prev_row or {}).get("opportunity_score"), research_score))
        prev_quality = safe_float((prev_row or {}).get("quality_score"), quality)
        row.update(
            {
                "timeframe_mode": mode,
                "signal_long_score": round(signal_long, 2),
                "hazard_safe_score": round(hazard_safe, 2),
                "q_percentile": round(q_pct[idx], 2),
                "resilience_percentile": round(r_pct[idx], 2),
                "quality_percentile": round(quality_pct[idx], 2),
                "signal_percentile": round(signal_pct[idx], 2),
                "breakout_percentile": round(breakout_pct[idx], 2),
                "alpha_percentile": round(alpha_pct[idx], 2),
                "volume_percentile": round(volume_pct[idx], 2),
                "stability_score": round(stability_score, 2),
                "timing_score": round(timing_score, 2),
                "crowding_risk": round(crowding_risk, 2),
                "relative_strength_score": round(relative_strength_score, 2),
                "factor_stack_score": round(factor_stack_score, 2),
                "opportunity_score": round(opportunity_score, 2),
                "defensive_score": round(defensive_score, 2),
                "research_score": round(research_score, 2),
                "quality_delta": round(quality - prev_quality, 2),
                "rank_score_delta": round(research_score - prev_score, 2),
            }
        )

    out.sort(
        key=lambda row: (
            -safe_float(row.get("research_score")),
            -safe_float(row.get("opportunity_score")),
            -safe_float(row.get("quality_score")),
            safe_float(row.get("hazard_score")),
        )
    )
    previous_rank_map = {
        pair: idx + 1
        for idx, pair in enumerate([str(r.get("pair")) for r in (previous_rows or []) if str(r.get("pair"))])
    }
    for rank, row in enumerate(out, start=1):
        pair = str(row.get("pair") or "")
        prev_rank = previous_rank_map.get(pair)
        row["rank"] = rank
        row["prev_rank"] = prev_rank
        row["rank_delta"] = (prev_rank - rank) if prev_rank else None
        row["new_entry"] = bool(prev_rank is None and safe_float(row.get("research_score")) >= OPPORTUNITY_SIGNAL_CUT - 2.0)
        row["setup_bucket"] = _setup_bucket(row)
        row["thesis_tags"] = _thesis_tags(row, is_consensus=False)
        row["alert_flags"] = _row_alerts(row)
    return sanitize_for_json(out)


_base_build_watchlists = build_watchlists
_base_build_factor_leaderboards = build_factor_leaderboards
_base_build_factor_breadth = build_factor_breadth
_base_build_market_breadth = build_market_breadth
_base_refresh_derived_views = refresh_derived_views


def build_watchlists(rows: List[Dict[str, Any]], top_n: int = 6) -> Dict[str, List[Dict[str, Any]]]:
    def pack(items: List[Dict[str, Any]], score_key: str) -> List[Dict[str, Any]]:
        out_items = []
        for row in items[:top_n]:
            out_items.append(
                {
                    "pair": row.get("pair"),
                    "base_name": row.get("base_name"),
                    "category": row.get("category"),
                    "score": round(safe_float(row.get(score_key)), 2),
                    "delta": round(safe_float(row.get("rank_score_delta")), 2),
                    "trade_url": row.get("trade_url", ""),
                }
            )
        return out_items

    safe_rows = [dict(r) for r in (rows or [])]
    trend = sorted(
        [r for r in safe_rows if str(r.get("category")) == "YÜKSELEN"],
        key=lambda r: (-safe_float(r.get("research_score")), -safe_float(r.get("opportunity_score"))),
    )
    breakout = sorted(
        [r for r in safe_rows if str(r.get("category")) == "YÜKSELİŞE HAZIR"],
        key=lambda r: (-safe_float(r.get("timing_score")), -safe_float(r.get("research_score"))),
    )
    recovery = sorted(
        [r for r in safe_rows if str(r.get("category")) == "DİPTEN TOPARLANAN"],
        key=lambda r: (-safe_float(r.get("resilience_score")), -safe_float(r.get("bottom_score"))),
    )
    bearish = sorted(
        [r for r in safe_rows if str(r.get("category")) == "DÜŞÜŞ EĞİLİMİ"],
        key=lambda r: (-safe_float(r.get("hazard_score")), -safe_float(r.get("downtrend_score"))),
    )
    defensive = sorted(
        [r for r in safe_rows if safe_float(r.get("defensive_score")) >= DEFENSIVE_SIGNAL_CUT and safe_float(r.get("hazard_score")) < 62.0],
        key=lambda r: (-safe_float(r.get("defensive_score")), -safe_float(r.get("resilience_score"))),
    )
    upgrades = sorted(
        [r for r in safe_rows if safe_float(r.get("rank_score_delta")) > 0.0],
        key=lambda r: (-safe_float(r.get("rank_score_delta")), -safe_float(r.get("research_score"))),
    )
    return {
        "yukselen": pack(trend, "research_score"),
        "hazir": pack(breakout, "timing_score"),
        "dip": pack(recovery, "resilience_score"),
        "dusus": pack(bearish, "hazard_score"),
        "defensive": pack(defensive, "defensive_score"),
        "upgrades": pack(upgrades, "rank_score_delta"),
    }


def build_factor_leaderboards(timeframes_payload: Dict[str, List[Dict[str, Any]]], top_n: int = FACTOR_TOP_N) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    def pack(items: List[Dict[str, Any]], score_key: str) -> List[Dict[str, Any]]:
        out_items = []
        for item in items[:top_n]:
            out_items.append(
                {
                    "pair": item.get("pair"),
                    "base_name": item.get("base_name"),
                    "category": item.get("category"),
                    "score": round(safe_float(item.get(score_key)), 2),
                    "confidence": round(safe_float(item.get("confidence")), 2),
                    "delta": round(safe_float(item.get("rank_score_delta")), 2),
                    "trade_url": item.get("trade_url", ""),
                    "tags": item.get("thesis_tags", [])[:4],
                }
            )
        return out_items

    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for tf, rows in (timeframes_payload or {}).items():
        subset = [
            row
            for row in (rows or [])
            if safe_float(row.get("liquidity_score")) >= 28.0 and safe_float(row.get("hazard_score")) < 82.0
        ]
        out[tf] = {
            "quality": pack(sorted(subset, key=lambda r: (-safe_float(r.get("quality_score")), -safe_float(r.get("research_score")))), "quality_score"),
            "followthrough": pack(sorted(subset, key=lambda r: (-safe_float(r.get("followthrough_score")), -safe_float(r.get("research_score")))), "followthrough_score"),
            "durability": pack(sorted(subset, key=lambda r: (-safe_float(r.get("durability_score")), -safe_float(r.get("defensive_score")))), "durability_score"),
            "stealth": pack(sorted(subset, key=lambda r: (-safe_float(r.get("stealth_accum_score")), -safe_float(r.get("research_score")))), "stealth_accum_score"),
            "resilience": pack(sorted(subset, key=lambda r: (-safe_float(r.get("resilience_score")), -safe_float(r.get("defensive_score")))), "resilience_score"),
            "opportunity": pack(sorted(subset, key=lambda r: (-safe_float(r.get("opportunity_score")), -safe_float(r.get("research_score")))), "opportunity_score"),
            "defensive": pack(sorted(subset, key=lambda r: (-safe_float(r.get("defensive_score")), -safe_float(r.get("resilience_score")))), "defensive_score"),
            "upgrades": pack(sorted(subset, key=lambda r: (-safe_float(r.get("rank_score_delta")), -safe_float(r.get("research_score")))), "rank_score_delta"),
        }
    return out


def build_factor_breadth(timeframes_payload: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    base = _base_build_factor_breadth(timeframes_payload)
    by_timeframe = base.get("by_timeframe", {})
    weighted_rows: List[Tuple[float, Dict[str, Any]]] = []
    for tf, rows in (timeframes_payload or {}).items():
        metrics = by_timeframe.setdefault(tf, {})
        n = len(rows or [])
        if n == 0:
            metrics.update(
                {
                    "avg_opportunity": 0.0,
                    "avg_defensive": 0.0,
                    "avg_stability": 0.0,
                    "opportunity_ready_pct": 0.0,
                    "defensive_ready_pct": 0.0,
                    "crowding_high_pct": 0.0,
                    "aligned_pct": 0.0,
                }
            )
            weighted_rows.append((float(CONSENSUS_TIMEFRAME_WEIGHTS.get(tf, 0.0)), metrics))
            continue
        avg_opportunity = float(np.mean([safe_float(r.get("opportunity_score")) for r in rows]))
        avg_defensive = float(np.mean([safe_float(r.get("defensive_score")) for r in rows]))
        avg_stability = float(np.mean([safe_float(r.get("stability_score")) for r in rows]))
        opportunity_ready = sum(1 for r in rows if safe_float(r.get("opportunity_score")) >= OPPORTUNITY_SIGNAL_CUT)
        defensive_ready = sum(1 for r in rows if safe_float(r.get("defensive_score")) >= DEFENSIVE_SIGNAL_CUT)
        crowding_high = sum(1 for r in rows if safe_float(r.get("crowding_risk")) >= 72.0)
        aligned = sum(1 for r in rows if safe_float(r.get("factor_stack_score")) >= 70.0 and safe_float(r.get("hazard_score")) < 58.0)
        metrics.update(
            {
                "avg_opportunity": round(avg_opportunity, 2),
                "avg_defensive": round(avg_defensive, 2),
                "avg_stability": round(avg_stability, 2),
                "opportunity_ready_pct": round(100.0 * opportunity_ready / n, 2),
                "defensive_ready_pct": round(100.0 * defensive_ready / n, 2),
                "crowding_high_pct": round(100.0 * crowding_high / n, 2),
                "aligned_pct": round(100.0 * aligned / n, 2),
            }
        )
        weighted_rows.append((float(CONSENSUS_TIMEFRAME_WEIGHTS.get(tf, 0.0)), metrics))
    total_weight = sum(w for w, _ in weighted_rows) or 1.0
    base["overall"] = sanitize_for_json(
        {
            **base.get("overall", {}),
            "avg_opportunity": round(sum(w * safe_float(row.get("avg_opportunity")) for w, row in weighted_rows) / total_weight, 2),
            "avg_defensive": round(sum(w * safe_float(row.get("avg_defensive")) for w, row in weighted_rows) / total_weight, 2),
            "avg_stability": round(sum(w * safe_float(row.get("avg_stability")) for w, row in weighted_rows) / total_weight, 2),
            "opportunity_ready_pct": round(sum(w * safe_float(row.get("opportunity_ready_pct")) for w, row in weighted_rows) / total_weight, 2),
            "defensive_ready_pct": round(sum(w * safe_float(row.get("defensive_ready_pct")) for w, row in weighted_rows) / total_weight, 2),
            "crowding_high_pct": round(sum(w * safe_float(row.get("crowding_high_pct")) for w, row in weighted_rows) / total_weight, 2),
            "aligned_pct": round(sum(w * safe_float(row.get("aligned_pct")) for w, row in weighted_rows) / total_weight, 2),
        }
    )
    return sanitize_for_json(base)


def build_market_breadth(timeframes_payload: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    base = _base_build_market_breadth(timeframes_payload)
    by_timeframe = base.get("by_timeframe", {})
    weighted_rows: List[Tuple[float, Dict[str, Any]]] = []
    for tf, rows in (timeframes_payload or {}).items():
        metrics = by_timeframe.setdefault(tf, {})
        n = len(rows or [])
        if n == 0:
            metrics.update(
                {
                    "avg_opportunity": 0.0,
                    "avg_defensive": 0.0,
                    "avg_stability": 0.0,
                    "breakout_ready_pct": 0.0,
                    "crowded_pct": 0.0,
                    "aligned_pct": 0.0,
                }
            )
            weighted_rows.append((float(CONSENSUS_TIMEFRAME_WEIGHTS.get(tf, 0.0)), metrics))
            continue
        avg_opportunity = float(np.mean([safe_float(r.get("opportunity_score")) for r in rows]))
        avg_defensive = float(np.mean([safe_float(r.get("defensive_score")) for r in rows]))
        avg_stability = float(np.mean([safe_float(r.get("stability_score")) for r in rows]))
        breakout_ready = sum(1 for r in rows if safe_float(r.get("timing_score")) >= 70.0)
        crowded = sum(1 for r in rows if safe_float(r.get("crowding_risk")) >= 72.0)
        aligned = sum(1 for r in rows if safe_float(r.get("factor_stack_score")) >= 70.0 and safe_float(r.get("hazard_score")) < 58.0)
        metrics.update(
            {
                "avg_opportunity": round(avg_opportunity, 2),
                "avg_defensive": round(avg_defensive, 2),
                "avg_stability": round(avg_stability, 2),
                "breakout_ready_pct": round(100.0 * breakout_ready / n, 2),
                "crowded_pct": round(100.0 * crowded / n, 2),
                "aligned_pct": round(100.0 * aligned / n, 2),
            }
        )
        weighted_rows.append((float(CONSENSUS_TIMEFRAME_WEIGHTS.get(tf, 0.0)), metrics))

    total_weight = sum(w for w, _ in weighted_rows) or 1.0
    regime = dict(base.get("regime", {}))
    overall_opportunity = round(sum(w * safe_float(row.get("avg_opportunity")) for w, row in weighted_rows) / total_weight, 2)
    overall_defensive = round(sum(w * safe_float(row.get("avg_defensive")) for w, row in weighted_rows) / total_weight, 2)
    overall_stability = round(sum(w * safe_float(row.get("avg_stability")) for w, row in weighted_rows) / total_weight, 2)
    overall_breakout = round(sum(w * safe_float(row.get("breakout_ready_pct")) for w, row in weighted_rows) / total_weight, 2)
    overall_crowded = round(sum(w * safe_float(row.get("crowded_pct")) for w, row in weighted_rows) / total_weight, 2)
    overall_aligned = round(sum(w * safe_float(row.get("aligned_pct")) for w, row in weighted_rows) / total_weight, 2)

    if safe_float(regime.get("bearish_pct")) >= 44.0 or safe_float(regime.get("avg_hazard")) >= 68.0:
        mode = "defensive"
        playbook = "önce sermaye koruma; sadece yüksek resilience ve düşük hazard liderlerini izole et"
    elif safe_float(regime.get("bullish_pct")) >= 44.0 and safe_float(regime.get("avg_signal")) >= 8.0 and overall_opportunity >= 58.0:
        mode = "trend"
        playbook = "trend devamı ve breakout-retest kurulumları öncelikli"
    elif overall_breakout >= 18.0 or abs(safe_float(regime.get("bullish_pct")) - safe_float(regime.get("bearish_pct"))) <= 8.0:
        mode = "rotation"
        playbook = "yaygın trend yerine upgrade ve seçici breakout avı daha verimli"
    else:
        mode = "balanced"
        playbook = "karma rejim; quality ve timing birlikte teyit vermeden agresifleşme"
    regime.update(
        {
            "mode": mode,
            "playbook": playbook,
            "avg_opportunity": overall_opportunity,
            "avg_defensive": overall_defensive,
            "avg_stability": overall_stability,
            "breakout_ready_pct": overall_breakout,
            "crowded_pct": overall_crowded,
            "aligned_pct": overall_aligned,
        }
    )
    return sanitize_for_json({"by_timeframe": by_timeframe, "regime": regime})


def _enrich_consensus_rows(
    rows: List[Dict[str, Any]],
    previous_rows: Optional[List[Dict[str, Any]]] = None,
    market_regime: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    prev_lookup = {str(r.get("pair")): r for r in (previous_rows or []) if str(r.get("pair"))}
    mode = str((market_regime or {}).get("mode") or "balanced")
    out = [dict(r) for r in rows]
    for row in out:
        hazard_safe = clip(100.0 - safe_float(row.get("hazard_score")), 0.0, 100.0)
        q_prob = clip(safe_float(row.get("q_prob"), 50.0), 0.0, 100.0)
        resilience = clip(safe_float(row.get("resilience_score"), 50.0), 0.0, 100.0)
        quality = clip(safe_float(row.get("quality_score"), 50.0), 0.0, 100.0)
        stability = clip(
            0.24 * clip(safe_float(row.get("trend_quality"), 50.0), 0.0, 100.0)
            + 0.18 * q_prob
            + 0.18 * resilience
            + 0.12 * clip(safe_float(row.get("liquidity_score"), 50.0), 0.0, 100.0)
            + 0.12 * clip(safe_float(row.get("confidence"), 50.0), 0.0, 100.0)
            + 0.08 * clip(safe_float(row.get("alignment_pct"), 50.0), 0.0, 100.0)
            + 0.08 * hazard_safe,
            0.0,
            100.0,
        )
        defensive = clip(
            0.28 * resilience
            + 0.18 * hazard_safe
            + 0.14 * clip(safe_float(row.get("liquidity_score"), 50.0), 0.0, 100.0)
            + 0.12 * stability
            + 0.14 * quality
            + 0.14 * clip(safe_float(row.get("alignment_pct"), 50.0), 0.0, 100.0),
            0.0,
            100.0,
        )
        opportunity = clip(
            0.32 * clip(safe_float(row.get("consensus_score"), 50.0), 0.0, 100.0)
            + 0.14 * q_prob
            + 0.14 * resilience
            + 0.10 * quality
            + 0.10 * clip(safe_float(row.get("alignment_pct"), 50.0), 0.0, 100.0)
            + 0.10 * clip((safe_float(row.get("signal_score")) + 100.0) / 2.0, 0.0, 100.0)
            + 0.10 * hazard_safe,
            0.0,
            100.0,
        )
        if mode == "defensive":
            research_score = clip(0.42 * defensive + 0.22 * stability + 0.18 * quality + 0.18 * opportunity, 0.0, 100.0)
        elif mode == "trend":
            research_score = clip(0.42 * opportunity + 0.20 * quality + 0.20 * stability + 0.18 * defensive, 0.0, 100.0)
        else:
            research_score = clip(0.34 * opportunity + 0.24 * defensive + 0.22 * stability + 0.20 * quality, 0.0, 100.0)
        prev = prev_lookup.get(str(row.get("pair")) or "")
        prev_score = safe_float((prev or {}).get("research_score"), safe_float((prev or {}).get("consensus_score"), research_score))
        row.update(
            {
                "hazard_safe_score": round(hazard_safe, 2),
                "stability_score": round(stability, 2),
                "opportunity_score": round(opportunity, 2),
                "defensive_score": round(defensive, 2),
                "research_score": round(research_score, 2),
                "rank_score_delta": round(research_score - prev_score, 2),
            }
        )
    out.sort(
        key=lambda row: (
            -safe_float(row.get("research_score")),
            -safe_float(row.get("consensus_score")),
            -safe_float(row.get("alignment_pct")),
        )
    )
    previous_rank_map = {
        pair: idx + 1
        for idx, pair in enumerate([str(r.get("pair")) for r in (previous_rows or []) if str(r.get("pair"))])
    }
    for rank, row in enumerate(out, start=1):
        pair = str(row.get("pair") or "")
        prev_rank = previous_rank_map.get(pair)
        row["rank"] = rank
        row["prev_rank"] = prev_rank
        row["rank_delta"] = (prev_rank - rank) if prev_rank else None
        row["new_entry"] = bool(prev_rank is None and safe_float(row.get("research_score")) >= OPPORTUNITY_SIGNAL_CUT)
        row["setup_bucket"] = _setup_bucket(row)
        row["thesis_tags"] = _thesis_tags(row, is_consensus=True)
        row["alert_flags"] = _row_alerts(row)
    return sanitize_for_json(out)


def _pack_simple_row(row: Dict[str, Any], score_key: str = "research_score") -> Dict[str, Any]:
    return {
        "pair": row.get("pair"),
        "base_name": row.get("base_name"),
        "category": row.get("category") or row.get("consensus_label"),
        "score": round(safe_float(row.get(score_key)), 2),
        "delta": round(safe_float(row.get("rank_score_delta")), 2),
        "trade_url": row.get("trade_url", ""),
        "tags": row.get("thesis_tags", [])[:4],
    }


def _build_movers(payload: Dict[str, Any], previous: Dict[str, Any]) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    for tf, rows in (payload.get("timeframes") or {}).items():
        upgrades = sorted(
            [r for r in rows if safe_float(r.get("rank_score_delta")) > 0.0],
            key=lambda r: (-safe_float(r.get("rank_score_delta")), -safe_float(r.get("research_score"))),
        )[:6]
        breakdowns = sorted(
            [r for r in rows if safe_float(r.get("rank_score_delta")) < 0.0],
            key=lambda r: (safe_float(r.get("rank_score_delta")), -safe_float(r.get("hazard_score"))),
        )[:6]
        entrants = sorted(
            [r for r in rows if safe_bool(r.get("new_entry"), False)],
            key=lambda r: (-safe_float(r.get("research_score")), -safe_float(r.get("opportunity_score"))),
        )[:6]
        alerts = sorted(
            [r for r in rows if r.get("alert_flags")],
            key=lambda r: (-safe_float(r.get("research_score")), -safe_float(r.get("rank_score_delta")), safe_float(r.get("hazard_score"))),
        )[:8]
        data[tf] = {
            "upgrades": [_pack_simple_row(r, "research_score") for r in upgrades],
            "breakdowns": [_pack_simple_row(r, "research_score") for r in breakdowns],
            "entrants": [_pack_simple_row(r, "research_score") for r in entrants],
            "alerts": [
                {
                    **_pack_simple_row(r, "research_score"),
                    "flags": r.get("alert_flags", []),
                    "note": r.get("note", ""),
                }
                for r in alerts
            ],
        }
    consensus_rows = payload.get("consensus", []) or []
    data["consensus"] = {
        "leaders": [_pack_simple_row(r, "research_score") for r in consensus_rows[:8]],
        "upgrades": [_pack_simple_row(r, "research_score") for r in sorted(consensus_rows, key=lambda r: (-safe_float(r.get("rank_score_delta")), -safe_float(r.get("research_score"))))[:8]],
    }
    return sanitize_for_json(data)


def _build_alert_feed(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    alerts: List[Dict[str, Any]] = []
    for tf, rows in (payload.get("timeframes") or {}).items():
        for row in rows:
            flags = list(row.get("alert_flags", []) or [])
            if not flags:
                continue
            severity = 0
            if safe_float(row.get("hazard_score")) >= 80.0 or "hazard çok yüksek" in flags:
                severity = 95
                label = "Risk"
            elif "breakout ateşleniyor" in flags or "factor stack hizalı" in flags:
                severity = 82
                label = "Fırsat"
            elif "defansif lider" in flags:
                severity = 78
                label = "Defansif"
            else:
                severity = 70
                label = "İzle"
            alerts.append(
                {
                    "pair": row.get("pair"),
                    "timeframe": tf,
                    "label": label,
                    "severity": severity,
                    "score": round(safe_float(row.get("research_score")), 2),
                    "delta": round(safe_float(row.get("rank_score_delta")), 2),
                    "trade_url": row.get("trade_url", ""),
                    "flags": flags,
                    "note": row.get("note", ""),
                }
            )
    alerts = sorted(alerts, key=lambda item: (-safe_float(item.get("severity")), -safe_float(item.get("score")), -safe_float(item.get("delta"))))
    return sanitize_for_json(alerts[:TOP_ALERTS_LIMIT])


def _build_dashboard(payload: Dict[str, Any]) -> Dict[str, Any]:
    fb = payload.get("factor_breadth", {}) or {}
    overall = dict((fb.get("overall") or {}))
    regime = payload.get("market_regime", {}) or {}
    overview = {
        "avg_opportunity": round(safe_float(overall.get("avg_opportunity"), safe_float(regime.get("avg_opportunity"), 0.0)), 2),
        "avg_defensive": round(safe_float(overall.get("avg_defensive"), safe_float(regime.get("avg_defensive"), 0.0)), 2),
        "avg_stability": round(safe_float(overall.get("avg_stability"), safe_float(regime.get("avg_stability"), 0.0)), 2),
        "aligned_pct": round(safe_float(overall.get("aligned_pct"), safe_float(regime.get("aligned_pct"), 0.0)), 2),
        "opportunity_ready_pct": round(safe_float(overall.get("opportunity_ready_pct"), 0.0), 2),
        "defensive_ready_pct": round(safe_float(overall.get("defensive_ready_pct"), 0.0), 2),
        "crowding_high_pct": round(safe_float(overall.get("crowding_high_pct"), safe_float(regime.get("crowded_pct"), 0.0)), 2),
    }
    return sanitize_for_json(
        {
            "overview": overview,
            "current_playbook": regime.get("playbook", ""),
            "top_consensus": [_pack_simple_row(r, "research_score") for r in (payload.get("consensus") or [])[:8]],
        }
    )


def _update_scan_history(payload: Dict[str, Any], previous: Dict[str, Any]) -> None:
    history = list(previous.get("scan_history") or [])
    status = str(payload.get("status") or "")
    if status not in FINAL_SCAN_STATUSES:
        payload["scan_history"] = history[-SCAN_HISTORY_LIMIT:]
        payload["scan_counter"] = int(previous.get("scan_counter", 0))
        return

    next_id = int(previous.get("scan_counter", 0)) + 1
    overview = (payload.get("dashboard") or {}).get("overview", {})
    regime = payload.get("market_regime", {}) or {}
    snapshot = {
        "scan_id": next_id,
        "last_scan": payload.get("last_scan"),
        "status": payload.get("status"),
        "regime": regime.get("label"),
        "mode": regime.get("mode"),
        "bullish_pct": round(safe_float(regime.get("bullish_pct")), 2),
        "bearish_pct": round(safe_float(regime.get("bearish_pct")), 2),
        "avg_opportunity": round(safe_float(overview.get("avg_opportunity")), 2),
        "avg_defensive": round(safe_float(overview.get("avg_defensive")), 2),
        "avg_stability": round(safe_float(overview.get("avg_stability")), 2),
        "alerts_count": len(payload.get("alerts", [])),
        "universe_size": int(payload.get("universe_size", 0)),
    }
    if not history or history[-1].get("last_scan") != snapshot.get("last_scan"):
        history.append(snapshot)
    payload["scan_history"] = history[-SCAN_HISTORY_LIMIT:]
    payload["scan_counter"] = next_id


def refresh_derived_views(payload: Dict[str, Any]) -> Dict[str, Any]:
    previous = STATE.read()
    previous_timeframes = previous.get("timeframes", {}) or {}
    enriched_timeframes: Dict[str, List[Dict[str, Any]]] = {}
    for tf_name, rows in (payload.get("timeframes") or {}).items():
        enriched_timeframes[tf_name] = _enrich_timeframe_rows(rows or [], tf_name, previous_timeframes.get(tf_name, []))
    payload["timeframes"] = enriched_timeframes
    payload = _base_refresh_derived_views(payload)
    payload["consensus"] = _enrich_consensus_rows(payload.get("consensus", []), previous.get("consensus", []), payload.get("market_regime", {}))
    payload["consensus_top"] = (payload.get("consensus") or [])[:CONSENSUS_TOP_N]
    payload["movers"] = _build_movers(payload, previous)
    payload["alerts"] = _build_alert_feed(payload)
    payload["dashboard"] = _build_dashboard(payload)
    _update_scan_history(payload, previous)
    return sanitize_for_json(payload)


def _compact_consensus_row(row: Dict[str, Any]) -> Dict[str, Any]:
    timeframe_rows = row.get("timeframe_rows") or {}
    available_timeframes = [tf for tf, tf_row in (timeframe_rows or {}).items() if tf_row]
    return sanitize_for_json(
        {
            "pair": row.get("pair"),
            "base": row.get("base"),
            "base_name": row.get("base_name"),
            "trade_url": row.get("trade_url", ""),
            "consensus_label": row.get("consensus_label"),
            "research_score": round(safe_float(row.get("research_score"), safe_float(row.get("consensus_score"), 0.0)), 2),
            "consensus_score": round(safe_float(row.get("consensus_score")), 2),
            "bear_pressure": round(safe_float(row.get("bear_pressure")), 2),
            "bias": round(safe_float(row.get("bias")), 3),
            "alignment_pct": round(safe_float(row.get("alignment_pct")), 2),
            "coverage_pct": round(safe_float(row.get("coverage_pct")), 2),
            "timeframes_count": int(safe_float(row.get("timeframes_count"), 0)),
            "available_timeframes": available_timeframes,
            "anchor_timeframe": row.get("anchor_timeframe"),
            "anchor_category": row.get("anchor_category"),
            "anchor_note": row.get("anchor_note"),
            "playbook_brief": row.get("playbook_brief"),
            "signal_score": round(safe_float(row.get("signal_score")), 2),
            "confidence": round(safe_float(row.get("confidence")), 2),
            "hazard_score": round(safe_float(row.get("hazard_score")), 2),
            "breakout_score": round(safe_float(row.get("breakout_score")), 2),
            "bottom_score": round(safe_float(row.get("bottom_score")), 2),
            "liquidity_score": round(safe_float(row.get("liquidity_score")), 2),
            "trend_quality": round(safe_float(row.get("trend_quality")), 2),
            "q_prob": round(safe_float(row.get("q_prob"), 50.0), 2),
            "resilience_score": round(safe_float(row.get("resilience_score"), 50.0), 2),
            "quality_score": round(safe_float(row.get("quality_score"), 50.0), 2),
            "hazard_safe_score": round(safe_float(row.get("hazard_safe_score")), 2),
            "stability_score": round(safe_float(row.get("stability_score")), 2),
            "opportunity_score": round(safe_float(row.get("opportunity_score")), 2),
            "defensive_score": round(safe_float(row.get("defensive_score")), 2),
            "rank_score_delta": round(safe_float(row.get("rank_score_delta")), 2),
            "rank": int(safe_float(row.get("rank"), 0)) if row.get("rank") is not None else None,
            "prev_rank": int(safe_float(row.get("prev_rank"), 0)) if row.get("prev_rank") is not None else None,
            "rank_delta": int(safe_float(row.get("rank_delta"), 0)) if row.get("rank_delta") is not None else None,
            "new_entry": safe_bool(row.get("new_entry"), False),
            "setup_bucket": row.get("setup_bucket"),
            "categories": row.get("categories", {}),
            "thesis_tags": list(row.get("thesis_tags", []) or [])[:6],
            "alert_flags": list(row.get("alert_flags", []) or [])[:6],
        }
    )


def build_summary_snapshot(payload: Dict[str, Any]) -> Dict[str, Any]:
    summary = {k: v for k, v in payload.items() if k not in {"timeframes", "consensus"}}
    raw_consensus = list(payload.get("consensus") or [])
    limit = int(SUMMARY_CONSENSUS_LIMIT or 0)
    consensus_rows = raw_consensus[:limit] if limit > 0 else raw_consensus
    summary["consensus"] = [_compact_consensus_row(row) for row in consensus_rows]
    summary["consensus_count"] = len(raw_consensus)
    summary["consensus_truncated"] = bool(limit > 0 and len(raw_consensus) > limit)
    summary["consensus_top"] = [_compact_consensus_row(row) for row in list(payload.get("consensus_top") or [])]
    alerts_limit = int(globals().get("SUMMARY_ALERTS_LIMIT", TOP_ALERTS_LIMIT) or TOP_ALERTS_LIMIT)
    if alerts_limit > 0:
        summary["alerts"] = list(summary.get("alerts") or [])[:alerts_limit]
    history_limit = int(globals().get("SUMMARY_HISTORY_LIMIT", SCAN_HISTORY_LIMIT) or SCAN_HISTORY_LIMIT)
    if history_limit > 0:
        summary["scan_history"] = list(summary.get("scan_history") or [])[-history_limit:]
    return sanitize_for_json(summary)


def build_health_snapshot(payload: Dict[str, Any]) -> Dict[str, Any]:
    data_age_sec = None
    last_success = payload.get("last_success_scan") or payload.get("last_scan")
    try:
        if last_success:
            data_age_sec = max(0.0, (pd.Timestamp.utcnow() - pd.to_datetime(last_success, utc=True)).total_seconds())
            data_age_sec = round(float(data_age_sec), 2)
    except Exception:
        data_age_sec = None

    timeframes = payload.get("timeframes") or {}
    return sanitize_for_json(
        {
            "status": payload.get("status"),
            "last_scan": payload.get("last_scan"),
            "last_success_scan": payload.get("last_success_scan"),
            "data_age_sec": data_age_sec,
            "error": payload.get("error"),
            "active_base_url": payload.get("active_base_url"),
            "universe_size": payload.get("universe_size"),
            "effective_universe_size": payload.get("effective_universe_size"),
            "timeframe_names": payload.get("timeframe_names", []),
            "timeframe_counts": {tf: len(rows or []) for tf, rows in timeframes.items()},
            "timeframe_errors": payload.get("timeframe_errors", {}),
            "stale_timeframes": payload.get("stale_timeframes", []),
            "warnings": payload.get("warnings", []),
            "market_regime": payload.get("market_regime", {}),
            "factor_breadth": ((payload.get("factor_breadth") or {}).get("overall", {}) if isinstance(payload.get("factor_breadth"), dict) else payload.get("factor_breadth", {})),
            "consensus_count": len(payload.get("consensus", [])),
            "scan_profile": payload.get("scan_profile"),
            "bootstrap_complete": payload.get("bootstrap_complete"),
            "base_probe_results": payload.get("base_probe_results", []),
            "summary_ready": bool(any(timeframes.values()) or payload.get("consensus")),
            "scan_progress": payload.get("scan_progress", {}),
            "current_job": payload.get("current_job"),
            "job_queue": payload.get("job_queue", []),
            "job_history": payload.get("job_history", []),
            "snapshot_restored": payload.get("snapshot_restored", False),
            "snapshot_restored_at": payload.get("snapshot_restored_at"),
            "snapshot_path": payload.get("snapshot_path", STATE_SNAPSHOT_PATH),
        }
    )


try:
    restore_state_from_snapshot()
except Exception:
    pass


@APP.get("/api/movers")
def api_movers() -> JSONResponse:
    return JSONResponse((STATE.read_summary() or {}).get("movers", {}))


@APP.get("/api/alerts")
def api_alerts(limit: int = Query(default=TOP_ALERTS_LIMIT, ge=0)) -> JSONResponse:
    rows = list((STATE.read_summary() or {}).get("alerts", []) or [])
    if limit:
        rows = rows[:limit]
    return JSONResponse({"rows": rows, "count": len(rows)})


@APP.get("/api/history")
def api_history(limit: int = Query(default=SCAN_HISTORY_LIMIT, ge=0)) -> JSONResponse:
    rows = list((STATE.read_summary() or {}).get("scan_history", []) or [])
    if limit:
        rows = rows[-limit:]
    return JSONResponse({"rows": rows, "count": len(rows)})



if __name__ == "__main__":
    uvicorn.run(APP, host="0.0.0.0", port=PORT, log_level="info", proxy_headers=True, forwarded_allow_ips="*")

# ASTROGATE_COLAB_PATCH_V670_ORIGINAL_SCANNER_6000
# DEFAULT_PAIR_SCAN_MODE=all and _auto_pair_cap guard target 6000.
