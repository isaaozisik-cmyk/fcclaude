"""AstroGate Adaptive Quant Terminal portal with Pearl Pro UI, resilient Pair Detail Center and LLM Bridge.

This wrapper keeps the original Gate.io scanner app intact and adds the v6
quant/intelligence terminal on top of it. The Colab build remains a single
notebook: all files are embedded into the first cell and extracted at runtime.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
import copy
import hmac
import json
import math
import os
import re
import secrets
import threading
import time
import traceback

from fastapi import Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

CONFIG_PATH = Path(os.environ.get("SCANNER_CONFIG_PATH", "scanner_config.json"))


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ensure_scanner_config() -> None:
    if CONFIG_PATH.exists():
        data = _load_json(CONFIG_PATH)
    else:
        example = Path(__file__).with_name("scanner_config.example.json")
        data = _load_json(example) if example.exists() else {}
    defaults = {
        "COLAB_TEST_MODE": True,
        "COLAB_REQUIRE_PUBLIC_TOKEN": True,
        "COLAB_ALLOW_LIVE_TRADING": False,
        "COLAB_FORCE_EXECUTION_MODE": "paper",
        "COLAB_ENABLE_MOCK_LLM": True,
        "PREFERRED_GATE_API_BASE": "https://api.gateio.ws/api/v4",
        "API_BASE_CANDIDATES": ["https://api.gateio.ws/api/v4", "https://api.gateeu.com/api/v4", "https://api.gate.us/api/v4"],
        "ENABLE_FALLBACK_BASES": True,
        "MAX_PAIRS": 6000,
        "DEFAULT_PAIR_SCAN_MODE": "all",
        "DEFAULT_PAIR_SCAN_LIMIT": 6000,
        "PAIR_SCAN_LIMIT_MAX": 6000,
        "MIN_QUOTE_VOLUME_USDT": 0.0,
        "MIN_BASE_CANDLES": 160,
        "SCAN_INTERVAL_SECONDS": 300,
        "REQUEST_TIMEOUT": 15,
        "MAX_WORKERS": 10,
        "PORT": 8000,
        "TIMEFRAME_LIMITS": {"5m": ["5m", 180], "15m": ["15m", 180], "1h": ["1h", 240], "4h": ["4h", 240], "1d": ["1d", 240]},
        "ENABLE_ORDERBOOK_ANALYSIS": True,
        "BOOTSTRAP_SKIP_ORDERBOOK": True,
        "BOOTSTRAP_MAX_PAIRS": 6000,
        "ASTROGATE_DEFAULT_RISK_PROFILE": "conservative",
        "ASTROGATE_DEFAULT_MIN_SCORE": 68.0,
        "ASTROGATE_DEFAULT_MAX_HAZARD": 62.0,
        "ASTROGATE_DEFAULT_MIN_LIQUIDITY": 30.0,
        "ASTROGATE_PORTAL_LIST_LIMIT": 36,
        "ASTROGATE_QUANT_V6_MAX_PAIRS": 6000,
        "ASTROGATE_QUANT_V6_DEEP_LIMIT": 0,
        "ASTROGATE_QUANT_V6_MIN_QUOTE_VOLUME": 0.0,
        "ASTROGATE_QUANT_V6_EXCHANGE": "okx",
        "ASTROGATE_QUANT_V6_QUOTE_ASSETS": "USDT",
        "ASTROGATE_NPI_LIVE_DERIVATIVES": True,
        "ASTROGATE_NPI_DEEP_LIMIT": 18,
        "ASTROGATE_NPI_CACHE_TTL": 180,
        "ASTROGATE_NPI_PERIOD": "1h",
        "ASTROGATE_NPI_FUNDING_PERIOD": "8h",
        "ASTROGATE_NPI_OI_DELTA_PERIOD": "1h",
        "ASTROGATE_NPI_LONG_SHORT_CONTRARIAN": True,
        "ASTROGATE_FULL_MARKET_TARGET_PAIRS": 6000,
        "ASTROGATE_FORCE_FULL_MARKET_SCAN": True,
        "ASTROGATE_DECISION_ENGINE_VERSION": "v6.8.0-resilient-fullmarket-census",
        "ASTROGATE_FULLMARKET_FAST_MODE": True,
        "ASTROGATE_FULLMARKET_CANDLE_ENRICH_LIMIT": 0,
        "ASTROGATE_FULLMARKET_CANDIDATE_BUILD_LIMIT": 240,
        "ASTROGATE_FULLMARKET_INTERVAL_COUNT": 1,
    }
    for key, value in defaults.items():
        data.setdefault(key, value)
    env_token = os.environ.get("COLAB_API_TOKEN", "").strip()
    file_token = str(data.get("COLAB_API_TOKEN") or "").strip()
    token = env_token or file_token
    generated_token = False
    if not token and bool(data.get("COLAB_TEST_MODE", True)):
        token = secrets.token_urlsafe(24)
        generated_token = True
    if token:
        os.environ["COLAB_API_TOKEN"] = token
        # Public GitHub safety: a generated runtime token is kept in memory only.
        # The Colab config cell writes its own session token before portal startup.
        if env_token or file_token:
            data["COLAB_API_TOKEN"] = token
        elif generated_token:
            data["COLAB_API_TOKEN"] = ""
    CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.environ["SCANNER_CONFIG_PATH"] = str(CONFIG_PATH)


ensure_scanner_config()

import gate_scanner_app as gate  # noqa: E402
import astrogate_quant_v6 as qv6  # noqa: E402

APP = gate.APP
PORT = int(getattr(gate, "PORT", 8000))
_CACHE: Dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()

def safe_float(value: Any, default: float = 0.0) -> float:
    return qv6.safe_float(value, default)


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return qv6.clamp(value, low, high)


def get_cached(key: str, ttl_sec: int, builder) -> Any:
    now = time.time()
    with _CACHE_LOCK:
        if key in _CACHE:
            ts, payload = _CACHE[key]
            if now - ts <= ttl_sec:
                return copy.deepcopy(payload)
    payload = builder()
    with _CACHE_LOCK:
        _CACHE[key] = (now, copy.deepcopy(payload))
    return payload


def scanner_summary() -> Dict[str, Any]:
    try:
        return gate.STATE.read_summary() or {}
    except Exception:
        return {}


def scanner_health() -> Dict[str, Any]:
    try:
        return gate.STATE.read_health() or {}
    except Exception:
        return {}


def _data_age_sec(health: Dict[str, Any]) -> Optional[float]:
    value = health.get("data_age_sec")
    if value is not None:
        try:
            return float(value)
        except Exception:
            pass
    last = health.get("last_success_scan") or health.get("last_scan")
    if not last:
        return None
    try:
        dt = datetime.fromisoformat(str(last).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds())
    except Exception:
        return None


def technical_regime(summary: Dict[str, Any], health: Dict[str, Any]) -> Dict[str, Any]:
    regime = qv6.market_regime_from_context(summary, health)
    regime["ready"] = bool(health.get("summary_ready") or summary.get("consensus"))
    regime["consensus_count"] = int(safe_float(summary.get("consensus_count"), len(summary.get("consensus") or [])))
    regime["data_age_sec"] = _data_age_sec(health)
    regime["stale"] = bool(regime["data_age_sec"] is not None and regime["data_age_sec"] > int(getattr(gate, "COLAB_MAX_PUBLIC_DATA_AGE_SEC", 900)))
    return regime


def build_fusion(technical: Dict[str, Any], quant: Dict[str, Any]) -> Dict[str, Any]:
    """Composite decision focused on scanner, quant and risk-engine evidence."""
    qreg = quant.get("regime") or {}
    tech_bias = safe_float(technical.get("bias_score"), 50.0)
    q_bias = safe_float(qreg.get("bias_score"), tech_bias)
    fused_score = clamp(0.58 * q_bias + 0.42 * tech_bias)
    risk_score = clamp(0.62 * safe_float(qreg.get("risk_score"), 50.0) + 0.38 * safe_float(technical.get("risk_score"), 50.0))
    ready_count = len(((quant.get("candidates") or {}).get("ready") or []))
    watch_count = len(((quant.get("candidates") or {}).get("watch") or []))
    risk_count = len(((quant.get("candidates") or {}).get("risk") or []))
    avoid_count = len(((quant.get("candidates") or {}).get("avoid") or []))
    if risk_score >= 76:
        action = "RİSKTEN KAÇ"
        posture = "Risk ve likidite baskısı yüksek. Yeni işlem yerine koruma, azaltma ve teyit bekleme modu."
    elif ready_count > 0 and fused_score >= 60 and risk_score <= 68:
        action = "SEÇİCİ AL/SHORT ADAYI"
        posture = "Sadece likidite kapısını, MTF konfluansını ve playbook teyidini geçen adaylar paper/test planına alınabilir."
    elif watch_count > 0 or fused_score >= 54:
        action = "TEYİT / İZLE"
        posture = "Kurulum var; giriş için retest, hacim, order-flow ve modal detay teyidi beklenmeli."
    else:
        action = "NÖTR / VERİ BEKLE"
        posture = "Scanner ilk taramayı veya daha güçlü piyasa kanıtını bekliyor."
    conflicts = []
    if abs(tech_bias - q_bias) > 18:
        conflicts.append("Teknik rejim ile quant rejim skoru ayrışıyor")
    if risk_score > 70 and ready_count > 0:
        conflicts.append("Hazır aday var ancak genel risk skoru yüksek")
    if avoid_count > max(ready_count + watch_count, 1):
        conflicts.append("Uzak dur listesi fırsat listesinden daha kalabalık")
    if risk_count > 0 and fused_score > 62:
        conflicts.append("Pozitif skor var ama risk azalt kategorisi aktif")
    return {
        "action": action,
        "posture": posture,
        "fused_score": round(fused_score, 2),
        "risk_score": round(risk_score, 2),
        "ready_count": ready_count,
        "watch_count": watch_count,
        "risk_count": risk_count,
        "avoid_count": avoid_count,
        "conflicts": conflicts[:5],
    }


def _portal_config_value(key: str, default: Any = None) -> Any:
    env = os.environ.get(key)
    if env not in (None, ""):
        return env
    return _load_json(CONFIG_PATH).get(key, default)


def _default_risk_profile() -> str:
    value = str(_portal_config_value("ASTROGATE_DEFAULT_RISK_PROFILE", "conservative") or "conservative").strip().lower()
    return value if value in {"conservative", "balanced", "aggressive"} else "conservative"


def _json_safe_payload(value: Any) -> Any:
    """Convert payloads to strict JSON-safe structures for Starlette JSONResponse.

    Pair detail analysis can include pandas/numpy values from direct market scans.
    A single NaN/inf otherwise becomes an HTTP 500 in JSONResponse. This helper
    prevents that and keeps the Pair Detail Center usable even when a specific
    exchange endpoint returns partial data.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        return value.isoformat()
    # numpy scalars / pandas scalar values
    if hasattr(value, "item") and not isinstance(value, (dict, list, tuple, set)):
        try:
            return _json_safe_payload(value.item())
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _json_safe_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe_payload(v) for v in value]
    return str(value)


def _pair_quote_from_symbol(pair: str, fallback: str = "USDT") -> str:
    raw = str(pair or "").upper().replace("-", "_").replace("/", "_").strip()
    if "_" in raw:
        q = raw.rsplit("_", 1)[-1]
        if q:
            return q
    fb = str(fallback or "USDT").upper().strip()
    return fb or "USDT"


def _iter_cached_candidates() -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    try:
        payload = (qv6.get_cached_direct_scan() or {}).get("payload") or {}
        candidates = payload.get("candidates") or {}
        if isinstance(candidates, dict):
            for bucket_items in candidates.values():
                if isinstance(bucket_items, list):
                    rows.extend([x for x in bucket_items if isinstance(x, dict)])
        for key in ("top_candidates", "watchlist", "selected_candidates"):
            items = payload.get(key) or []
            if isinstance(items, list):
                rows.extend([x for x in items if isinstance(x, dict)])
        optimizer = payload.get("portfolio_optimizer") or {}
        for key in ("selected", "candidates"):
            items = optimizer.get(key) or []
            if isinstance(items, list):
                rows.extend([x for x in items if isinstance(x, dict)])
    except Exception:
        pass
    # de-duplicate by pair while preserving order
    out: list[Dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        p = str(row.get("pair") or row.get("currency_pair") or "").upper().replace("-", "_").replace("/", "_")
        if not p or p in seen:
            continue
        seen.add(p)
        out.append(row)
    return out


def _cached_candidate_for_pair(pair: str) -> Optional[Dict[str, Any]]:
    clean = str(pair or "").upper().replace("-", "_").replace("/", "_")
    compact = re.sub(r"[^A-Z0-9]", "", clean)
    for row in _iter_cached_candidates():
        rp = str(row.get("pair") or row.get("currency_pair") or "").upper().replace("-", "_").replace("/", "_")
        if rp == clean or re.sub(r"[^A-Z0-9]", "", rp) == compact:
            return copy.deepcopy(row)
    return None


def _infer_pair_context(pair: str, exchange: Any = "", quote_asset: Any = "") -> tuple[str, str, str]:
    requested_exchange = qv6.normalize_direct_exchange(exchange or _portal_config_value("ASTROGATE_QUANT_V6_EXCHANGE", "gateio"))
    requested_quote = str(quote_asset or "").upper().strip()
    cached = _cached_candidate_for_pair(pair)
    if cached:
        requested_exchange = qv6.normalize_direct_exchange(cached.get("exchange") or requested_exchange)
        requested_quote = str(cached.get("quote_asset") or requested_quote or "").upper().strip()
    quote = _pair_quote_from_symbol(pair, requested_quote or ("TRY" if requested_exchange == "binance_tr" else "USDT"))
    # TRY pairs are Binance TR only in this notebook; Gate/OKX analysis is forced to USDT.
    if quote == "TRY":
        requested_exchange = "binance_tr"
    clean_pair = qv6.normalize_pair_symbol(pair, default_quote=quote, exchange=requested_exchange)
    if requested_exchange in {"gateio", "okx", "auto"} and clean_pair and not clean_pair.endswith("_USDT"):
        clean_pair = clean_pair.split("_")[0] + "_USDT"
        quote = "USDT"
    return requested_exchange, quote, clean_pair


def _minimal_pair_candidate(pair: str, exchange_id: str, quote: str, reason: str) -> Dict[str, Any]:
    return {
        "pair": pair,
        "exchange": exchange_id,
        "quote_asset": quote,
        "status": "VERİ BEKLE",
        "source_label": "pair-detail-resilient-fallback",
        "final_score": 0.0,
        "meta_rank_score": 0.0,
        "trade_url": qv6.default_trade_url(pair, exchange_id),
        "playbook": {"key": "pair_detail_fallback", "name": "Pair Detail Fallback", "side": "watch_only"},
        "metrics": {
            "mtf_harmony_score": 0.0,
            "mtf_confluence_count": 0,
            "mtf_required_count": 3,
            "mtf_long_score": 0.0,
            "mtf_short_score": 0.0,
            "value_area_breakout_score": 0.0,
            "volume_profile_poc_distance_pct_v64": 0.0,
            "cumulative_delta_score": 0.0,
            "enhanced_spoofing_score": 0.0,
            "hmm_regime_label": "DATA_WAIT",
            "hmm_crash_prob": 0.0,
            "gnn_message_passing_score": 0.0,
            "wyckoff_ai_label": "data_wait",
            "wyckoff_ai_confidence": 0.0,
            "hazard_score": 100.0,
            "spring_strength": 0.0,
            "sos_strength": 0.0,
            "utad_strength": 0.0,
            "sow_strength": 0.0,
            "current_wyckoff_phase": "Data Wait",
        },
        "trade_plan": {
            "side": "watch_only",
            "entry_price_low": None,
            "entry_price_high": None,
            "stop_price": None,
            "stop_pct": None,
            "target_1_price": None,
            "target_2_price": None,
            "target_3_price": None,
            "target_1_pct": None,
            "target_2_pct": None,
            "target_3_pct": None,
            "risk_reward_1": 0.0,
            "unit_pct": 0.0,
            "risk_per_trade_pct": 0.0,
            "confirmations": ["Pair Detail Center canlı veri alamadı; Direct Scan cache veya endpoint durumu kontrol edilmeli."],
            "invalidation": "Veri akışı doğrulanana kadar işlem planı üretme.",
        },
        "confidence": {"posterior_pct": 0.0, "model_uncertainty": "high", "confidence_interval": [0, 0]},
        "expectancy": {"profit_factor": 0.0, "expectancy_r": 0.0},
        "liquidity_gate": {"liquidity_score": 0.0, "passed": False},
        "explainability": {"positive": [], "negative": [{"label": "Data", "value": 100.0, "note": reason[:180]}]},
        "no_trade_reasons": [reason],
    }


def _pair_analysis_fallback_payload(pair: str, exchange_id: str, quote: str, reason: str, trace_tail: str = "") -> Dict[str, Any]:
    cached = _cached_candidate_for_pair(pair)
    if cached:
        cached.setdefault("exchange", exchange_id)
        cached.setdefault("quote_asset", quote)
        cached.setdefault("no_trade_reasons", [])
        cached["data_mode"] = "cached_direct_scan_fallback"
        candidate = cached
    else:
        candidate = _minimal_pair_candidate(pair, exchange_id, quote, reason)
    return {
        "ok": False,
        "data_mode": candidate.get("data_mode", "resilient_fallback"),
        "version": getattr(qv6, "VERSION", "v6"),
        "exchange": exchange_id,
        "quote_asset": quote,
        "pair": pair,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "api_base": "fallback",
        "error": reason,
        "trace_tail": trace_tail[-1800:],
        "candidate": candidate,
        "row": {},
        "timeframe_harmony": {"details": []},
        "chart": [],
        "paper_only": True,
    }


def build_portal_summary(
    risk_profile: Optional[str] = None,
    min_score: Optional[float] = None,
    max_hazard: Optional[float] = None,
    min_liquidity: Optional[float] = None,
) -> Dict[str, Any]:
    profile = risk_profile or _default_risk_profile()
    summary = scanner_summary()
    health = scanner_health()
    quant = qv6.build_quant_terminal(
        summary=summary,
        health=health,
        risk_profile=profile,
        min_score=min_score,
        max_hazard=max_hazard,
        min_liquidity=min_liquidity,
        limit=int(safe_float(_portal_config_value("ASTROGATE_PORTAL_LIST_LIMIT", 18), 18)),
    )
    direct = qv6.get_cached_direct_scan()
    if direct.get("payload"):
        quant["direct_scan_cache"] = {
            "last_scan_at": direct.get("last_scan_at"),
            "candidate_count": (direct.get("payload") or {}).get("all_candidates_count"),
            "source": (direct.get("payload") or {}).get("source"),
        }
    technical = technical_regime(summary, health)
    fusion = build_fusion(technical, quant)
    return {
        "ok": True,
        "portal": "AstroGate Adaptive Quant Terminal",
        "version": qv6.VERSION,
        "generated_at": qv6.utc_now_iso(),
        "fusion": fusion,
        "technical": technical,
        "scanner": {
            "summary_ready": bool(health.get("summary_ready") or summary.get("consensus")),
            "health": health,
            "consensus_count": summary.get("consensus_count", len(summary.get("consensus") or [])),
            "alerts": list(summary.get("alerts") or [])[:12],
        },
        "strategy": {
            "profile": quant.get("settings"),
            "top_setups": quant.get("top_candidates") or [],
            "playbooks": quant.get("playbooks"),
            "wyckoff_intelligence": quant.get("wyckoff_intelligence"),
            "risk_engine": quant.get("risk_engine"),
        },
        "quant_v6": quant,
        "safety": {
            "paper_mode_default": True,
            "live_order_locked": bool(getattr(gate, "COLAB_TEST_MODE", True) and not getattr(gate, "COLAB_ALLOW_LIVE_TRADING", False)),
            "token_required": bool(getattr(gate, "COLAB_REQUIRE_PUBLIC_TOKEN", True)),
            "cloudflare_note": "Quick Tunnel linki geçicidir; Colab runtime kapanırsa link de kapanır.",
        },
    }


def _extract_colab_token(request: Request) -> str:
    auth_header = str(request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header.split(" ", 1)[1].strip()
    return str(request.headers.get("x-colab-api-token") or request.query_params.get("token") or request.cookies.get("colab_api_token") or "").strip()


def _direct_local_request(request: Request) -> bool:
    client_host = str(getattr(request.client, "host", "") or "").strip().lower()
    host_header = str(request.headers.get("host") or "").strip().lower()
    forwarded = bool(request.headers.get("x-forwarded-for") or request.headers.get("cf-connecting-ip"))
    local_client = client_host in {"127.0.0.1", "localhost", "::1"}
    local_host_header = host_header.startswith("127.0.0.1") or host_header.startswith("localhost")
    return bool(local_client and local_host_header and not forwarded)


def _portal_authorized(request: Request) -> bool:
    token = str(getattr(gate, "COLAB_API_TOKEN", "") or os.environ.get("COLAB_API_TOKEN", ""))
    if not token:
        return True
    if _direct_local_request(request):
        return True
    supplied = _extract_colab_token(request)
    return bool(supplied and hmac.compare_digest(supplied, token))


PORTAL_HTML = r"""
<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AstroGate Adaptive Quant Terminal v6.8.0 Resilient OKX Full Market</title>
<script defer src="https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js"></script>
<style>
:root{
  color-scheme:light;
  --bg:#f7f8fb;--bg2:#edf2f7;--panel:#ffffff;--panel2:#f8fafc;--panel3:#eef2f7;
  --text:#111827;--muted:#475569;--subtle:#64748b;--line:#d9e2ee;
  --accent:#0f766e;--accent2:#2563eb;--good:#15803d;--warn:#b45309;--bad:#be123c;--blue:#1d4ed8;
  --accent-ink:#ecfeff;--shadow:0 18px 34px rgba(15,23,42,.10);--soft:0 1px 0 rgba(255,255,255,.90) inset;
  --radius:18px;--radius-lg:24px;--sidebar:286px;
}
body[data-theme="pearl"]{color-scheme:light;--bg:#f7f8fb;--bg2:#edf2f7;--panel:#ffffff;--panel2:#f8fafc;--panel3:#eef2f7;--text:#111827;--muted:#475569;--subtle:#64748b;--line:#d9e2ee;--accent:#0f766e;--accent2:#2563eb;--good:#15803d;--warn:#b45309;--bad:#be123c;--blue:#1d4ed8;--accent-ink:#ecfeff;--shadow:0 18px 34px rgba(15,23,42,.10);--soft:0 1px 0 rgba(255,255,255,.90) inset}
body[data-theme="executive"]{color-scheme:dark;--bg:#08111f;--bg2:#0d1b2f;--panel:#101b2d;--panel2:#142238;--panel3:#1b2e49;--text:#eef5ff;--muted:#adc0d6;--subtle:#8296ad;--line:#263954;--accent:#38bdf8;--accent2:#2dd4bf;--good:#34d399;--warn:#fbbf24;--bad:#fb7185;--blue:#60a5fa;--accent-ink:#02131f;--shadow:0 22px 52px rgba(1,7,18,.38);--soft:0 1px 0 rgba(255,255,255,.05) inset}
body[data-theme="arctic"]{color-scheme:light;--bg:#f2fbfb;--bg2:#e6f4f2;--panel:#ffffff;--panel2:#f5fbfa;--panel3:#e7f1ef;--text:#10201f;--muted:#486160;--subtle:#6b7f7d;--line:#cfe3df;--accent:#0d9488;--accent2:#0891b2;--good:#16a34a;--warn:#ca8a04;--bad:#dc2626;--blue:#0284c7;--accent-ink:#ecfeff;--shadow:0 18px 34px rgba(15,118,110,.10);--soft:0 1px 0 rgba(255,255,255,.95) inset}
body[data-theme="sandstone"]{color-scheme:light;--bg:#faf7f0;--bg2:#f2eadf;--panel:#fffdf8;--panel2:#f8f1e7;--panel3:#eadfce;--text:#241a12;--muted:#6f5a45;--subtle:#92785f;--line:#e2d2be;--accent:#b45309;--accent2:#0f766e;--good:#15803d;--warn:#d97706;--bad:#b91c1c;--blue:#1d4ed8;--accent-ink:#fff7ed;--shadow:0 18px 36px rgba(120,72,20,.13);--soft:0 1px 0 rgba(255,255,255,.95) inset}
body[data-theme="carbon"]{color-scheme:dark;--bg:#0a0d12;--bg2:#101820;--panel:#141a22;--panel2:#1b2430;--panel3:#253244;--text:#f3f7fb;--muted:#a7b3c1;--subtle:#7f8b99;--line:#314052;--accent:#22d3ee;--accent2:#818cf8;--good:#4ade80;--warn:#facc15;--bad:#fb7185;--blue:#93c5fd;--accent-ink:#03171d;--shadow:0 22px 54px rgba(0,0,0,.35);--soft:0 1px 0 rgba(255,255,255,.05) inset}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;min-height:100vh;background:linear-gradient(135deg,var(--bg),var(--bg2));color:var(--text);font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;font-size:14px;line-height:1.45}.app-shell{display:grid;grid-template-columns:var(--sidebar) minmax(0,1fr);min-height:100vh}.sidebar{position:sticky;top:0;height:100vh;padding:22px 18px;border-right:1px solid var(--line);background:color-mix(in srgb,var(--panel) 88%,transparent);backdrop-filter:blur(18px);overflow:auto}.side-brand{display:flex;align-items:center;gap:12px;margin-bottom:22px}.orb{width:42px;height:42px;border-radius:14px;background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 12px 30px color-mix(in srgb,var(--accent) 30%,transparent)}.side-title{font-size:16px;font-weight:900;letter-spacing:-.2px}.side-sub{color:var(--muted);font-size:12px}.nav{display:grid;gap:6px;margin:16px 0}.nav a{display:flex;align-items:center;gap:10px;color:var(--muted);text-decoration:none;padding:10px 11px;border:1px solid transparent;border-radius:13px;font-weight:750}.nav a:hover{color:var(--text);background:var(--panel2);border-color:var(--line)}.side-card{border:1px solid var(--line);border-radius:18px;padding:13px;background:var(--panel2);box-shadow:var(--soft);margin-top:14px}.main-area{min-width:0}.topbar{position:sticky;top:0;z-index:30;display:flex;align-items:center;justify-content:space-between;gap:14px;padding:14px 24px;border-bottom:1px solid var(--line);background:color-mix(in srgb,var(--bg) 84%,transparent);backdrop-filter:blur(18px)}body[data-theme="pearl"] .topbar{background:rgba(246,248,251,.86)}.page{max-width:1500px;margin:0 auto;padding:24px}.actions{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end}.btn{appearance:none;border:1px solid var(--line);background:var(--panel2);color:var(--text);padding:10px 12px;border-radius:13px;text-decoration:none;cursor:pointer;font-weight:850;box-shadow:var(--soft);transition:transform .12s ease,border-color .12s ease,background .12s ease}.btn:hover{transform:translateY(-1px);border-color:color-mix(in srgb,var(--accent) 45%,var(--line))}.btn.primary{background:linear-gradient(135deg,var(--accent),var(--accent2));border-color:transparent;color:var(--accent-ink)}.btn.warn{color:var(--warn);border-color:color-mix(in srgb,var(--warn) 45%,var(--line))}.btn.danger{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 44%,var(--line))}.grid{display:grid;gap:16px}.hero{grid-template-columns:1.35fr .85fr}.cards4{grid-template-columns:repeat(4,minmax(0,1fr))}.main{grid-template-columns:minmax(0,1.15fr) minmax(360px,.85fr)}.tri{grid-template-columns:repeat(3,minmax(0,1fr))}.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius-lg);padding:18px;box-shadow:var(--shadow);position:relative;overflow:hidden}.card.soft{background:var(--panel2);box-shadow:none}.hero-card{min-height:280px;display:flex;flex-direction:column;justify-content:space-between;background:linear-gradient(135deg,color-mix(in srgb,var(--panel) 92%,var(--accent) 8%),var(--panel))}.hero-title{font-size:clamp(38px,5.3vw,74px);line-height:.94;margin:10px 0 14px;letter-spacing:-2.6px}.lead{color:var(--muted);font-size:16px;max-width:900px}.eyebrow{text-transform:uppercase;color:var(--accent);font-size:11px;letter-spacing:1.25px;font-weight:950}.section-title{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:12px}.section-title h2,.card h2{margin:4px 0 3px;letter-spacing:-.4px}.metric{font-size:32px;font-weight:950;letter-spacing:-1px}.metric.large{font-size:46px}.muted,.small{color:var(--muted)}.small{font-size:12.5px}.pill{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);border-radius:999px;padding:6px 9px;color:var(--muted);font-size:12px;font-weight:850;background:var(--panel2);white-space:nowrap}.pill.good{color:var(--good);border-color:color-mix(in srgb,var(--good) 42%,var(--line));background:color-mix(in srgb,var(--good) 10%,var(--panel2))}.pill.bad{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 42%,var(--line));background:color-mix(in srgb,var(--bad) 10%,var(--panel2))}.pill.warn{color:var(--warn);border-color:color-mix(in srgb,var(--warn) 42%,var(--line));background:color-mix(in srgb,var(--warn) 10%,var(--panel2))}.pill.blue{color:var(--blue);border-color:color-mix(in srgb,var(--blue) 42%,var(--line));background:color-mix(in srgb,var(--blue) 10%,var(--panel2))}.tagrow{display:flex;gap:7px;flex-wrap:wrap;margin-top:10px}.controls{display:grid;grid-template-columns:1.05fr 1.15fr 1.05fr repeat(5,.8fr);gap:10px;align-items:end}.control label{display:block;color:var(--muted);font-size:12px;margin-bottom:5px;font-weight:750}.control input,.control select,input.control{width:100%;background:var(--panel2);border:1px solid var(--line);color:var(--text);border-radius:13px;padding:10px 11px;outline:none}.control input:focus,.control select:focus,input.control:focus,.pair-search input:focus{border-color:var(--accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 18%,transparent)}.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.tab{border:1px solid var(--line);background:var(--panel2);color:var(--muted);border-radius:999px;padding:9px 13px;cursor:pointer;font-weight:950}.tab.active{color:var(--accent-ink);background:linear-gradient(135deg,var(--accent),var(--accent2));border-color:transparent}.candidate{border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:20px;padding:15px;margin-bottom:12px;background:var(--panel2);box-shadow:var(--soft)}.candidate:hover{border-color:color-mix(in srgb,var(--accent) 40%,var(--line))}.rowhead{display:flex;align-items:flex-start;justify-content:space-between;gap:12px}.pair{font-size:20px;font-weight:950}.score{font-size:28px;font-weight:950;color:var(--accent)}.bar{height:9px;background:var(--panel3);border-radius:999px;overflow:hidden;margin:11px 0}.bar span{display:block;height:100%;background:linear-gradient(90deg,var(--accent),var(--good),var(--accent2));width:0}.plan{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-top:10px}.box{border:1px solid var(--line);border-radius:15px;padding:10px;background:var(--panel2);box-shadow:var(--soft)}.box b{display:block;font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:4px;letter-spacing:.5px}.list{display:grid;gap:8px}.item{border:1px solid var(--line);border-radius:15px;padding:10px;background:var(--panel2)}table{width:100%;border-collapse:collapse}th,td{padding:9px;border-bottom:1px solid var(--line);text-align:left;font-size:13px;vertical-align:top}th{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.5px}.toast{position:fixed;right:18px;bottom:18px;max-width:430px;background:var(--panel);border:1px solid var(--line);padding:13px 15px;border-radius:16px;box-shadow:var(--shadow);display:none;z-index:50}.spinner{display:inline-block;width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:spin 1s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}.linkpair{appearance:none;border:0;background:transparent;color:var(--text);font:inherit;font-size:20px;font-weight:950;cursor:pointer;padding:0;text-decoration:underline;text-decoration-color:color-mix(in srgb,var(--accent) 40%,transparent);text-underline-offset:4px}.linkpair:hover{color:var(--accent)}.pair-search-card{background:linear-gradient(135deg,color-mix(in srgb,var(--panel) 88%,var(--accent) 12%),var(--panel))}.pair-search{display:grid;grid-template-columns:1fr auto auto;gap:10px;align-items:end}.pair-search input{width:100%;background:var(--panel2);border:1px solid var(--line);color:var(--text);border-radius:14px;padding:13px;font-weight:950;text-transform:uppercase}.kpi-strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.kpi-card{background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:16px;box-shadow:var(--shadow)}body.modal-open{overflow:hidden}.pair-modal{position:fixed;inset:0;background:rgba(2,6,23,.72);backdrop-filter:blur(12px);display:none;align-items:flex-start;justify-content:center;z-index:80;padding:clamp(8px,2vh,18px);overflow:auto;overscroll-behavior:contain;touch-action:pan-y}.pair-modal.open{display:flex}.pair-dialog{width:min(1240px,96vw);max-height:calc(100dvh - 28px);overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:26px;box-shadow:var(--shadow);padding:18px;position:relative;min-height:360px;resize:both;-webkit-overflow-scrolling:touch;overscroll-behavior:contain;transform:translate3d(0,0,0)}.pair-modal-header{position:sticky;top:0;z-index:6;margin:-18px -18px 12px;padding:14px 18px;background:color-mix(in srgb,var(--panel) 92%,transparent);backdrop-filter:blur(12px);border-bottom:1px solid var(--line);border-radius:26px 26px 0 0;cursor:grab;touch-action:none}.pair-modal-header.dragging{cursor:grabbing}.pair-modal-tools{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end}.pair-dialog.modal-dragged{will-change:transform}.pair-modal-body{min-width:0}.pair-chart{height:280px;border:1px solid var(--line);border-radius:18px;background:var(--panel2);overflow:hidden;margin-top:12px}.pair-chart svg{width:100%;height:100%;display:block}.gaugegrid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:9px;margin-top:12px}.gauge{border:1px solid var(--line);border-radius:16px;padding:10px;background:var(--panel2)}.gauge .num{font-size:24px;font-weight:950;color:var(--accent)}.detail-grid{display:grid;grid-template-columns:1.15fr .85fr;gap:14px;margin-top:12px}.mini-table{max-height:260px;overflow:auto;border:1px solid var(--line);border-radius:14px;margin-top:10px}.status-dot{width:8px;height:8px;border-radius:50%;display:inline-block;background:var(--accent);box-shadow:0 0 0 4px color-mix(in srgb,var(--accent) 18%,transparent)}.kbd{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--text);background:var(--panel3);border:1px solid var(--line);border-radius:8px;padding:2px 6px}.llm-bridge{margin-top:14px;border:1px dashed color-mix(in srgb,var(--accent) 44%,var(--line));border-radius:18px;padding:12px;background:linear-gradient(135deg,color-mix(in srgb,var(--panel2) 86%,var(--accent) 14%),var(--panel2))}.llm-bridge-head{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;margin-bottom:10px}.llm-bridge select{width:100%;background:var(--panel);border:1px solid var(--line);color:var(--text);border-radius:12px;padding:10px;font-weight:850}.llm-actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}.llm-status{margin-top:9px;color:var(--muted);font-size:12px}.pair-dialog.capture-sandbox,.capture-mode{max-height:none!important;overflow:visible!important;height:auto!important;resize:none!important;transform:none!important}.anchor-offset{scroll-margin-top:88px}@media(max-width:1180px){.app-shell{grid-template-columns:1fr}.sidebar{position:relative;height:auto;border-right:0;border-bottom:1px solid var(--line)}.nav{grid-template-columns:repeat(3,minmax(0,1fr))}.main,.hero,.tri,.cards4,.controls{grid-template-columns:1fr}.topbar{position:relative}.page{padding:18px}.kpi-strip{grid-template-columns:1fr 1fr}}@media(max-width:760px){.nav,.kpi-strip,.pair-search,.detail-grid,.gaugegrid,.plan{grid-template-columns:1fr}.actions{justify-content:flex-start}.topbar{align-items:flex-start;flex-direction:column}.sidebar{padding:16px}.page{padding:12px}.hero-title{font-size:40px}.card,.pair-dialog{border-radius:18px}.plan{grid-template-columns:1fr}.rowhead{flex-direction:column}.metric.large{font-size:34px}}

.pair-chip{cursor:pointer;appearance:none}.pair-chip:hover,.linkpair:hover{text-decoration:underline;text-underline-offset:3px}.accordion-stack{display:grid;gap:12px}.accordion{border:1px solid var(--line);border-radius:22px;background:var(--panel2);overflow:hidden;box-shadow:var(--soft)}.accordion-head{width:100%;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 16px;border:0;border-bottom:1px solid transparent;background:linear-gradient(135deg,color-mix(in srgb,var(--panel2) 88%,var(--accent) 12%),var(--panel2));color:var(--text);cursor:pointer;text-align:left}.accordion.open .accordion-head{border-bottom-color:var(--line)}.accordion-title{font-weight:950;font-size:15px;display:flex;gap:8px;align-items:center}.accordion-count{display:flex;gap:7px;align-items:center;color:var(--muted);font-weight:850}.accordion-body{display:none;padding:12px}.accordion.open .accordion-body{display:block}.candidate.compact{border-left-width:3px;margin-bottom:10px}.candidate-summary{display:grid;grid-template-columns:minmax(180px,1.2fr) minmax(220px,1.6fr) auto;gap:12px;align-items:center}.candidate-details{display:none;margin-top:12px;border-top:1px solid var(--line);padding-top:12px}.candidate.open .candidate-details{display:block}.summary-metrics{display:flex;gap:6px;flex-wrap:wrap}.accordion-toolbar{display:flex;gap:8px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin:12px 0}.watchlist-inline{margin-top:14px;border-top:1px solid var(--line);padding-top:13px}.clickable-cell{cursor:pointer;color:var(--accent);font-weight:850}@media(max-width:1000px){.candidate-summary{grid-template-columns:1fr}.accordion-head{align-items:flex-start}.accordion-count{flex-wrap:wrap}.plan{grid-template-columns:1fr 1fr}.hero{grid-template-columns:1fr}.main{grid-template-columns:1fr}.tri,.cards4{grid-template-columns:1fr 1fr}.controls{grid-template-columns:1fr 1fr}}@media(max-width:720px){.app-shell{grid-template-columns:1fr}.sidebar{position:relative;height:auto}.topbar{position:relative;align-items:flex-start;flex-direction:column}.page{padding:14px}.candidate-summary,.plan,.tri,.cards4,.controls{grid-template-columns:1fr}.hero-title{font-size:38px}.pair-dialog{width:96vw;padding:14px}.pair-modal{padding:10px}}

@media(max-width:720px){.pair-modal{padding:0;align-items:stretch}.pair-dialog{width:100vw;height:100dvh;max-height:100dvh;padding:12px;border-radius:0;resize:none;min-height:100dvh}.pair-modal-header{margin:-12px -12px 12px;padding:12px;border-radius:0;cursor:default}.pair-modal-tools{justify-content:flex-start}.pair-chart{height:220px}.gaugegrid{grid-template-columns:1fr 1fr}.detail-grid{grid-template-columns:1fr}.mini-table{max-height:220px}}
</style>
</head>

<body data-theme="pearl">
<div class="app-shell">
  <aside class="sidebar">
    <div class="side-brand"><span class="orb"></span><div><div class="side-title">AstroGate Terminal</div><div class="side-sub">v6.8.0 OKX · resilient full-market · paper/test</div></div></div>
    <nav class="nav" aria-label="Portal navigasyonu">
      <a href="#overview">01 Bileşik Karar</a>
      <a href="#controls">02 Kontrol / OKX</a>
      <a href="#pair-lens">03 Pair Lens</a>
      <a href="#scanner">04 Adaylar</a>
      <a href="#wyckoff">05 Wyckoff</a>
      <a href="#advanced">06 Quant AI</a>
      <a href="#riskops">07 Risk/Ops</a>
    </nav>
    <div class="side-card"><div class="eyebrow">Tema</div><div id="themeName" class="metric" style="font-size:22px;margin-top:4px">Pearl Light</div><div class="small">Varsayılan tema Pearl Light. Yeni seri: Executive Navy, Arctic Mint, Sandstone Pro ve Carbon Azure.</div><button class="btn" onclick="cycleTheme()" style="width:100%;margin-top:10px">Temayı değiştir</button></div>
    <div class="side-card"><div class="eyebrow">Market Kaynağı</div><div id="sideMarketSource" class="metric" style="font-size:22px;margin-top:4px">Auto</div><div class="small">OKX Spot, Gate.io veya Auto fallback seçilebilir. 6000 max pairs = filtreye uyan en yakın tam USDT spot evreni.</div><button class="btn primary" onclick="setExchangeAndScan('okx')" style="width:100%;margin-top:10px">OKX Full USDT Scan</button><button class="btn" onclick="setExchangeAndScan('gateio')" style="width:100%;margin-top:8px">Gate.io Full USDT Scan</button></div>
    <div class="side-card"><div class="eyebrow">Güvenlik</div><div class="small"><span class="status-dot"></span> Canlı emir varsayılan kapalı. Cloudflare linki token korumalıdır.</div></div>
  </aside>
  <main class="main-area">
    <div class="topbar">
      <div><div class="eyebrow">Professional trading cockpit</div><div style="font-weight:950;font-size:18px">AstroGate Adaptive Quant Terminal</div></div>
      <div class="actions"><span id="live" class="pill blue">v6.8.0 6000 market census</span><button class="btn primary" onclick="refresh(true)">Yenile</button><button class="btn warn" onclick="triggerScan()">Original Full Scan</button><button class="btn danger" onclick="directScan()">Quant v6 Direct Scan</button><button class="btn primary" onclick="setExchangeAndScan('okx')">OKX Full USDT</button><button class="btn" onclick="setExchangeAndScan('auto')">Auto Full USDT</button><a id="csv" class="btn" href="/api/quant-v6/snapshot.csv" target="_blank">CSV</a><a class="btn" href="/" target="_blank">Orijinal Scanner</a></div>
    </div>
    <div class="page">
      <section id="overview" class="grid hero anchor-offset">
        <div class="card hero-card"><div><div class="eyebrow">Playbook KPI ve Scanner Funnel</div><h1 class="hero-title">Playbook KPI<br/>Scanner Funnel</h1><p class="lead">Full-market tarama kapsamı, playbook KPI'ları ve funnel aşamaları tek bakışta izlenir. OKX/Gate.io USDT spot evreninde filtreye uyan tüm çiftler hedeflenir; READY/WATCH sayıları market kapsamı değil, karar kovalarıdır.</p></div><div class="tagrow"><span class="pill good">Playbook KPI</span><span class="pill blue">Scanner Funnel</span><span class="pill blue">OKX Spot</span><span class="pill blue">6000 hedef pair</span><span class="pill">Full Market Coverage</span></div></div>
        <div class="card"><div class="section-title"><div><div class="eyebrow">Bileşik Karar</div><h2 id="fusionAction">-</h2></div><div class="metric large" id="fusionScoreMini">AI</div></div><p id="fusionPosture" class="muted">Veri yükleniyor.</p><div id="fusionTags" class="tagrow"></div><div id="conflicts" class="list" style="margin-top:12px"></div><div class="watchlist-inline"><div class="eyebrow">Watchlist Plan</div><div id="watchlist" class="small">Watchlist yükleniyor.</div></div></div>
      </section>
      <section class="card anchor-offset" id="controls" style="margin-top:16px"><div class="section-title"><div><div class="eyebrow">Kontrol Paneli</div><h2>Tarama parametreleri</h2><div class="small">OKX Spot varsayılan kaynaktır. Hedef <b>6000</b> pair veya borsanın/filtrenin izin verdiği en yakın uygun USDT spot evrenidir. BULL/BEAR/2L/2S/3L/3S/ETF tokenlar hariç tutulur. READY/WATCH sayıları market kapsamı değildir.</div></div><div class="tagrow"><button class="btn primary" onclick="setExchangeAndScan('okx')">OKX 6000 USDT Scan</button><button class="btn" onclick="setExchangeAndScan('gateio')">Gate.io 6000 USDT Scan</button><button class="btn" onclick="setExchangeAndScan('auto')">Auto fallback</button></div></div><div class="controls"><div class="control"><label>Veri kaynağı</label><select id="exchange" onchange="exchangeChanged()"><option value="okx" selected>OKX Spot</option><option value="gateio">Gate.io Spot</option><option value="auto">Auto fallback: OKX → Gate.io</option><option value="binance_tr">Binance TR / trbinance</option></select></div><div class="control"><label>Quote filtreleri</label><input id="quoteAssets" value="USDT" placeholder="USDT"/></div><div class="control"><label>Risk profili</label><select id="profile" onchange="profileChanged()"><option value="conservative">Koruyucu</option><option value="balanced">Dengeli</option><option value="aggressive">Agresif</option></select></div><div class="control"><label>Min skor</label><input id="minScore" type="number" value="68" min="40" max="95"/><div class="small">Discovery için 68; daha seçici için 73+</div></div><div class="control"><label>Max hazard</label><input id="maxHazard" type="number" value="62" min="20" max="95"/></div><div class="control"><label>Min likidite</label><input id="minLiquidity" type="number" value="30" min="0" max="100"/></div><div class="control"><label>Direct max pairs</label><input id="maxPairs" type="number" value="6000" min="1" max="6000"/><div class="small"><b>6000 = hedef full market</b>; daha az gelirse en yakın uygun evren taranır.</div></div><div class="control"><label>Deep order book / LOB</label><input id="deepLimit" type="number" value="0" min="0" max="120"/><div class="small">6000 full-market HTTP taramada kapalıdır; pair detail veya küçük limitte aç.</div></div></div><div id="marketScanInfo" class="small" style="margin-top:12px">Market tarama modu: OKX · USDT · hedef=6000 pair.</div></section>
      <section id="pair-lens" class="card pair-search-card anchor-offset" style="margin-top:16px"><div class="section-title"><div><div class="eyebrow">Tek Pair Özel Analiz</div><h2>TokenPair lens</h2><div class="small">Pair yaz: <span class="kbd">BTC_USDT</span>, <span class="kbd">SOL_USDT</span>, <span class="kbd">BTC_TRY</span>. MTF, Volume Profile, Delta, HMM/GNN, Wyckoff AI, Net Positioning ve trade planı tek kartta gelir.</div></div></div><div class="pair-search"><input id="pairInput" placeholder="BTC_USDT / BTC_TRY yaz" onkeydown="if(event.key==='Enter') analyzePairBox()"/><button class="btn primary" onclick="analyzePairBox()">Pair Analiz Getir</button><button class="btn" onclick="openPairModal(($('pairInput').value||(exchangeValue()==='binance_tr'?'BTC_TRY':'BTC_USDT')).toUpperCase(), exchangeValue(), firstQuote())">Ortalanmış Detay</button></div><div id="pairQuickResult" style="margin-top:12px"></div></section>
      <section class="grid cards4" style="margin-top:16px"><div class="kpi-card"><div class="eyebrow">Rejim</div><div id="regime" class="metric">-</div><div id="regimeSub" class="small"></div></div><div class="kpi-card"><div class="eyebrow">Funnel</div><div id="funnel" class="metric">-</div><div id="funnelSub" class="small"></div></div><div class="kpi-card"><div class="eyebrow">Risk Engine</div><div id="risk" class="metric">-</div><div id="riskSub" class="small"></div></div><div class="kpi-card"><div class="eyebrow">Data Quality</div><div id="dq" class="metric">-</div><div id="dqSub" class="small"></div></div></section>
      <section id="wyckoff" class="card anchor-offset" style="margin-top:16px"><div class="section-title"><div><div class="eyebrow">Wyckoff Intelligence</div><h2 id="wyPhase">-</h2><div id="wySummary" class="small"></div></div><div><div id="wyStrength" class="metric">-</div><div class="small">Strength Score</div></div></div><div id="wyEvents" class="tagrow"></div><div class="grid tri" style="margin-top:12px"><div class="box"><b>Wyckoff Stratejileri</b><div id="wyStrategies"></div></div><div class="box"><b>Volume Profile</b><div id="wyVolume" class="small"></div></div><div class="box"><b>Order Block</b><div id="wyOrderBlock" class="small"></div></div></div><div id="wyTop" class="tagrow"></div></section>
      <section id="advanced" class="card anchor-offset" style="margin-top:16px"><div class="section-title"><div><div class="eyebrow">Advanced Quant Intelligence</div><h2 id="aqTitle">Stochastic / Regime / Information / Portfolio</h2><div id="aqSummary" class="small"></div></div><div><div id="aqScore" class="metric">-</div><div class="small">Info Edge Avg</div></div></div><div id="aqTags" class="tagrow"></div><div class="grid cards4" style="margin-top:12px"><div class="box"><b>HJB Market Making</b><div id="aqHjb" class="small"></div></div><div class="box"><b>Hidden Regime</b><div id="aqRegime" class="small"></div></div><div class="box"><b>Entropy / Mutual Info</b><div id="aqInfo" class="small"></div></div><div class="box"><b>Graph + QUBO</b><div id="aqGraph" class="small"></div></div><div class="box"><b>Net Positioning</b><div id="aqNpi" class="small"></div></div></div><div id="aqQubo" class="tagrow"></div></section>
      <section id="scanner" class="grid main anchor-offset" style="margin-top:16px"><div class="card"><div class="section-title"><div><div class="eyebrow">Adaylar</div><h2>Akordeon playbook karar kartları</h2><div class="small">Kategoriler ilk açılışta kapalı gelir. Kategori başlığıyla listeyi aç; pair adına veya Detay butonuna basınca ortalanmış grafik ve gösterge analizi açılır.</div></div><input id="search" class="control" placeholder="Pair ara..." oninput="renderCandidates()" style="max-width:240px"/></div><div class="accordion-toolbar"><div class="tagrow"><span class="pill good">AL/SHORT <span id="nReady"></span></span><span class="pill blue">TEYİT/İZLE <span id="nWatch"></span></span><span class="pill warn">RİSK <span id="nRisk"></span></span><span class="pill bad">UZAK DUR <span id="nAvoid"></span></span><span class="pill">MARKET RADAR <span id="nMarket"></span></span></div><div class="actions"><button class="btn" onclick="openAllGroups(true)">Tümünü aç</button><button class="btn" onclick="openAllGroups(false)">Tümünü kapat</button></div></div><div id="candidates" class="accordion-stack"></div></div><div class="grid"><div class="card"><div class="eyebrow">Alarm Akışı</div><div class="small" style="margin-bottom:8px">Pair adına tıklayınca aynı detay modalı açılır.</div><div id="alerts" class="list"></div></div><div class="card"><div class="eyebrow">Playbook KPI</div><div id="playbooks"></div></div><div class="card"><div class="eyebrow">Paper Ledger</div><div id="ledger" class="small"></div></div></div></section>
      <section id="riskops" class="grid tri anchor-offset" style="margin-top:16px"><div class="card"><div class="eyebrow">Scanner Funnel</div><div id="funnelTable"></div></div><div class="card"><div class="eyebrow">Operasyon Notu</div><div class="small">Watchlist Plan artık Bileşik Karar kartının içinde gösterilir. Aday ve alarm pairleri tıklanabilir modal analiz üretir.</div></div></section>
    </div>
  </main>
</div><div id="toast" class="toast"></div><div id="pairModal" class="pair-modal"><div class="pair-dialog" id="pairCaptureZone"><div class="pair-modal-header rowhead" id="pairModalHeader"><div><div class="eyebrow">Pair Detail Center</div><h2 id="pairModalTitle" style="margin:6px 0 4px">-</h2><div id="pairModalSub" class="small"></div><div class="small">Panel içinden kaydır · masaüstünde başlıktan sürükle · Ekrana sığdır ile kilitlenen görünümü sıfırla.</div></div><div class="pair-modal-tools" data-html2canvas-ignore="true"><button class="btn" onclick="resetPairModalLayout()">Ekrana sığdır</button><button class="btn danger" onclick="closePairModal()">Kapat</button></div></div><div id="pairModalBody" class="pair-modal-body"><div class="small">Pair seç.</div></div></div></div>
<script>
const TOKEN="__COLAB_API_TOKEN__"; const DEFAULT_PROFILE="__DEFAULT_RISK_PROFILE__"; let DATA=null; let LAST_PAIR_DETAIL=null; let LAST_LLM_PACKAGE=null; const OPEN_GROUPS={ready:false,watch:false,risk:false,avoid:false,market_radar:false}; const OPEN_ITEMS={};
const $=id=>document.getElementById(id); const esc=s=>String(s??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m])); const fmt=(v,d=1)=>Number.isFinite(Number(v))?Number(v).toFixed(d):'-';
const LLM_TARGETS={chatgpt:{label:'ChatGPT',url:'https://chatgpt.com/'},claude:{label:'Claude',url:'https://claude.ai/new'},gemini:{label:'Gemini',url:'https://gemini.google.com/app'},perplexity:{label:'Perplexity',url:'https://www.perplexity.ai/'},grok:{label:'Grok',url:'https://grok.com/'},deepseek:{label:'DeepSeek',url:'https://chat.deepseek.com/'},mistral:{label:'Mistral Le Chat',url:'https://chat.mistral.ai/chat'},copilot:{label:'Microsoft Copilot',url:'https://copilot.microsoft.com/'}};
function llmOptions(){return Object.entries(LLM_TARGETS).map(([k,v])=>`<option value="${esc(k)}">${esc(v.label)}</option>`).join('')}
function llmBridge(){return `<div class="llm-bridge" id="llmBridge" data-html2canvas-ignore="true"><div class="llm-bridge-head"><div><div class="eyebrow">LLM Analiz Köprüsü</div><div class="small">Sadece bu Pair Detail Center alanı PNG olarak yakalanır; prompt panoya alınır ve seçili LLM sayfası açılır.</div></div>${pill('Element capture','blue')}</div><select id="llmTarget">${llmOptions()}</select><div class="llm-actions"><button class="btn primary" onclick="launchPairLLM()">LLM’e gönder</button><button class="btn" onclick="copyPairLLMPromptOnly()">Prompt kopyala</button><button class="btn" onclick="copyPairDetailImageOnly()">Görüntüyü panoya al</button></div><div id="llmBridgeStatus" class="llm-status">Not: Web güvenliği nedeniyle üçüncü parti LLM sitesine otomatik dosya yükleme yapılamaz; screenshot indirilir/panoya alınır, sayfada yapıştır veya yükle.</div></div>`}
function compactPairPayload(data){const c=(data||{}).candidate||{},m=c.metrics||{},p=c.playbook||{},plan=c.trade_plan||{},conf=c.confidence||{},exp=c.expectancy||{},liq=c.liquidity_gate||{},pos=positioningOf(c); return {pair:c.pair||data.pair||'-',exchange:data.exchange||c.exchange||'-',quote_asset:data.quote_asset||c.quote_asset||'-',status:c.status||'-',generated_at:data.generated_at||'',data_mode:data.data_mode||'',playbook:{name:p.name||'',side:p.side||'',key:p.key||''},scores:{final_score:c.final_score,final_score_before_positioning:c.final_score_before_positioning,meta_rank_score:c.meta_rank_score||m.meta_rank_score,confidence_pct:conf.posterior_pct,liquidity_score:liq.liquidity_score,hazard_score:m.hazard_score,hazard_score_before_positioning:m.hazard_score_before_positioning,expectancy_r:exp.expectancy_r,profit_factor:exp.profit_factor},positioning:pos,metrics:{mtf_harmony_score:m.mtf_harmony_score,mtf_confluence_count:m.mtf_confluence_count,mtf_required_count:m.mtf_required_count,mtf_long_score:m.mtf_long_score,mtf_short_score:m.mtf_short_score,value_area_breakout_score:m.value_area_breakout_score,poc_distance_pct:m.volume_profile_poc_distance_pct_v64,cumulative_delta_score:m.cumulative_delta_score,enhanced_spoofing_score:m.enhanced_spoofing_score,hmm_regime_label:m.hmm_regime_label,hmm_crash_prob:m.hmm_crash_prob,gnn_message_passing_score:m.gnn_message_passing_score,wyckoff_ai_label:m.wyckoff_ai_label,wyckoff_ai_confidence:m.wyckoff_ai_confidence,current_wyckoff_phase:m.current_wyckoff_phase,spring_strength:m.spring_strength,sos_strength:m.sos_strength,utad_strength:m.utad_strength,sow_strength:m.sow_strength},trade_plan:{side:plan.side,entry_price_low:plan.entry_price_low,entry_price_high:plan.entry_price_high,stop_price:plan.stop_price,stop_pct:plan.stop_pct,target_1_price:plan.target_1_price,target_2_price:plan.target_2_price,target_3_price:plan.target_3_price,target_1_pct:plan.target_1_pct,target_2_pct:plan.target_2_pct,target_3_pct:plan.target_3_pct,risk_reward_1:plan.risk_reward_1,unit_pct:plan.unit_pct,risk_per_trade_pct:plan.risk_per_trade_pct,confirmations:plan.confirmations||[],invalidation:plan.invalidation||''},no_trade_reasons:c.no_trade_reasons||[],mtf_details:((data.timeframe_harmony||{}).details||[]),chart_tail:(data.chart||[]).slice(-48)}}
function buildPairLlmPrompt(data,target){const payload=compactPairPayload(data||LAST_PAIR_DETAIL||{}); const model=(target&&target.label)||'LLM'; return [`AstroGate Pair Detail Center analiz paketi`, `Hedef model: ${model}`, `Rolün: profesyonel ama ihtiyatlı bir quant crypto trader yardımcı analisti ol. Bu bir yatırım tavsiyesi değildir; amaç karar destek ve risk kontrolüdür.`, `Ekte yalnızca seçili Pair Detail Center alanından alınmış PNG ekran görüntüsü olabilir. Görseli ve aşağıdaki JSON verisini birlikte yorumla.`, ``, `Görevler:`, `1) ${payload.pair} için LONG / SHORT / TEYİT-İZLE / NO-TRADE kararını üret.`, `2) Skor, MTF, volume profile, delta, HMM/GNN, Wyckoff, Net Positioning/NPI, likidite ve hazard taraflarını ayrı ayrı açıkla.`, `3) Entry aralığı, stop, TP1/TP2/TP3, invalidation ve unit riskini trader diliyle değerlendir.`, `4) No-trade sebeplerini ve hangi şartlar oluşursa fikrin değişeceğini yaz.`, `5) Çıktıyı şu formatta ver: Karar, Gerekçe, Teyit Beklenenler, Riskler, Uygulanabilir Plan, İzlenecek Alarm Seviyeleri.`, ``, `Veri JSON:`, JSON.stringify(payload,null,2)].join('\n')}
async function ensureHtml2Canvas(){if(window.html2canvas)return true; await new Promise((resolve,reject)=>{const s=document.createElement('script');s.src='https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js';s.onload=resolve;s.onerror=()=>reject(new Error('html2canvas yüklenemedi'));document.head.appendChild(s)}); return true}
function safeFilePart(s){return String(s||'pair').replace(/[^A-Za-z0-9_\-]+/g,'_').slice(0,64)||'pair'}
function stamp(){return new Date().toISOString().replace(/[:.]/g,'-').slice(0,19)}
function downloadBlob(blob,name){const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;document.body.appendChild(a);a.click();setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove()},1500)}
function downloadText(text,name){downloadBlob(new Blob([text],{type:'text/plain;charset=utf-8'}),name)}
async function capturePairDetailBlob(){await ensureHtml2Canvas(); const source=$('pairCaptureZone')||document.querySelector('.pair-dialog'); if(!source)throw new Error('Pair Detail Center alanı bulunamadı'); const rect=source.getBoundingClientRect(); const width=Math.ceil(Math.min(1400,Math.max(360,rect.width||source.scrollWidth||980))); const clone=source.cloneNode(true); clone.id='pairCaptureClone'; clone.classList.add('capture-sandbox'); clone.style.position='fixed'; clone.style.left='-20000px'; clone.style.top='0'; clone.style.width=width+'px'; clone.style.maxHeight='none'; clone.style.height='auto'; clone.style.overflow='visible'; clone.style.resize='none'; clone.style.transform='none'; clone.style.pointerEvents='none'; document.body.appendChild(clone); try{await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))); const captureWidth=Math.ceil(Math.min(1500,Math.max(width,clone.scrollWidth||width))); const captureHeight=Math.ceil(Math.min(7000,Math.max(420,clone.scrollHeight||clone.getBoundingClientRect().height||420))); const scale=Math.min(1.65,Math.max(1.05,window.devicePixelRatio||1.25)); const canvas=await html2canvas(clone,{backgroundColor:null,scale:scale,useCORS:true,allowTaint:true,logging:false,width:captureWidth,height:captureHeight,windowWidth:captureWidth,windowHeight:captureHeight,scrollX:0,scrollY:0}); return await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(new Error('PNG blob üretilemedi')),'image/png',0.95))}finally{try{clone.remove()}catch(e){}}}
async function copyText(text){try{await navigator.clipboard.writeText(text);return true}catch(e){return false}}
async function copyImageAndText(blob,text){if(!navigator.clipboard||!window.ClipboardItem)return false; try{await navigator.clipboard.write([new ClipboardItem({'image/png':blob,'text/plain':new Blob([text],{type:'text/plain'})})]);return true}catch(e){return false}}
async function copyPairLLMPromptOnly(){const text=buildPairLlmPrompt(LAST_PAIR_DETAIL,LLM_TARGETS[($('llmTarget')||{}).value]||{}); const ok=await copyText(text); if(ok)toast('LLM prompt panoya kopyalandı.'); else{downloadText(text,'astrogate_llm_prompt_'+stamp()+'.txt'); toast('Pano izni yok; prompt TXT olarak indirildi.')}}
async function copyPairDetailImageOnly(){const st=$('llmBridgeStatus'); if(st)st.innerHTML='<span class="spinner"></span> Pair Detail Center görüntüsü hazırlanıyor...'; try{const blob=await capturePairDetailBlob(); let ok=false; if(navigator.clipboard&&window.ClipboardItem){try{await navigator.clipboard.write([new ClipboardItem({'image/png':blob})]);ok=true}catch(e){ok=false}} if(!ok)downloadBlob(blob,'astrogate_pair_detail_'+stamp()+'.png'); if(st)st.textContent=ok?'PNG görüntü panoya alındı. LLM sayfasında Ctrl+V ile yapıştır.':'Pano izni yok; PNG indirildi. LLM sayfasına yükle.'; toast(ok?'Görüntü panoda.':'Görüntü indirildi.')}catch(e){if(st)st.textContent='Görüntü alma hatası: '+(e.message||e); toast('LLM görüntü alma hatası: '+(e.message||e))}}
async function launchPairLLM(){const key=($('llmTarget')||{}).value||'chatgpt'; const target=LLM_TARGETS[key]||LLM_TARGETS.chatgpt; const st=$('llmBridgeStatus'); let tab=null; try{tab=window.open(target.url,'_blank'); if(tab){try{tab.opener=null}catch(_){}}}catch(e){tab=null} if(st)st.innerHTML='<span class="spinner"></span> '+esc(target.label)+' açıldı; Pair Detail Center PNG + prompt hazırlanıyor...'; try{const data=LAST_PAIR_DETAIL||{}; const pair=safeFilePart(((data.candidate||{}).pair)||data.pair||'pair'); const prompt=buildPairLlmPrompt(data,target); const blob=await capturePairDetailBlob(); const allCopied=await copyImageAndText(blob,prompt); if(!allCopied){const promptOk=await copyText(prompt); if(!promptOk)downloadText(prompt,`astrogate_llm_prompt_${pair}_${stamp()}.txt`); downloadBlob(blob,`astrogate_pair_detail_${pair}_${stamp()}.png`)} LAST_LLM_PACKAGE={target:target.label,pair:pair,prompt:prompt}; const openLink=`<a class="btn" href="${esc(target.url)}" target="_blank" rel="noopener">${esc(target.label)} aç</a>`; if(st)st.innerHTML=allCopied?`Hazır: prompt + PNG panoya alındı. ${esc(target.label)} sekmesinde Ctrl+V ile yapıştır. ${tab?'':openLink}`:`Hazır: prompt panoda/TXT yedekte, PNG indirildi. ${esc(target.label)} sekmesinde promptu yapıştır ve PNG dosyasını yükle. ${tab?'':openLink}`; toast(`${target.label} açıldı · ${pair} LLM paketi hazır.`)}catch(e){if(st)st.innerHTML='LLM sayfası açıldı; fakat paket hazırlanamadı: '+esc(e.message||e); toast('LLM Bridge hata: '+(e.message||e))}}

function headers(){return {'Content-Type':'application/json','X-Colab-API-Token':TOKEN}} function toast(t){$('toast').textContent=t;$('toast').style.display='block';setTimeout(()=>$('toast').style.display='none',5200)}
function exchangeValue(){return $('exchange')?$('exchange').value:'okx'} function quoteAssetsValue(){return $('quoteAssets')?$('quoteAssets').value:(exchangeValue()==='binance_tr'?'TRY,USDT':'USDT')} function firstQuote(){return (quoteAssetsValue().split(',').map(x=>x.trim()).filter(Boolean)[0]||(exchangeValue()==='binance_tr'?'TRY':'USDT')).toUpperCase()} function exchangeLabel(v){return ({auto:'Auto fallback',okx:'OKX Spot',gateio:'Gate.io Spot',binance_tr:'Binance TR'})[v||exchangeValue()]||String(v||exchangeValue())} function updateMarketScanInfo(){const ex=exchangeValue(); if($('sideMarketSource'))$('sideMarketSource').textContent=exchangeLabel(ex); if($('marketScanInfo')){$('marketScanInfo').innerHTML='Market tarama modu: <b>'+esc(exchangeLabel(ex))+'</b> · Quote: <b>'+esc(quoteAssetsValue())+'</b> · max_pairs=<b>'+esc($('maxPairs')?$('maxPairs').value:0)+'</b> = '+(Number($('maxPairs')?$('maxPairs').value:6000)>=6000?'target full USDT universe':'limited universe')+' · deep_limit=<b>'+esc($('deepLimit')?$('deepLimit').value:0)+'</b> sadece LOB/orderbook katmanıdır.'}} function exchangeChanged(){if(exchangeValue()==='binance_tr' && (!$('quoteAssets').value || $('quoteAssets').value==='USDT')){$('quoteAssets').value='TRY,USDT'} if(exchangeValue()==='gateio'||exchangeValue()==='okx'||exchangeValue()==='auto'){$('quoteAssets').value='USDT'} updateMarketScanInfo(); toast('Veri kaynağı: '+exchangeLabel(exchangeValue()))} function setExchangeAndScan(ex){if($('exchange')){$('exchange').value=ex||'okx'} if($('maxPairs'))$('maxPairs').value=6000; if($('quoteAssets'))$('quoteAssets').value=(ex==='binance_tr'?'TRY,USDT':'USDT'); exchangeChanged(); return directScan()}
function params(){const q=new URLSearchParams();q.set('risk_profile',$('profile').value);q.set('min_score',$('minScore').value||73);q.set('max_hazard',$('maxHazard').value||58);q.set('min_liquidity',$('minLiquidity').value||40);return q.toString()}
async function getJSON(u){const r=await fetch(u,{headers:headers(),cache:'no-store'}); if(!r.ok) throw new Error(await r.text()); return r.json()} async function postJSON(u,b){const r=await fetch(u,{method:'POST',headers:headers(),body:JSON.stringify(b||{})}); if(!r.ok) throw new Error(await r.text()); return r.json()}
function pill(t,cls=''){return `<span class="pill ${cls}">${esc(t)}</span>`} function metricBox(k,v){return `<div class="box"><b>${esc(k)}</b><span>${esc(v)}</span></div>`}

function signedGauge(label,value){const v=Number(value)||0;const w=Math.max(0,Math.min(100,Math.abs(v)));const cls=v>12?'good':v<-12?'bad':'blue';return `<div class="gauge"><b>${esc(label)}</b><div class="num ${cls}">${v>0?'+':''}${fmt(v)}</div><div class="bar"><span style="width:${w}%"></span></div></div>`}
function positioningOf(c){const p=((c||{}).positioning)||{},m=((c||{}).metrics)||{}; if(p&&Object.keys(p).length)return p; return {net_positioning_bias:m.net_positioning_bias,positioning_regime_label:m.positioning_regime_label||m.positioning_regime,positioning_confidence:m.positioning_confidence,crowding_risk:m.crowding_risk,long_squeeze_edge:m.long_squeeze_edge,short_flush_risk:m.short_flush_risk,oi_change_15m_pct:m.oi_change_15m_pct,oi_change_1h_pct:m.oi_change_1h_pct,funding_rate:m.funding_rate,funding_bps:m.funding_bps,basis_pct:m.basis_pct,top_position_skew:m.top_position_skew,global_account_skew:m.global_account_skew,taker_flow_skew:m.taker_flow_skew,source:m.positioning_source||'spot_flow_proxy',data_available:m.positioning_data_available}}
function hasPositioning(p){return p&&Number.isFinite(Number(p.net_positioning_bias))}
function npiClass(p){const b=Number((p||{}).net_positioning_bias)||0,c=Number((p||{}).crowding_risk)||0; if(c>=68)return 'warn'; if(b>12)return 'good'; if(b<-12)return 'bad'; return 'blue'}
function npiSide(p){const b=Number((p||{}).net_positioning_bias)||0; return b>12?'Long bias':b<-12?'Short bias':'Neutral'}
function npiPills(p){if(!hasPositioning(p))return pill('NPI -','blue');return pill('NPI '+(Number(p.net_positioning_bias)>0?'+':'')+fmt(p.net_positioning_bias),npiClass(p))+pill('Crowd '+fmt(p.crowding_risk),Number(p.crowding_risk)>=65?'warn':'')+pill(String(p.positioning_regime_label||p.positioning_regime||npiSide(p)),'blue')}
function positioningMini(p){if(!hasPositioning(p))return 'NPI verisi yok'; const src=p.data_available?'derivatives':'spot proxy'; return `${npiSide(p)} · bias ${Number(p.net_positioning_bias)>0?'+':''}${fmt(p.net_positioning_bias)} · crowd ${fmt(p.crowding_risk)} · conf ${fmt(p.positioning_confidence)} · ${esc(p.positioning_regime_label||'-')} · ${src}`}
function positioningPanel(p){if(!hasPositioning(p))return `<div class="box"><b>Net Positioning</b><div class="small">NPI verisi bekleniyor.</div></div>`; const notes=(p.notes||[]).map(esc).join(' · '); return `<div class="box"><b>Net Positioning Center</b><div class="tagrow">${npiPills(p)}${pill('L squeeze '+fmt(p.long_squeeze_edge),Number(p.long_squeeze_edge)>60?'good':'')}${pill('Flush '+fmt(p.short_flush_risk),Number(p.short_flush_risk)>60?'warn':'')}</div><div class="small" style="margin-top:8px">${positioningMini(p)}</div><div class="mini-table" style="max-height:220px"><table><tbody><tr><td>OI 15m / 1h</td><td>${fmt(p.oi_change_15m_pct,3)}% / ${fmt(p.oi_change_1h_pct,3)}%</td></tr><tr><td>Funding / Basis</td><td>${fmt(p.funding_bps,4)} bps / ${fmt(p.basis_pct,4)}%</td></tr><tr><td>Top / Global skew</td><td>${fmt(p.top_position_skew)} / ${fmt(p.global_account_skew)}</td></tr><tr><td>Taker flow</td><td>${fmt(p.taker_flow_skew)}</td></tr><tr><td>Source</td><td>${esc(p.source||'-')} · quality ${fmt(p.source_quality)}</td></tr></tbody></table></div>${notes?`<div class="small" style="margin-top:8px"><b>Not:</b> ${notes}</div>`:''}</div>`}
function profileChanged(){const p=$('profile').value; if(p==='conservative'){ $('minScore').value=73;$('maxHazard').value=58;$('minLiquidity').value=40 } else if(p==='aggressive'){ $('minScore').value=61;$('maxHazard').value=75;$('minLiquidity').value=32 } else { $('minScore').value=67;$('maxHazard').value=68;$('minLiquidity').value=40 } refresh(false)}
async function refresh(force){$('live').innerHTML='<span class="spinner"></span> yenileniyor'; try{DATA=await getJSON('/api/portal/summary?'+params()); render(); $('csv').href='/api/quant-v6/snapshot.csv?'+params(); $('live').textContent='canlı'}catch(e){$('live').textContent='hata';toast('Veri alınamadı: '+(e.message||e))}}
async function triggerScan(){try{$('live').innerHTML='<span class="spinner"></span> full scan'; await postJSON('/api/trigger-scan?profile=full',{force_new:true,dedupe_nonce:String(Date.now()),pair_scan_mode:'all',pair_scan_limit:6000}); toast('Original full scan: all mode + 6000 hedef pair kuyruğa alındı.'); setTimeout(()=>refresh(false),1500)}catch(e){toast('Scan tetiklenemedi: '+(e.message||e))}}
async function directScan(){try{updateMarketScanInfo(); $('live').innerHTML='<span class="spinner"></span> '+exchangeLabel(exchangeValue())+' full USDT scan'; const body={exchange:exchangeValue(),quote_assets:quoteAssetsValue(),risk_profile:$('profile').value,min_score:Number($('minScore').value),max_hazard:Number($('maxHazard').value),min_liquidity:Number($('minLiquidity').value),max_pairs:Number($('maxPairs').value||6000),min_quote_volume:0,deep_limit:Number($('deepLimit').value||0),include_orderbook:false,intervals:['1h'],candle_limit:120,candle_enrich_limit:0,full_market:Number($('maxPairs').value||6000)>=6000,fast_full_market:true}; DATA={...(DATA||{}),quant_v6:await postJSON('/api/quant-v6/direct-scan',body)}; render(); const ds=((DATA||{}).quant_v6||{}).direct_scan||{}; $('live').textContent='quant hazır'; toast('Direct scan tamamlandı: '+exchangeLabel(ds.exchange_selected||exchangeValue())+' · tickers '+(ds.tickers_received_before_filters||ds.tickers_received||0)+' · eligible '+(ds.universe_pairs_after_filters||ds.stage1_universe_passed||0)+' · fast census '+(ds.fast_census_analyzed_pairs||ds.stage2_fast_analyzed||0)+' · candles '+(ds.technical_candle_analyzed||0))}catch(e){$('live').textContent='hata';toast('Direct scan hata: '+(e.message||e))}}
async function analyzePairBox(){const raw=($('pairInput')?$('pairInput').value:'').toUpperCase().trim()||(exchangeValue()==='binance_tr'?'BTC_TRY':'BTC_USDT'); const pair=pairArg(raw); if(!pair){toast('Pair yaz: BTC_USDT veya BTC_TRY'); return} const ex=inferPairExchange(pair,exchangeValue()); const q=inferQuoteAsset(pair,firstQuote()); $('pairQuickResult').innerHTML='<div class="item small"><span class="spinner"></span> '+esc(pair)+' için özel analiz çekiliyor...</div>'; try{const data=await getJSON(pairAnalysisURL(pair,ex,q)); renderPairQuick(data); if(data && data.ok===false){toast('Pair canlı analiz yerine güvenli fallback/cache gösterildi.')}else{toast(pair+' analizi hazır.')}}catch(e){$('pairQuickResult').innerHTML='<div class="item small" style="color:var(--bad)">'+esc(e.message||e)+'</div>'; toast('Pair analiz alınamadı: '+(e.message||e))}}
function pairArg(pair){return String(pair||'').toUpperCase().replace(/[^A-Z0-9_:\-./]/g,'').replace(/'/g,'')}
function inferQuoteAsset(pair, fallback){const p=pairArg(pair).replace('-', '_').replace('/', '_'); if(p.includes('_')){const q=p.split('_').pop(); if(q)return q} return String(fallback||firstQuote()||'USDT').toUpperCase()}
function inferPairExchange(pair, preferred){const q=inferQuoteAsset(pair); if(q==='TRY')return 'binance_tr'; const pref=String(preferred||exchangeValue()||'').trim(); return pref||'gateio'}
function pairAnalysisURL(pair, exchangeHint='', quoteHint=''){const p=pairArg(pair); const q=inferQuoteAsset(p, quoteHint||firstQuote()); const ex=inferPairExchange(p, exchangeHint||exchangeValue()); return '/api/quant-v6/pair-analysis?pair='+encodeURIComponent(p)+'&risk_profile='+encodeURIComponent($('profile')?$('profile').value:DEFAULT_PROFILE)+'&exchange='+encodeURIComponent(ex)+'&quote_asset='+encodeURIComponent(q)}
function pairChip(pair,cls='blue',extra=''){const p=pairArg(pair); if(!p)return ''; const label=extra?`${p} ${extra}`:p; return `<button class="pill ${cls} pair-chip" onclick="openPairModal('${p}',inferPairExchange('${p}'),inferQuoteAsset('${p}'))">${esc(label)}</button>`}
function toggleGroup(key){OPEN_GROUPS[key]=!OPEN_GROUPS[key];renderCandidates()}
function openAllGroups(v){Object.keys(OPEN_GROUPS).forEach(k=>OPEN_GROUPS[k]=!!v);renderCandidates()}
function itemId(pair,group){return 'cand_'+String(group||'x')+'_'+pairArg(pair).replace(/[^A-Z0-9_]/g,'_')}
function toggleItem(id){OPEN_ITEMS[id]=!OPEN_ITEMS[id];renderCandidates()}
function render(){const q=(DATA||{}).quant_v6||{}; const f=(DATA||{}).fusion||{}; const rg=q.regime||{}; const fun=q.funnel||{}; const risk=q.risk_engine||{}; const dq=q.data_quality||{}; const ds=q.direct_scan||{}; if($('sideMarketSource'))$('sideMarketSource').textContent=exchangeLabel(ds.exchange_selected||ds.exchange||exchangeValue()); if($('marketScanInfo')&&ds.exchange_selected){$('marketScanInfo').innerHTML='Son direct scan: <b>'+esc(exchangeLabel(ds.exchange_selected))+'</b> · tickers <b>'+esc(ds.tickers_received_before_filters||ds.tickers_received||0)+'</b> · eligible <b>'+esc(ds.universe_pairs_after_filters||ds.stage1_universe_passed||0)+'</b> · candle analyzed <b>'+esc(ds.fast_candle_analyzed_pairs||ds.stage2_fast_analyzed||0)+'</b> · deep LOB <b>'+esc(ds.deep_orderbook_analyzed_pairs||ds.stage3_orderbook_analyzed||0)+'</b> · full_market=<b>'+esc(ds.full_market_usdt_mode)+'</b>'} $('fusionAction').textContent=f.action||'-'; $('fusionPosture').textContent=f.posture||'-'; $('fusionTags').innerHTML=pill('Fused '+fmt(f.fused_score),'blue')+pill('Risk '+fmt(f.risk_score),Number(f.risk_score)>70?'bad':'')+pill('Ready '+(f.ready_count||0),'good')+pill('Watch '+(f.watch_count||0))+pill('Market '+(ds.fast_census_analyzed_pairs||ds.stage2_fast_analyzed||fun.fast_scan_passed||0)); $('conflicts').innerHTML=(f.conflicts||[]).map(x=>`<div class="item small">⚠ ${esc(x)}</div>`).join(''); $('regime').textContent=rg.label||'-'; $('regimeSub').innerHTML=`Bias ${fmt(rg.bias_score)} · Risk ${fmt(rg.risk_score)} · Vol ${fmt(rg.volatility_pressure)}`; $('funnel').textContent=`${fun.ready||0}/${ds.fast_census_analyzed_pairs||ds.stage2_fast_analyzed||fun.universe||0}`; $('funnelSub').textContent=`${esc(ds.exchange||'source')} · tickers ${ds.tickers_received||0} · eligible ${ds.stage1_universe_passed||0} · analyzed ${ds.stage2_fast_analyzed||fun.fast_scan_passed||0} · full ${ds.full_market_usdt_mode?'ON':'OFF'}`; $('risk').textContent=(risk.default_mode||'paper').toUpperCase(); $('riskSub').textContent=`Heat ${fmt(risk.portfolio_heat_pct)} / ${fmt(risk.portfolio_heat_limit_pct)} · ${risk.posture||''}`; $('dq').textContent=fmt(dq.score,0); $('dqSub').textContent=(dq.flags||[]).map(x=>(x.ok?'✓ ':'✗ ')+x.name).join(' · '); renderCounts(); renderCandidates(); renderAlerts(); renderPlaybooks(); renderWyckoff(); renderAdvancedQuant(); renderWatchlist(); renderFunnelTable(); $('ledger').textContent=`Plan sayısı: ${(((q.paper_ledger||{}).plans_count)||0)} · Dosya: ${((q.paper_ledger||{}).path)||'-'}`}
function renderCounts(){const q=((DATA||{}).quant_v6||{}),c=q.candidates||{},tot=q.candidate_bucket_counts_total||q.candidate_bucket_counts_displayed||{}; const label=(k,arr)=>`(${(tot[k]??(arr||[]).length)})`; $('nReady').textContent=label('ready',c.ready); $('nWatch').textContent=label('watch',c.watch); $('nRisk').textContent=label('risk',c.risk); $('nAvoid').textContent=label('avoid',c.avoid); if($('nMarket'))$('nMarket').textContent=label('market_radar',c.market_radar)}
function candidateCard(x,group){const p=x.playbook||{},m=x.metrics||{},plan=x.trade_plan||{},conf=x.confidence||{},exp=x.expectancy||{},liq=x.liquidity_gate||{},ex=x.explainability||{},posi=positioningOf(x); const pair=pairArg(x.pair||''); const id=itemId(pair,group); const open=!!OPEN_ITEMS[id]; const cls=(x.status==='AL ADAYI'||x.status==='SHORT ADAYI')?'good':x.status==='UZAK DUR'?'bad':x.status==='RİSK AZALT'?'warn':'blue'; const pos=(ex.positive||[]).map(a=>pill('+'+a.label+' '+fmt(a.value),'good')).join(''); const neg=(ex.negative||[]).map(a=>pill('-'+a.label+' '+fmt(a.value),'bad')).join(''); const entry=(plan.entry_price_low||plan.entry_price_high)?`${plan.entry_price_low??'-'} → ${plan.entry_price_high??'-'}`:`${plan.entry_window_low_pct??'-'}% → ${plan.entry_window_high_pct??'-'}%`; const exchange=x.exchange||inferPairExchange(pair,exchangeValue()); const quote=x.quote_asset||inferQuoteAsset(pair,firstQuote()); return `<div class="candidate compact ${open?'open':''}"><div class="candidate-summary"><div><div class="pair"><button class="linkpair" onclick="openPairModal('${pair}','${esc(exchange)}','${esc(quote)}')">${esc(pair)}</button></div><div class="small">${esc(p.name)} · ${esc(x.source_label)} · ${esc(x.status||'-')}</div></div><div class="summary-metrics">${pill('Skor '+fmt(x.final_score),cls)}${pill('Meta '+fmt(x.meta_rank_score||m.meta_rank_score),'blue')}${pill('MTF '+fmt(m.mtf_harmony_score)+' / '+(m.mtf_confluence_count??'-')+'/'+(m.mtf_required_count??3),Number(m.mtf_confluence_count)>=Number(m.mtf_required_count||3)?'good':'warn')}${pill('VP '+fmt(m.value_area_breakout_score),'blue')}${pill('Delta '+fmt(m.cumulative_delta_score),Number(m.cumulative_delta_score)>58?'good':'')}${npiPills(posi)}${pill('Conf '+fmt(conf.posterior_pct)+'%','good')}${pill('RR '+fmt(plan.risk_reward_1))}</div><div class="actions"><button class="btn primary" onclick="openPairModal('${pair}','${esc(exchange)}','${esc(quote)}')">Merkez Detay</button><button class="btn" onclick="toggleItem('${id}')">${open?'Yukarı kapat':'Aşağı aç'}</button>${x.trade_url?`<a class="btn" href="${esc(x.trade_url)}" target="_blank">${esc(exchange==='binance_tr'?'Binance TR':exchange==='okx'?'OKX':'Gate')} ↗</a>`:''}</div></div><div class="candidate-details"><div class="bar"><span style="width:${Math.max(0,Math.min(100,Number(x.final_score)||0))}%"></span></div><div class="plan">${metricBox('Giriş',entry)}${metricBox('SL / TP',`SL ${fmt(plan.stop_pct)}% · TP1 ${fmt(plan.target_1_pct)}% · TP2 ${fmt(plan.target_2_pct)}% · TP3 ${fmt(plan.target_3_pct)}%`)}${metricBox('Pozisyon',`Unit ${fmt(plan.unit_pct)}% · Risk ${fmt(plan.risk_per_trade_pct,2)}%`)}${metricBox('NPI',`${Number(posi.net_positioning_bias)>0?'+':''}${fmt(posi.net_positioning_bias)} · ${esc(posi.positioning_regime_label||'-')}`)}</div><div class="tagrow">${pos}${neg}</div><div class="small" style="margin-top:8px"><b>Net Positioning:</b> ${positioningMini(posi)}</div><div class="small" style="margin-top:8px"><b>MTF:</b> ${fmt(m.mtf_harmony_score)} · confluence ${m.mtf_confluence_count??'-'}/${m.mtf_required_count??3} · Long ${fmt(m.mtf_long_score)} · Short ${fmt(m.mtf_short_score)}</div><div class="small" style="margin-top:8px"><b>Profile/Flow:</b> POC dist ${fmt(m.volume_profile_poc_distance_pct_v64,3)}% · VA breakout ${fmt(m.value_area_breakout_score)} · CumDelta ${fmt(m.cumulative_delta_score)} · Enhanced spoof ${fmt(m.enhanced_spoofing_score)}</div><div class="small" style="margin-top:8px"><b>AI/HMM/GNN:</b> ${esc(m.wyckoff_ai_label||'-')} ${fmt(m.wyckoff_ai_confidence)} · ${esc(m.hmm_regime_label||'-')} crash ${fmt(m.hmm_crash_prob)} · GNN ${fmt(m.gnn_message_passing_score)}</div><div class="small" style="margin-top:8px"><b>Wyckoff:</b> ${esc(m.current_wyckoff_phase||'-')} · Spring ${fmt(m.spring_strength)} · SOS ${fmt(m.sos_strength)} · UTAD ${fmt(m.utad_strength)} · SOW ${fmt(m.sow_strength)}</div><div class="small" style="margin-top:8px"><b>Teyit:</b> ${(plan.confirmations||[]).map(esc).join(' · ')||'-'}</div><div class="small" style="margin-top:5px"><b>İptal:</b> ${esc(plan.invalidation||'-')}</div>${(x.no_trade_reasons||[]).length?`<div class="small" style="margin-top:5px;color:var(--bad)"><b>No-trade:</b> ${(x.no_trade_reasons||[]).map(esc).join(' · ')}</div>`:''}</div></div>`}
function renderCandidates(){const all=((DATA||{}).quant_v6||{}).candidates||{}; const q=($('search').value||'').toUpperCase().trim(); const groups=[['ready','AL/SHORT ADAYI','good','Likidite + MTF + playbook teyidi yüksek adaylar'],['watch','TEYİT/İZLE','blue','Kurulum var; giriş için ek teyit bekleniyor'],['market_radar','MARKET RADAR','','Taranan evrenden en iyi gözlem listesi; READY/WATCH değildir'],['risk','RİSK','warn','Pozisyon küçültme, hedge veya bekleme gerektiren adaylar'],['avoid','UZAK DUR','bad','No-trade filtresine takılan veya bozulmuş adaylar']]; $('candidates').innerHTML=groups.map(([key,label,cls,desc])=>{const items=all[key]||[]; const rows=q?items.filter(x=>String(x.pair||'').toUpperCase().includes(q)):items; const open=!!OPEN_GROUPS[key]||!!q; const cid=key==='ready'?'nReady':key==='watch'?'nWatch':key==='risk'?'nRisk':key==='market_radar'?'nMarket':'nAvoid'; return `<div class="accordion ${open?'open':''}"><button class="accordion-head" onclick="toggleGroup('${key}')"><span><span class="accordion-title">${esc(label)} <span id="${cid}">(${items.length})</span></span><span class="small">${esc(desc)}</span></span><span class="accordion-count"><span>${rows.length} / ${items.length}</span><span>${open?'▲':'▼'}</span></span></button><div class="accordion-body">${open?(rows.map(x=>candidateCard(x,key)).join('')||'<div class="item small">Bu kategori için eşleşen aday yok.</div>'):'<div class="small">Liste kapalı. Açmak için başlığa tıkla.</div>'}</div></div>`}).join('')}
function renderPairQuick(data){const c=(data||{}).candidate||{},m=c.metrics||{},p=c.playbook||{},plan=c.trade_plan||{},conf=c.confidence||{},posi=positioningOf(c); const warn=(data&&data.ok===false)?`<div class="item small" style="color:var(--warn);margin-bottom:10px"><b>Uyarı:</b> ${esc(data.error||'Canlı analiz yerine cache/fallback gösterildi.')}</div>`:''; $('pairQuickResult').innerHTML=warn+`<div class="candidate"><div class="rowhead"><div><div class="pair"><button class="linkpair" onclick="openPairModal('${esc(c.pair||data.pair)}','${esc(data.exchange||c.exchange||exchangeValue())}','${esc(data.quote_asset||c.quote_asset||inferQuoteAsset(c.pair||data.pair))}')">${esc(c.pair||data.pair)}</button></div><div class="small">${esc(p.name||'-')} · ${esc(c.status||'-')} · ${esc(data.generated_at||'')}</div></div><div class="score">${fmt(c.final_score)}</div></div><div class="tagrow">${pill('MTF '+fmt(m.mtf_harmony_score)+' '+(m.mtf_confluence_count??'-')+'/'+(m.mtf_required_count??3),Number(m.mtf_confluence_count)>=Number(m.mtf_required_count||3)?'good':'warn')}${pill('VP '+fmt(m.value_area_breakout_score),'blue')}${pill('Delta '+fmt(m.cumulative_delta_score),'blue')}${npiPills(posi)}${pill('HMM '+esc(m.hmm_regime_label||'-'),Number(m.hmm_crash_prob)>55?'warn':'blue')}${pill('GNN '+fmt(m.gnn_message_passing_score),'blue')}${pill('AI '+fmt(m.wyckoff_ai_confidence),'blue')}${pill('Conf '+fmt(conf.posterior_pct)+'%','good')}</div><div class="small" style="margin-top:8px"><b>Net Positioning:</b> ${positioningMini(posi)}</div><div class="plan">${metricBox('Entry',`${plan.entry_price_low??'-'} → ${plan.entry_price_high??'-'}`)}${metricBox('SL/TP',`SL ${fmt(plan.stop_pct)}% · TP1 ${fmt(plan.target_1_pct)}% · TP2 ${fmt(plan.target_2_pct)}%`)}${metricBox('Unit',fmt(plan.unit_pct)+'%')}${metricBox('POC',fmt(m.volume_profile_poc_distance_pct_v64,3)+'%')}</div><button class="btn primary" style="margin-top:10px" onclick="openPairModal('${esc(c.pair||data.pair)}','${esc(data.exchange||c.exchange||exchangeValue())}','${esc(data.quote_asset||c.quote_asset||inferQuoteAsset(c.pair||data.pair))}')">Ortalanmış detay sayfasını aç</button></div>`}
function setPairModalOpen(open){const modal=$('pairModal'); if(!modal)return; modal.classList.toggle('open',!!open); modal.style.display=open?'flex':'none'; document.body.classList.toggle('modal-open',!!open)}
function clearPairModalTransform(){const dlg=$('pairCaptureZone'); if(!dlg)return; dlg.classList.remove('modal-dragged'); dlg.dataset.dx='0'; dlg.dataset.dy='0'; dlg.style.transform='translate3d(0,0,0)'}
function resetPairModalLayout(){clearPairModalTransform(); const dlg=$('pairCaptureZone'); if(dlg)dlg.scrollTop=0; const modal=$('pairModal'); if(modal)modal.scrollTop=0; requestAnimationFrame(()=>window.dispatchEvent(new Event('resize')))}
function installPairModalDrag(){const header=$('pairModalHeader'),dlg=$('pairCaptureZone'),modal=$('pairModal'); if(!header||!dlg)return; if(modal&&!modal.dataset.backdropReady){modal.dataset.backdropReady='1'; modal.addEventListener('pointerdown',e=>{if(e.target===modal)closePairModal()})} if(header.dataset.dragReady)return; header.dataset.dragReady='1'; let dragging=false,startX=0,startY=0,baseX=0,baseY=0,pid=null; const isMobile=()=>window.matchMedia('(max-width:720px)').matches; header.addEventListener('pointerdown',e=>{if(isMobile())return; if(e.target.closest('button,a,input,select,textarea'))return; dragging=true; pid=e.pointerId; startX=e.clientX; startY=e.clientY; baseX=Number(dlg.dataset.dx||0); baseY=Number(dlg.dataset.dy||0); header.classList.add('dragging'); try{header.setPointerCapture(pid)}catch(_){} e.preventDefault()}); header.addEventListener('pointermove',e=>{if(!dragging)return; const dx=baseX+e.clientX-startX,dy=baseY+e.clientY-startY; dlg.dataset.dx=String(dx); dlg.dataset.dy=String(dy); dlg.classList.add('modal-dragged'); dlg.style.transform=`translate3d(${dx}px,${dy}px,0)`}); const end=e=>{if(!dragging)return; dragging=false; header.classList.remove('dragging'); try{header.releasePointerCapture(pid)}catch(_){}}; header.addEventListener('pointerup',end); header.addEventListener('pointercancel',end); window.addEventListener('resize',()=>{if(isMobile())clearPairModalTransform()},{passive:true})}
function preparePairModalLayout(){setPairModalOpen(true); installPairModalDrag(); const dlg=$('pairCaptureZone'); if(dlg)dlg.scrollTop=0; const modal=$('pairModal'); if(modal)modal.scrollTop=0; setTimeout(()=>window.dispatchEvent(new Event('resize')),60)}
function closePairModal(){setPairModalOpen(false); $('pairModalBody').innerHTML=''; resetPairModalLayout()}
async function openPairModal(pair, exchangeHint='', quoteHint=''){pair=pairArg(pair); if(!pair){return} const ex=inferPairExchange(pair,exchangeHint||exchangeValue()); const q=inferQuoteAsset(pair,quoteHint||firstQuote()); preparePairModalLayout(); $('pairModalTitle').textContent=pair; $('pairModalSub').innerHTML='<span class="spinner"></span> 15m/1h/4h/1D analiz çekiliyor · '+esc(ex)+' · '+esc(q); $('pairModalBody').innerHTML=''; try{const data=await getJSON(pairAnalysisURL(pair,ex,q)); renderPairModal(data); setTimeout(()=>resetPairModalLayout(),80); if(data && data.ok===false){toast('Pair Detail Center canlı analiz yerine güvenli fallback/cache gösterdi.')}}catch(e){$('pairModalSub').textContent='hata'; $('pairModalBody').innerHTML='<div class="item small" style="color:var(--bad)"><b>Pair Detail Center hata:</b><br>'+esc(e.message||e)+'</div>'}}
function chartSVG(chart){const arr=(chart||[]).filter(x=>Number.isFinite(Number(x.c))); if(arr.length<3)return '<div class="small" style="padding:14px">Grafik verisi yok.</div>'; const w=1000,h=260,p=18; const closes=arr.map(x=>Number(x.c)); const vols=arr.map(x=>Number(x.v)||0); const mn=Math.min(...closes),mx=Math.max(...closes); const vm=Math.max(...vols,1); const pts=closes.map((v,i)=>[p+i*(w-2*p)/Math.max(1,closes.length-1), h-p-((v-mn)/Math.max(1e-12,mx-mn))*(h-2*p-54)]); const path='M'+pts.map(x=>x[0].toFixed(1)+','+x[1].toFixed(1)).join(' L'); const bars=vols.map((v,i)=>{const x=p+i*(w-2*p)/Math.max(1,vols.length-1); const bh=(v/vm)*46; return `<rect x="${x.toFixed(1)}" y="${(h-p-bh).toFixed(1)}" width="3" height="${bh.toFixed(1)}" opacity=".35"></rect>`}).join(''); return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><defs><linearGradient id="agline" x1="0" x2="1"><stop offset="0" stop-color="var(--accent)"/><stop offset=".55" stop-color="var(--good)"/><stop offset="1" stop-color="var(--accent2)"/></linearGradient></defs><rect x="0" y="0" width="${w}" height="${h}" fill="transparent"/>${bars}<path d="${path}" fill="none" stroke="url(#agline)" stroke-width="4" vector-effect="non-scaling-stroke"/><text x="20" y="26" fill="var(--muted)" font-size="13">${fmt(mn,6)} - ${fmt(mx,6)}</text></svg>`}
function renderPairModal(data){LAST_PAIR_DETAIL=data; const c=(data||{}).candidate||{},m=c.metrics||{},p=c.playbook||{},plan=c.trade_plan||{},conf=c.confidence||{},exp=c.expectancy||{},liq=c.liquidity_gate||{},posi=positioningOf(c); $('pairModalTitle').textContent=(c.pair||data.pair||'-')+' · '+(c.status||'-'); $('pairModalSub').textContent=`${p.name||'-'} · ${data.api_base||''} · ${data.generated_at||''}`; const mtf=(data.timeframe_harmony||{}).details||[]; const warn=(data&&data.ok===false)?`<div class="item small" style="color:var(--warn);margin-bottom:10px"><b>Canlı analiz fallback:</b> ${esc(data.error||'Endpoint/market-data geçici hata verdi; güvenli cache/diagnostic gösteriliyor.')}</div>`:''; $('pairModalBody').innerHTML=warn+`<div class="pair-chart">${chartSVG(data.chart||[])}</div><div class="gaugegrid">${gauge('Final',c.final_score)}${gauge('MTF',m.mtf_harmony_score)}${gauge('Meta',c.meta_rank_score||m.meta_rank_score)}${gauge('Conf',conf.posterior_pct)}${gauge('Liq',liq.liquidity_score)}${signedGauge('NPI',posi.net_positioning_bias)}${gauge('Crowd',posi.crowding_risk)}</div><div class="detail-grid"><div class="card" style="box-shadow:none"><div class="eyebrow">Grafik + Göstergeler</div><div class="tagrow">${pill('Playbook '+esc(p.name||'-'),'blue')}${pill('VP '+fmt(m.value_area_breakout_score),'blue')}${pill('POC '+fmt(m.volume_profile_poc_distance_pct_v64,3)+'%')}${pill('CumDelta '+fmt(m.cumulative_delta_score),Number(m.cumulative_delta_score)>58?'good':'')}${pill('Enhanced spoof '+fmt(m.enhanced_spoofing_score),Number(m.enhanced_spoofing_score)>70?'warn':'')}${npiPills(posi)}${pill('HMM '+esc(m.hmm_regime_label||'-'),Number(m.hmm_crash_prob)>55?'warn':'blue')}${pill('GNN '+fmt(m.gnn_message_passing_score),'blue')}${pill('WyAI '+esc(m.wyckoff_ai_label||'-')+' '+fmt(m.wyckoff_ai_confidence),'blue')}</div>${positioningPanel(posi)}<div class="mini-table"><table><thead><tr><th>TF</th><th>Bull</th><th>Bear</th><th>Yön</th><th>VP</th></tr></thead><tbody>${mtf.map(t=>`<tr><td>${esc(t.timeframe)}</td><td>${fmt(t.bull_score)}</td><td>${fmt(t.bear_score)}</td><td>${esc(t.direction)}</td><td>${fmt(t.vp_breakout)}</td></tr>`).join('')||'<tr><td colspan="5">MTF detayı yok</td></tr>'}</tbody></table></div>${llmBridge(data)}</div><div class="card" style="box-shadow:none"><div class="eyebrow">Trade Plan</div><div class="plan" style="grid-template-columns:1fr 1fr">${metricBox('Entry',`${plan.entry_price_low??'-'} → ${plan.entry_price_high??'-'}`)}${metricBox('Stop',`${plan.stop_price??'-'} · ${fmt(plan.stop_pct)}%`)}${metricBox('TP1/TP2',`${plan.target_1_price??'-'} / ${plan.target_2_price??'-'}`)}${metricBox('Unit',fmt(plan.unit_pct)+'%')}</div><div class="small" style="margin-top:10px"><b>Teyit:</b> ${(plan.confirmations||[]).map(esc).join(' · ')||'-'}</div><div class="small" style="margin-top:8px"><b>İptal:</b> ${esc(plan.invalidation||'-')}</div><div class="small" style="margin-top:8px"><b>No-trade:</b> ${(c.no_trade_reasons||[]).map(esc).join(' · ')||'-'}</div></div></div>`}
function gauge(label,value){return `<div class="gauge"><b>${esc(label)}</b><div class="num">${fmt(value)}</div><div class="bar"><span style="width:${Math.max(0,Math.min(100,Number(value)||0))}%"></span></div></div>`}
function renderAlerts(){const a=((DATA||{}).quant_v6||{}).alerts||[]; $('alerts').innerHTML=a.slice(0,12).map(x=>{const p=pairArg(x.pair||'');return `<div class="item"><div class="rowhead"><button class="linkpair" onclick="openPairModal('${p}')">L${esc(x.level)} · ${esc(p||'-')}</button>${pill(x.type,x.severity==='danger'?'bad':x.severity==='warning'?'warn':x.severity==='positive'?'good':'blue')}</div><div class="small">${esc(x.message)}</div></div>`}).join('')||'<div class="item small">Alarm yok.</div>'}
function renderPlaybooks(){const rows=((((DATA||{}).quant_v6||{}).playbooks||{}).summary)||[]; $('playbooks').innerHTML=`<table><thead><tr><th>Playbook</th><th>Adet</th><th>Ready</th><th>Avg</th><th>Exp</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${esc(r.name)}</td><td>${r.count}</td><td>${r.ready_count}</td><td>${fmt(r.avg_score)}</td><td>${fmt(r.avg_expectancy_r,2)}R</td></tr>`).join('')||'<tr><td colspan="5">Veri yok</td></tr>'}</tbody></table>`}
function renderWyckoff(){const w=(((DATA||{}).quant_v6||{}).wyckoff_intelligence)||{}; const ev=w.events||{}, st=w.strategies||{}; $('wyPhase').textContent=w.current_phase||'-'; $('wyStrength').textContent=fmt(w.strength_score); $('wySummary').textContent=`Spring ${ev.spring_detected||0} · SOS ${ev.sos_detected||0} · UTAD ${ev.utad_detected||0} · SOW ${ev.sow_detected||0}`; $('wyEvents').innerHTML=pill('Spring '+(ev.spring_detected||0),'good')+pill('SOS '+(ev.sos_detected||0),'good')+pill('UTAD '+(ev.utad_detected||0),(ev.utad_detected||0)>0?'warn':'')+pill('SOW '+(ev.sow_detected||0),(ev.sow_detected||0)>0?'bad':'')+pill('Phase '+esc(w.current_phase||'-'),'blue'); const rows=Object.entries(st).map(([k,v])=>({key:k,...v})); $('wyStrategies').innerHTML=`<table><thead><tr><th>Strateji</th><th>Aday</th><th>Ready</th><th>Güç</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${esc(r.name||r.key)}</td><td>${r.count||0}</td><td>${r.ready_count||0}</td><td>${fmt(r.avg_strength)}</td></tr>`).join('')||'<tr><td colspan="4">Veri yok</td></tr>'}</tbody></table>`; const vp=w.volume_profile||{}, ob=w.order_block||{}; $('wyVolume').innerHTML=`POC uzaklığı ort: <b>${fmt(vp.avg_abs_poc_distance_pct,3)}%</b><br/>${esc(vp.summary||'')}`; $('wyOrderBlock').innerHTML=`Direnç skoru ort: <b>${fmt(ob.avg_resistance_score)}</b><br/>${esc(ob.summary||'')}`; $('wyTop').innerHTML=((w.top_wyckoff_candidates||[]).slice(0,10).map(x=>pairChip(x.pair,(x.playbook||'').includes('Distribution')?'warn':'blue',fmt(x.strength))).join(''))||'<span class="small">Wyckoff adayı yok.</span>'}
function renderAdvancedQuant(){const a=(((DATA||{}).quant_v6||{}).advanced_quant_intelligence)||{}; const h=a.hjb_market_making||{}, r=a.hidden_regime||{}, i=a.information_theory||{}, q=(a.quantum_portfolio||{}), mtf=a.multi_timeframe_harmony||{}, vp=a.volume_profile||{}, d=a.order_flow_delta||{}, hmm=a.hmm_regime||{}, gnn=a.gnn_order_flow||{}, ll=a.lead_lag||{}, wai=a.wyckoff_ai_transformer||{}, meta=a.meta_learner_rerank||{}, npi=a.net_positioning||(((DATA||{}).quant_v6||{}).market_positioning_intelligence)||{}; $('aqScore').textContent=fmt(i.avg_information_edge); $('aqSummary').textContent=a.note||'Advanced quant verisi bekleniyor.'; $('aqTags').innerHTML=pill('MTF '+fmt(mtf.avg_harmony_score),'blue')+pill('ValueArea '+fmt(vp.avg_value_area_breakout),'blue')+pill('Delta '+fmt(d.avg_cumulative_delta),'blue')+pill('NPI '+(Number(npi.avg_net_positioning_bias)>0?'+':'')+fmt(npi.avg_net_positioning_bias),Number(npi.avg_crowding_risk)>65?'warn':'blue')+pill('HMM crash '+fmt(hmm.avg_crash_prob),Number(hmm.avg_crash_prob)>55?'warn':'')+pill('GNN '+fmt(gnn.avg_message_passing),'blue')+pill('Meta '+fmt(meta.avg_meta_rank_score),'good')+pill('QUBO '+((q.selected_pairs||[]).length||0),'good'); $('aqHjb').innerHTML=`Inventory risk: <b>${fmt(h.avg_inventory_risk)}</b><br/>MTF harmony: <b>${fmt(mtf.avg_harmony_score)}</b><br/>Meta rank: <b>${fmt(meta.avg_meta_rank_score)}</b>`; const dist=hmm.distribution||r.current_distribution||{}; $('aqRegime').innerHTML=`HMM bull: <b>${fmt(hmm.avg_bull_prob)}</b> · crash: <b>${fmt(hmm.avg_crash_prob)}</b><br/>Latent score: <b>${fmt(r.avg_latent_score)}</b><br/>${Object.entries(dist).map(([k,v])=>esc(k)+': '+v).join('<br/>')}`; const leaders=(vp.value_area_breakout_pairs||[]).slice(0,5).map(x=>pairChip(x,'blue')).join(''); $('aqInfo').innerHTML=`TE+Granger: <b>${fmt(ll.avg_te_granger_hybrid)}</b> · Granger: <b>${fmt(ll.avg_granger)}</b><br/>MI: <b>${fmt(i.avg_mutual_info)}</b> · Entropy: <b>${fmt(i.avg_entropy_penalty)}</b><br/>Value-area pairs:<br/>${leaders||'-'}`; $('aqGraph').innerHTML=`GNN message: <b>${fmt(gnn.avg_message_passing)}</b><br/>Hidden clusters: <b>${fmt(gnn.avg_hidden_liquidity_clusters)}</b><br/>Enhanced spoof: <b>${fmt(d.enhanced_spoofing_avg)}</b><br/>Wyckoff AI conf: <b>${fmt(wai.avg_confidence)}</b>`; if($('aqNpi')){$('aqNpi').innerHTML=`Avg bias: <b>${Number(npi.avg_net_positioning_bias)>0?'+':''}${fmt(npi.avg_net_positioning_bias)}</b><br/>Crowding: <b>${fmt(npi.avg_crowding_risk)}</b><br/>Coverage: <b>${fmt(npi.derivatives_coverage_pct)}%</b><br/>${esc(npi.note||'NPI bekleniyor.')}`;} const sq=(npi.squeeze_watch||[]).slice(0,8).map(x=>pairChip(x.pair,Number(x.bias)>0?'warn':'good',`${fmt(x.bias)}/${fmt(x.crowding)}`)).join(''); $('aqQubo').innerHTML=((q.selected_pairs||[]).slice(0,14).map(x=>pairChip(x,'good',String((q.weights||{})[x]??'')+'%')).join(''))+(sq?`<div class="tagrow" style="margin-top:8px"><span class="pill warn">NPI squeeze watch</span>${sq}</div>`:'')||'<span class="small">QUBO seçimi yok.</span>'}
function renderWatchlist(){const w=(((DATA||{}).quant_v6||{}).watchlist_plan)||{}; $('watchlist').innerHTML=`<div class="small">${esc(w.note||'Watchlist bekleniyor.')}</div><div class="tagrow">${(w.pairs||[]).slice(0,28).map(x=>pairChip(x,'blue')).join('')}</div><div class="small" style="margin-top:9px">WS: ${esc((w.channels||[]).join(', '))}</div>`}
function renderFunnelTable(){const q=((DATA||{}).quant_v6)||{}, f=q.funnel||{}, ds=q.direct_scan||{}, tot=q.candidate_bucket_counts_total||{}; $('funnelTable').innerHTML=`<table><tbody><tr><td>Source</td><td>${esc(exchangeLabel(ds.exchange_selected||ds.exchange||exchangeValue()))}</td></tr><tr><td>Full USDT mode</td><td>${esc(ds.full_market_usdt_mode??(Number($('maxPairs')?$('maxPairs').value:0)<=0))}</td></tr><tr><td>Tickers received</td><td>${ds.tickers_received_before_filters||ds.tickers_received||0}</td></tr><tr><td>Eligible USDT after filters</td><td>${ds.universe_pairs_after_filters||ds.stage1_universe_passed||f.universe||0}</td></tr><tr><td>Fast/ticker analyzed</td><td>${ds.fast_census_analyzed_pairs||ds.stage2_fast_analyzed||f.fast_scan_passed||0}</td></tr><tr><td>Candle enriched</td><td>${ds.technical_candle_analyzed||ds.fast_candle_analyzed_pairs||0}</td></tr><tr><td>Deep LOB analyzed</td><td>${ds.deep_orderbook_analyzed_pairs||ds.stage3_orderbook_analyzed||f.deep_scan_analyzed||0}</td></tr><tr><td>Strategy assigned</td><td>${f.strategy_assigned||0}</td></tr><tr><td>Ready / Watch / Risk / Avoid</td><td>${tot.ready??f.ready??0} / ${tot.watch??f.watch??0} / ${tot.risk??0} / ${tot.avoid??f.avoid??0}</td></tr><tr><td>Note</td><td>${esc(q.full_market_scan_note||ds.full_market_not_deep_limit||'max_pairs=6000 full USDT universe; deep_limit only caps heavy enrichment.')}</td></tr></tbody></table>`}
function themeLabel(v){return ({pearl:'Pearl Light',executive:'Executive Navy',arctic:'Arctic Mint',sandstone:'Sandstone Pro',carbon:'Carbon Azure'})[v]||'Pearl Light'}
function setTheme(v){const allowed=['pearl','executive','arctic','sandstone','carbon']; if(!allowed.includes(v)) v='pearl'; document.body.dataset.theme=v; try{localStorage.setItem('astrogate_theme',v)}catch(e){} if($('themeName'))$('themeName').textContent=themeLabel(v)}
function cycleTheme(){const themes=['pearl','executive','arctic','sandstone','carbon']; const cur=document.body.dataset.theme||'pearl'; setTheme(themes[(themes.indexOf(cur)+1+themes.length)%themes.length])}
(function init(){ let saved='pearl'; try{saved=localStorage.getItem('astrogate_theme')||'pearl'}catch(e){} if(!['pearl','executive','arctic','sandstone','carbon'].includes(saved)) saved='pearl'; setTheme(saved); $('profile').value=DEFAULT_PROFILE||'conservative'; profileChanged(); exchangeChanged(); updateMarketScanInfo(); })();
</script>
</body>
</html>
"""


def _token_required_html(token: str) -> str:
    return f"""
    <!doctype html><meta charset='utf-8'><title>AstroGate Token Gerekli</title>
    <body style='font-family:system-ui;background:#05060f;color:#f4f8ff;padding:32px'>
    <h1>Tokenli Cloudflare linki gerekli</h1>
    <p>Bu Colab portalı public tünelde token ile korunuyor. Notebook 6. hücresindeki <code>/portal?token=...</code> linkini kullan.</p>
    <p style='color:#98a8c8'>Yerel Colab iframe için 5. hücredeki tokenli bağlantı da kullanılabilir.</p>
    </body>
    """


@APP.get("/portal", response_class=HTMLResponse)
def portal_index(request: Request) -> HTMLResponse:
    token = str(getattr(gate, "COLAB_API_TOKEN", "") or os.environ.get("COLAB_API_TOKEN", ""))
    if token and not _portal_authorized(request):
        return HTMLResponse(_token_required_html(token), status_code=401)
    html = PORTAL_HTML.replace("__COLAB_API_TOKEN__", token).replace("__DEFAULT_RISK_PROFILE__", _default_risk_profile())
    response = HTMLResponse(html)
    if token:
        response.set_cookie("colab_api_token", token, httponly=False, samesite="lax")
    return response


@APP.get("/api/portal/summary")
def api_portal_summary(
    risk_profile: Optional[str] = Query(default=None),
    min_score: Optional[float] = Query(default=None, ge=40, le=95),
    max_hazard: Optional[float] = Query(default=None, ge=20, le=95),
    min_liquidity: Optional[float] = Query(default=None, ge=0, le=100),
) -> JSONResponse:
    return JSONResponse(build_portal_summary(risk_profile=risk_profile, min_score=min_score, max_hazard=max_hazard, min_liquidity=min_liquidity))


@APP.get("/api/portal/strategy.csv")
def api_portal_strategy_csv(
    risk_profile: Optional[str] = Query(default=None),
    min_score: Optional[float] = Query(default=None, ge=40, le=95),
    max_hazard: Optional[float] = Query(default=None, ge=20, le=95),
    min_liquidity: Optional[float] = Query(default=None, ge=0, le=100),
) -> Response:
    payload = build_portal_summary(risk_profile=risk_profile, min_score=min_score, max_hazard=max_hazard, min_liquidity=min_liquidity)
    csv_text = qv6.candidates_to_csv(payload.get("quant_v6") or {})
    return Response(csv_text, media_type="text/csv; charset=utf-8", headers={"Content-Disposition": "attachment; filename=astrogate_strategy_v6.csv"})


@APP.get("/api/quant-v6/snapshot.csv")
def api_quant_v6_csv(
    risk_profile: Optional[str] = Query(default=None),
    min_score: Optional[float] = Query(default=None, ge=40, le=95),
    max_hazard: Optional[float] = Query(default=None, ge=20, le=95),
    min_liquidity: Optional[float] = Query(default=None, ge=0, le=100),
) -> Response:
    cached = qv6.get_cached_direct_scan().get("payload")
    payload = cached or (build_portal_summary(risk_profile=risk_profile, min_score=min_score, max_hazard=max_hazard, min_liquidity=min_liquidity).get("quant_v6") or {})
    csv_text = qv6.candidates_to_csv(payload)
    return Response(csv_text, media_type="text/csv; charset=utf-8", headers={"Content-Disposition": "attachment; filename=astrogate_quant_v6_snapshot.csv"})


@APP.post("/api/quant-v6/direct-scan")
async def api_quant_v6_direct_scan(request: Request) -> JSONResponse:
    started = time.time()
    try:
        body = await request.json()
    except Exception:
        body = {}
    body = body or {}
    cfg = _load_json(CONFIG_PATH)
    exchange = qv6.normalize_direct_exchange(body.get("exchange") or cfg.get("ASTROGATE_QUANT_V6_EXCHANGE") or "okx")
    quote_assets = body.get("quote_assets") or cfg.get("ASTROGATE_QUANT_V6_QUOTE_ASSETS") or (["TRY", "USDT"] if exchange == "binance_tr" else ["USDT"])
    intervals = body.get("intervals") or ["1h"]
    if not isinstance(intervals, list):
        intervals = ["1h"]
    intervals = [str(x) for x in intervals if str(x) in {"15m", "1h", "4h", "1d"}][:4] or ["15m", "1h", "4h", "1d"]
    try:
        max_pairs = int(clamp(safe_float(body.get("max_pairs"), safe_float(cfg.get("ASTROGATE_QUANT_V6_MAX_PAIRS"), 6000)), 1, 6000))
        deep_limit = int(clamp(safe_float(body.get("deep_limit"), safe_float(cfg.get("ASTROGATE_QUANT_V6_DEEP_LIMIT"), 0)), 0, 500))
        if "candle_enrich_limit" in body:
            os.environ["ASTROGATE_FULLMARKET_CANDLE_ENRICH_LIMIT"] = str(int(clamp(safe_float(body.get("candle_enrich_limit"), 0), 0, 240)))
        if max_pairs >= 1000:
            body["include_orderbook"] = False
        payload = qv6.run_direct_quant_scan(
            max_pairs=max_pairs,
            deep_limit=deep_limit,
            min_quote_volume=safe_float(body.get("min_quote_volume"), safe_float(cfg.get("ASTROGATE_QUANT_V6_MIN_QUOTE_VOLUME"), 0)),
            risk_profile=str(body.get("risk_profile") or _default_risk_profile()),
            min_score=body.get("min_score"),
            max_hazard=body.get("max_hazard"),
            min_liquidity=body.get("min_liquidity"),
            intervals=intervals,
            candle_limit=int(clamp(safe_float(body.get("candle_limit"), 120), 60, 180)),
            include_orderbook=bool(body.get("include_orderbook", False)),
            workers=int(clamp(safe_float(body.get("workers"), 6), 1, 8)),
            exchange=exchange,
            quote_assets=qv6.normalize_quote_assets(quote_assets, exchange),
        )
        return JSONResponse(payload)
    except Exception as exc:
        tb = traceback.format_exc(limit=6)
        try:
            Path("quant_v6_direct_scan_error.log").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        error_payload = {
            "ok": False,
            "version": getattr(qv6, "VERSION", "v6"),
            "source": f"direct_{exchange}_public_rest_error",
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "error": str(exc),
            "error_type": exc.__class__.__name__,
            "trace_tail": tb[-2200:],
            "candidates": {"prime_setups": [], "early_reversals": [], "defensive_watch": [], "no_trade": []},
            "regime": {"label": "DATA ERROR", "summary": "Direct scan veri alımı tamamlanamadı; endpoint/limit/log bilgisi döndürüldü."},
            "direct_scan": {
                "exchange": exchange,
                "quote_assets": list(qv6.normalize_quote_assets(quote_assets, exchange)),
                "duration_sec": round(time.time() - started, 2),
                "stage1_universe_passed": 0,
                "stage2_fast_analyzed": 0,
                "stage3_orderbook_analyzed": 0,
                "intervals": intervals,
                "paper_only": True,
                "log_file": "quant_v6_direct_scan_error.log",
                "hint": "Bölüm 10 loglarını veya bu dosyayı kontrol et; Bölüm 8 artık HTTP 500 yerine bu JSON tanısını döndürür.",
            },
        }
        return JSONResponse(error_payload, status_code=200)



@APP.get("/api/quant-v6/pair-analysis")
def api_quant_v6_pair_analysis(
    pair: str = Query(default="BTC_USDT"),
    risk_profile: Optional[str] = Query(default=None),
    include_orderbook: bool = Query(default=True),
    exchange: str = Query(default=""),
    quote_asset: Optional[str] = Query(default=None),
) -> JSONResponse:
    started = time.time()
    exchange_id, quote, clean_pair = _infer_pair_context(pair, exchange, quote_asset)
    try:
        payload = qv6.analyze_pair_direct(
            pair=clean_pair,
            risk_profile=str(risk_profile or _default_risk_profile()),
            intervals=("15m", "1h", "4h", "1d"),
            candle_limit=220,
            include_orderbook=include_orderbook,
            exchange=exchange_id,
            quote_asset=quote,
        )
        payload.setdefault("ok", True)
        payload.setdefault("data_mode", "live_direct_pair_analysis")
        payload.setdefault("duration_sec", round(time.time() - started, 2))
        return JSONResponse(_json_safe_payload(payload), status_code=200)
    except Exception as exc:
        tb = traceback.format_exc(limit=8)
        reason = f"Pair detail canlı analiz alınamadı: {exc.__class__.__name__}: {str(exc)[:360]}"
        try:
            Path("pair_detail_center_error.log").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        payload = _pair_analysis_fallback_payload(clean_pair, exchange_id, quote, reason, tb)
        payload["duration_sec"] = round(time.time() - started, 2)
        return JSONResponse(_json_safe_payload(payload), status_code=200)


PAIR_DETAIL_HTML = r"""
<!doctype html><html lang="tr"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/><title>AstroGate Pair Detail · Pro UI</title>
<style>:root{color-scheme:light;--bg:#f7f8fb;--panel:#ffffff;--panel2:#f8fafc;--panel3:#eef2f7;--text:#111827;--muted:#475569;--line:#d9e2ee;--accent:#0f766e;--accent2:#2563eb;--good:#15803d;--warn:#b45309;--bad:#be123c;--blue:#1d4ed8;--accent-ink:#ecfeff;--shadow:0 18px 34px rgba(15,23,42,.10)}*{box-sizing:border-box}body{margin:0;min-height:100vh;background:linear-gradient(135deg,var(--bg),#edf2f7);font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:var(--text);line-height:1.45}.center-page{max-width:1220px;margin:0 auto;padding:24px;min-height:100vh;display:grid;align-items:center}.card{background:var(--panel);border:1px solid var(--line);border-radius:26px;padding:20px;box-shadow:var(--shadow)}.rowhead{display:flex;justify-content:space-between;gap:12px;align-items:flex-start}.eyebrow{text-transform:uppercase;color:var(--accent);font-size:11px;letter-spacing:1.25px;font-weight:950}.small{color:var(--muted);font-size:13px}.btn{border:1px solid var(--line);background:var(--panel2);color:var(--text);padding:10px 12px;border-radius:13px;text-decoration:none;cursor:pointer;font-weight:850}.pill{display:inline-flex;border:1px solid var(--line);border-radius:999px;padding:6px 9px;color:var(--muted);font-size:12px;font-weight:850;margin:3px;background:var(--panel2)}.pill.good{color:var(--good);border-color:color-mix(in srgb,var(--good) 42%,var(--line))}.pill.warn{color:var(--warn);border-color:color-mix(in srgb,var(--warn) 42%,var(--line))}.pill.blue{color:var(--blue);border-color:color-mix(in srgb,var(--blue) 42%,var(--line))}.score{font-size:42px;font-weight:950;color:var(--accent);letter-spacing:-1px}.chart{height:330px;border:1px solid var(--line);border-radius:18px;background:var(--panel2);overflow:hidden;margin-top:14px}.chart svg{width:100%;height:100%;display:block}.grid{display:grid;grid-template-columns:1.1fr .9fr;gap:14px;margin-top:14px}.gaugegrid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:9px;margin-top:12px}.gauge{border:1px solid var(--line);border-radius:16px;padding:10px;background:var(--panel2)}.gauge .num{font-size:24px;font-weight:950;color:var(--accent)}.bar{height:9px;background:var(--panel3);border-radius:999px;overflow:hidden;margin:8px 0}.bar span{display:block;height:100%;background:linear-gradient(90deg,var(--accent),var(--good),var(--accent2));width:0}.box{border:1px solid var(--line);border-radius:15px;padding:12px;background:var(--panel2);margin-bottom:9px}.box b{display:block;color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px}.mini-table{max-height:280px;overflow:auto;border:1px solid var(--line);border-radius:14px;margin-top:10px}table{width:100%;border-collapse:collapse}td,th{padding:9px;border-bottom:1px solid var(--line);font-size:13px;text-align:left}th{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.5px}@media(max-width:900px){.grid,.gaugegrid{grid-template-columns:1fr}.center-page{display:block;padding:12px}.card{border-radius:18px}.rowhead{flex-direction:column}}</style></head>
<body><div class="center-page"><div class="card"><div class="rowhead"><div><div class="eyebrow">AstroGate Centered Pair Detail</div><h1 id="title">__PAIR__</h1><div id="sub" class="small">Yükleniyor...</div></div><div><a class="btn" href="/portal?token=__TOKEN__">Portala dön</a></div></div><div id="body"><div class="small">Analiz çekiliyor...</div></div></div></div>
<script>const TOKEN="__TOKEN__",PAIR="__PAIR__",EXCHANGE="__EXCHANGE__";const $=id=>document.getElementById(id);const esc=s=>String(s??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));const fmt=(v,d=1)=>Number.isFinite(Number(v))?Number(v).toFixed(d):'-';function pill(t,c=''){return `<span class="pill ${c}">${esc(t)}</span>`}function box(a,b){return `<div class="box"><b>${esc(a)}</b><div>${b}</div></div>`}function gauge(label,value){return `<div class="gauge"><b>${esc(label)}</b><div class="num">${fmt(value)}</div><div class="bar"><span style="width:${Math.max(0,Math.min(100,Number(value)||0))}%"></span></div></div>`}function signedGauge(label,value){const v=Number(value)||0;return `<div class="gauge"><b>${esc(label)}</b><div class="num">${v>0?'+':''}${fmt(v)}</div><div class="bar"><span style="width:${Math.max(0,Math.min(100,Math.abs(v)))}%"></span></div></div>`}function posOf(c){const p=(c||{}).positioning||{},m=(c||{}).metrics||{};return Object.keys(p).length?p:{net_positioning_bias:m.net_positioning_bias,positioning_regime_label:m.positioning_regime_label||m.positioning_regime,crowding_risk:m.crowding_risk,positioning_confidence:m.positioning_confidence,oi_change_1h_pct:m.oi_change_1h_pct,funding_bps:m.funding_bps,basis_pct:m.basis_pct,taker_flow_skew:m.taker_flow_skew,source:m.positioning_source||'spot_flow_proxy'}}function npiBox(p){return `<div class="box"><b>Net Positioning</b>Bias ${Number(p.net_positioning_bias)>0?'+':''}${fmt(p.net_positioning_bias)} · Crowd ${fmt(p.crowding_risk)}<br/>${esc(p.positioning_regime_label||'-')} · Conf ${fmt(p.positioning_confidence)}<br/>OI 1h ${fmt(p.oi_change_1h_pct,3)}% · Funding ${fmt(p.funding_bps,4)} bps · Basis ${fmt(p.basis_pct,4)}%<br/>Taker skew ${fmt(p.taker_flow_skew)} · Source ${esc(p.source||'-')}</div>`}async function get(){const q=PAIR.includes('_')?PAIR.split('_').pop():(EXCHANGE==='binance_tr'?'TRY':'USDT');const r=await fetch('/api/quant-v6/pair-analysis?pair='+encodeURIComponent(PAIR)+'&risk_profile=balanced&exchange='+encodeURIComponent(EXCHANGE)+'&quote_asset='+encodeURIComponent(q),{headers:{'X-Colab-API-Token':TOKEN}});if(!r.ok)throw new Error(await r.text());return await r.json()}function chartSVG(chart){const arr=(chart||[]).filter(x=>Number.isFinite(Number(x.c)));if(arr.length<3)return '<div class="small" style="padding:14px">Grafik verisi yok.</div>';const w=1000,h=300,p=18;const closes=arr.map(x=>Number(x.c)),vols=arr.map(x=>Number(x.v)||0);const mn=Math.min(...closes),mx=Math.max(...closes),vm=Math.max(...vols,1);const pts=closes.map((v,i)=>[p+i*(w-2*p)/Math.max(1,closes.length-1),h-p-((v-mn)/Math.max(1e-12,mx-mn))*(h-2*p-58)]);const path='M'+pts.map(x=>x[0].toFixed(1)+','+x[1].toFixed(1)).join(' L');const bars=vols.map((v,i)=>{const x=p+i*(w-2*p)/Math.max(1,vols.length-1);const bh=(v/vm)*50;return `<rect x="${x.toFixed(1)}" y="${(h-p-bh).toFixed(1)}" width="3" height="${bh.toFixed(1)}" opacity=".35"></rect>`}).join('');return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><defs><linearGradient id="line" x1="0" x2="1"><stop offset="0" stop-color="var(--accent)"/><stop offset=".6" stop-color="var(--good)"/><stop offset="1" stop-color="var(--accent2)"/></linearGradient></defs>${bars}<path d="${path}" fill="none" stroke="url(#line)" stroke-width="4" vector-effect="non-scaling-stroke"/><text x="20" y="26" fill="var(--muted)" font-size="13">${fmt(mn,6)} - ${fmt(mx,6)}</text></svg>`}function render(data){const c=data.candidate||{},m=c.metrics||{},p=c.playbook||{},plan=c.trade_plan||{},conf=c.confidence||{},liq=c.liquidity_gate||{},pos=posOf(c),mtf=(data.timeframe_harmony||{}).details||[];$('title').textContent=(c.pair||PAIR)+' · '+(c.status||'-');$('sub').textContent=(p.name||'-')+' · '+(data.generated_at||'');$('body').innerHTML=`<div class="score">${fmt(c.final_score)}</div><div>${pill('MTF '+fmt(m.mtf_harmony_score)+' '+(m.mtf_confluence_count??'-')+'/'+(m.mtf_required_count??3),Number(m.mtf_confluence_count)>=Number(m.mtf_required_count||3)?'good':'warn')}${pill('Meta '+fmt(c.meta_rank_score||m.meta_rank_score),'blue')}${pill('Conf '+fmt(conf.posterior_pct)+'%','good')}${pill('VP '+fmt(m.value_area_breakout_score),'blue')}${pill('Delta '+fmt(m.cumulative_delta_score),'blue')}${pill('HMM '+(m.hmm_regime_label||'-'),Number(m.hmm_crash_prob)>55?'warn':'blue')}${pill('GNN '+fmt(m.gnn_message_passing_score),'blue')}${pill('WyAI '+(m.wyckoff_ai_label||'-')+' '+fmt(m.wyckoff_ai_confidence),'blue')}</div><div class="chart">${chartSVG(data.chart||[])}</div><div class="gaugegrid">${gauge('Final',c.final_score)}${gauge('MTF',m.mtf_harmony_score)}${gauge('Meta',c.meta_rank_score||m.meta_rank_score)}${gauge('Liq',liq.liquidity_score)}${gauge('Hazard',m.hazard_score)}${signedGauge('NPI',pos.net_positioning_bias)}${gauge('Crowd',pos.crowding_risk)}</div><div class="grid"><div>${npiBox(pos)}${box('Trade Plan',`Entry ${plan.entry_price_low??'-'} → ${plan.entry_price_high??'-'}<br/>Stop ${plan.stop_price??'-'} / ${fmt(plan.stop_pct)}%<br/>TP1 ${plan.target_1_price??'-'} / TP2 ${plan.target_2_price??'-'}<br/>Unit ${fmt(plan.unit_pct)}%`)}${box('Teyit',(plan.confirmations||[]).map(esc).join(' · ')||'-')}${box('İptal',esc(plan.invalidation||'-'))}</div><div><div class="mini-table"><table><thead><tr><th>TF</th><th>Bull</th><th>Bear</th><th>Yön</th><th>VP</th></tr></thead><tbody>${mtf.map(t=>`<tr><td>${esc(t.timeframe)}</td><td>${fmt(t.bull_score)}</td><td>${fmt(t.bear_score)}</td><td>${esc(t.direction)}</td><td>${fmt(t.vp_breakout)}</td></tr>`).join('')||'<tr><td colspan="5">MTF detayı yok</td></tr>'}</tbody></table></div>${box('No Trade Intelligence',(c.no_trade_reasons||[]).map(esc).join(' · ')||'-')}</div></div>`}get().then(render).catch(e=>{$('sub').textContent='hata';$('body').innerHTML='<div class="small" style="color:var(--bad)">'+esc(e.message||e)+'</div>'})</script></body></html>
"""


@APP.get("/portal/pair/{pair}", response_class=HTMLResponse)
def portal_pair_detail(pair: str, request: Request, exchange: str = Query(default=""), quote_asset: Optional[str] = Query(default=None)) -> HTMLResponse:
    token = str(getattr(gate, "COLAB_API_TOKEN", "") or os.environ.get("COLAB_API_TOKEN", ""))
    if token and not _portal_authorized(request):
        return HTMLResponse(_token_required_html(token), status_code=401)
    clean_exchange, clean_quote, clean_pair = _infer_pair_context(pair or "BTC_USDT", exchange, quote_asset)
    html = PAIR_DETAIL_HTML.replace("__TOKEN__", token).replace("__PAIR__", clean_pair).replace("__EXCHANGE__", clean_exchange)
    return HTMLResponse(html)


@APP.get("/api/quant-v6/cache")
def api_quant_v6_cache() -> JSONResponse:
    return JSONResponse(qv6.get_cached_direct_scan())


@APP.get("/api/quant-v6/watchlist")
def api_quant_v6_watchlist() -> JSONResponse:
    cached = qv6.get_cached_direct_scan().get("payload")
    if not cached:
        cached = build_portal_summary().get("quant_v6") or {}
    return JSONResponse((cached.get("watchlist_plan") or {}))


@APP.post("/api/quant-v6/paper-plan")
async def api_quant_v6_paper_plan(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = {}
    pair = str((body or {}).get("pair") or "").upper().strip()
    note = str((body or {}).get("note") or "")
    cached = qv6.get_cached_direct_scan().get("payload") or build_portal_summary().get("quant_v6") or {}
    candidates = []
    for items in (cached.get("candidates") or {}).values():
        candidates.extend(items or [])
    selected = next((c for c in candidates if str(c.get("pair") or "").upper() == pair), None)
    if not selected:
        return JSONResponse({"ok": False, "error": "Aday bulunamadı", "pair": pair}, status_code=404)
    plan = qv6.create_paper_plan(selected, note=note)
    return JSONResponse({"ok": True, "plan": plan})



@APP.get("/api/portal/health")
def api_portal_health() -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "portal": "AstroGate Adaptive Quant Terminal",
        "version": qv6.VERSION,
        "scanner_health": scanner_health(),
        "direct_scan_cache": {k: v for k, v in qv6.get_cached_direct_scan().items() if k != "payload"},
        "colab_test_mode": bool(getattr(gate, "COLAB_TEST_MODE", True)),
        "live_order_locked": bool(getattr(gate, "COLAB_TEST_MODE", True) and not getattr(gate, "COLAB_ALLOW_LIVE_TRADING", False)),
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(APP, host="0.0.0.0", port=PORT, log_level="info", proxy_headers=True, forwarded_allow_ips="*")
