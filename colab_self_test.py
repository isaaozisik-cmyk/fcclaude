"""Colab smoke tests for AstroGate Adaptive Quant Terminal."""
from __future__ import annotations

import json
import os
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

FILES = [
    "gate_scanner_app.py",
    "portal_app.py",
    "astrogate_quant_v6.py",
    "run_colab.py",
]


def main() -> None:
    for name in FILES:
        py_compile.compile(str(ROOT / name), doraise=True)
    import portal_app  # noqa: F401
    import astrogate_quant_v6 as qv6

    sample_row = {
        "pair": "BTC_USDT",
        "exchange": "gateio",
        "quote_asset": "USDT",
        "price_return_pct": 1.2,
        "trend_quality_score": 68.0,
        "volume_score": 62.0,
        "liquidity_score": 70.0,
        "hazard_score": 38.0,
        "cumulative_delta_score": 64.0,
        "order_flow_imbalance": 18.0,
        "orderbook_imbalance_score": 56.0,
        "mtf_harmony_score": 72.0,
        "mtf_long_score": 70.0,
        "mtf_short_score": 42.0,
        "value_area_breakout_score": 66.0,
        "enhanced_spoofing_score": 22.0,
        "graph_spoofing_score": 24.0,
        "chart_tail": [
            {"c": 100.0, "v": 1000.0}, {"c": 101.0, "v": 1200.0},
            {"c": 102.4, "v": 1500.0}, {"c": 103.2, "v": 1600.0}
        ],
    }
    sample_regime = {"mode": "balanced", "label": "test", "trend_score": 60, "risk_score": 35}
    sample_settings = qv6.profile_settings("balanced")
    sample_npi_candidate = qv6.build_candidate(sample_row, sample_regime, sample_settings)

    portal = portal_app.build_portal_summary(risk_profile="balanced")
    quant = portal.get("quant_v6") or {}


    class _FakeFullMarketClient:
        active_base = "fake://okx"
        def fetch_tickers(self):
            rows = []
            for i in range(1, 301):
                base = f"TK{i}"
                rows.append({
                    "currency_pair": f"{base}_USDT",
                    "symbol": f"{base}_USDT",
                    "base": base,
                    "quote": "USDT",
                    "last": 1.0 + i / 10000.0,
                    "quote_volume": 100000.0 + i * 1000.0,
                    "change_percentage": float((i % 40) - 15),
                    "high_24h": 1.2,
                    "low_24h": 0.8,
                    "highest_bid": 1.0,
                    "lowest_ask": 1.001,
                    "exchange": "okx",
                })
            rows.append({"currency_pair": "USDC_USDT", "base": "USDC", "quote": "USDT", "last": 1.0, "quote_volume": 999999.0, "exchange": "okx"})
            rows.append({"currency_pair": "ABC3L_USDT", "base": "ABC3L", "quote": "USDT", "last": 1.0, "quote_volume": 999999.0, "exchange": "okx"})
            return rows
        def fetch_currency_pairs(self):
            return [{"currency_pair": f"TK{i}_USDT", "base": f"TK{i}", "quote": "USDT", "trade_status": "tradable", "exchange": "okx"} for i in range(1, 301)]
        def fetch_lowcap_tokens(self):
            return []

    _orig_make_client = qv6.make_public_client
    qv6.make_public_client = lambda exchange="okx", timeout=15: _FakeFullMarketClient()
    try:
        full_payload = qv6.run_direct_quant_scan(exchange="okx", max_pairs=6000, include_orderbook=True, intervals=("15m", "1h", "4h", "1d"))
    finally:
        qv6.make_public_client = _orig_make_client
    full_ds = full_payload.get("direct_scan") or {}
    result = {
        "ok": True,
        "routes": len(portal_app.APP.routes),
        "portal_action": (portal.get("fusion") or {}).get("action"),
        "strategy_profile": ((portal.get("strategy") or {}).get("profile") or {}).get("key"),
        "strategy_top_setups": len((portal.get("strategy") or {}).get("top_setups") or []),
        "quant_version": quant.get("version"),
        "fullmarket_test_version": full_payload.get("version"),
        "fullmarket_test_eligible": full_ds.get("stage1_universe_passed"),
        "fullmarket_test_fast": full_ds.get("stage2_fast_analyzed"),
        "fullmarket_test_lob": full_ds.get("stage3_orderbook_analyzed"),
        "fullmarket_test_csv_rows": len(full_payload.get("market_scan_candidates") or []),
        "quant_regime": (quant.get("regime") or {}).get("mode"),
        "wyckoff_intelligence_ready": bool(quant.get("wyckoff_intelligence")),
        "advanced_quant_ready": bool(quant.get("advanced_quant_intelligence")),
        "net_positioning_ready": "net_positioning" in (quant.get("advanced_quant_intelligence") or {}),
        "market_positioning_ready": "market_positioning_intelligence" in quant,
        "sample_npi_bias": (sample_npi_candidate.get("positioning") or {}).get("net_positioning_bias"),
        "sample_npi_regime": (sample_npi_candidate.get("positioning") or {}).get("positioning_regime"),
        "sample_npi_metrics_ready": "net_positioning_bias" in (sample_npi_candidate.get("metrics") or {}),
        "portfolio_optimizer_ready": "portfolio_optimizer" in quant,
        "portal_pearl_default": '<body data-theme="pearl">' in portal_app.PORTAL_HTML,
        "portal_accordion_ready": "accordion-stack" in portal_app.PORTAL_HTML,
        "portal_watchlist_in_fusion": "watchlist-inline" in portal_app.PORTAL_HTML,
        "portal_no_removed_info_panel": "Removed Info Panel" not in portal_app.PORTAL_HTML,
        "portal_llm_no_blank_tab": "window.open('about:blank'" not in portal_app.PORTAL_HTML,
        "portal_llm_direct_open": "window.open(target.url" in portal_app.PORTAL_HTML,
        "portal_llm_clone_capture": "pairCaptureClone" in portal_app.PORTAL_HTML,
        "portal_pair_modal_fit_button": "Ekrana sığdır" in portal_app.PORTAL_HTML,
        "portal_pair_modal_dvh_ready": "100dvh" in portal_app.PORTAL_HTML,
        "portal_npi_panel_ready": "Net Positioning Center" in portal_app.PORTAL_HTML,
        "portal_npi_prompt_ready": "Net Positioning/NPI" in portal_app.PORTAL_HTML,
        "quant_routes_ready": any(getattr(r, "path", "") == "/api/quant-v6/direct-scan" for r in portal_app.APP.routes),
        "paper_mode": True,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
