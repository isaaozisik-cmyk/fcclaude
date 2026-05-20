# AstroGate v6.6.2 patch notes

- OKX is now visible in the sidebar, topbar quick actions, and main direct-scan control panel.
- Default direct scan source is Auto fallback with OKX selectable; quote defaults to USDT.
- `max_pairs = 0` is treated as full filtered USDT spot universe.
- `deep_limit` only limits heavy orderbook/LOB enrichment; it does not limit market universe discovery.
- Direct scan diagnostics now expose ticker count, eligible filtered universe, candle-analyzed rows, deep LOB rows, and full-market CSV row count.
- Full-market CSV uses `market_scan_candidates`, not only strict READY/WATCH display buckets.
