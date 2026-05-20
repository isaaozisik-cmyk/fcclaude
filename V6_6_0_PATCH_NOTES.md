# AstroGate v6.6.0 LOB Market Wyckoff Patch

- Adds OKX Spot public REST as an additional direct data source beside Gate.io and Binance TR.
- Defaults Quant v6 direct scan to Gate.io USDT market to avoid Binance TR HTTP 451 blocking.
- `max_pairs <= 0` means full USDT spot market scan after excluding leveraged / ETF tokens.
- Excludes bases ending in BULL, BEAR, 2L, 2S, 3L, 3S, 5L, 5S, UP, DOWN, HALF, HEDGE, MOON or ETF.
- Adds short-horizon LOB snapshot time-series collection for deep rows.
- `enhanced_spoofing_score` is populated only from LOB time-series lifecycle intensity.
- Single-snapshot liquidity skew remains visible but is report-only and has no decision penalty.
- Improves Wyckoff classification with a sequence-probabilistic classifier and supervised-ready fields.
- Adds playbook-specific quick backtests and feeds playbook expectancy into candidate scoring.
- Strengthens regime-conditional thresholds while keeping hard blocks limited to data integrity / execution failure.
