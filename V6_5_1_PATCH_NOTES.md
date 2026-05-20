# AstroGate v6.5.1 Bayesian Fusion Patch

Applied from the uploaded review text:

- Replaced decision hard-veto chain with Bayesian log-odds fusion.
- Kept hard blocks only for data integrity / extreme execution failures.
- Demoted snapshot spoofing to liquidity_skew soft signal; real spoofing requires LOB history.
- Added explicit microstructure reliability flags instead of silent neutral defaults.
- Added regime-conditional thresholds and dynamic min-score / hazard gates.
- Added structure-aware Wyckoff guard to avoid bull trend -> UTAD false positives.
- Added hierarchical MTF scoring, playbook-specific expectancy adjustment, HMM/proxy labelling, counterfactual explanations and CSV columns.

Paper-only / no live order execution remains unchanged.
