| Input | Value |
|------------|--------------------------------------------------------------------------------------------------|
| Nodes M | 10, 25, 50, 100; 80% edge, 20% cloud |
| Processing rate s_j | edge U(2,000, 8,000) MI/s; cloud U(12,000, 24,000) MI/s; drawn per seed |
| Propagation delay (base) | edge U(2, 15) ms; cloud U(30, 80) ms; drawn per seed |
| Network state | per node, changes after Exp(mean 2 s); upload and download rates drawn independently, edge U(10, 100) MB/s, cloud U(5, 40) MB/s; upload and download delays independently = base × U(0.7, 1.6) |
| Task arrivals | MMPP, rate λ × {1.6, 0.4}, sojourn Exp(mean 1 s); λ = ρ Σ s_j / 275 tasks/s |
| Load ρ | 0.45 (base); 0.70 (high-load scenarios) |
| Task demand / input / output | U(50, 500) MI / U(0.05, 2) MB / U(0.01, 0.2) MB |
| Relative deadline d_i | U(2.5, 6) × the best no-load nominal completion min_j(2 × base delay + input / r + w / s_j + output / r), r = 55 MB/s (edge) or 22.5 MB/s (cloud); clipped to [0.15, 1] s |
| Background load per node | MMPP, utilization 0.1, mean service 30 ms (exponential), rate × {2, 0}, sojourn 0.5 s |
| Telemetry period P | 0.2 s (primary); 1 or 2 s (stale); first report at a random phase U(0, P) per node |
| Telemetry delay | one value per node, U(10, 100) ms (primary) or U(100, 300) ms (stale); observation noise multiplicative Gaussian with 5% standard deviation, then floors (backlog and delays ≥ 0, rates ≥ 0.5 MB/s) |
| Miss penalty β | 1 (primary); 10 (stale and all Phase 2 scenarios); 10 in the added primary-β = 10 pilot |
| Dispatcher | serial, FIFO; overhead 0.1 ms; Risk-cache base cost 43.8 + 5.01 M µs per decision (QACA simulator v3.1.3) |
| Residual library | RR and MCT-cache on calibration seeds 101–103, every fifth decision; strata tier × age (edges 0.05, 0.2, 1 s) × backlog (edges 0.005, 0.03, 0.1, 0.3 s); support ≥ 30, fallback tier-age, then tier |
| Scenario floors | work and delays ≥ 0; transfer rates ≥ 0.5 MB/s; miss tolerance 10⁻¹² s |
| Windows | Phase 1: warm-up / measurement 10 / 30 s (10 nodes), 3 / 6 s (25–100 nodes); Phase 2: 10 / 30 s (10 nodes), 5 / 15 s (25, 50 nodes); background and network processes continue 300 s beyond the arrival window so that every run drains |
| Seeds | capture 9001–9004; pilot 9001–9010 (9001–9005 at 50 nodes); tuning 9301–9308; confirmation 9401 + |
