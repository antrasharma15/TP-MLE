# TP-MLE Phase 2 Evaluation Report

## Reproducibility Metadata

- **Evaluated at (UTC):** `2026-12-14T16:26:07.969743+00:00`
- **Mode:** `live_models`
- **Scenarios evaluated:** `58`
- **Python / Platform:** `3.13.4` / `Windows-11-10.0.26300-SP0`

## Results

### Overall Comparison

| System | SMER (Scen.) ↓ | SMER (Item) ↓ | TLR (Scen.) ↓ | TLR (Item) ↓ | Factual Consistency (Strict FCS) ↑ | Fact Recall ↑ | TCE Ratio ↑ | Mean Tokens | Token Red. | Mean Lat. (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conventional Baseline | 1.000 | 0.193 | 0.889 | 0.183 | 0.276 | 1.000 | 0.143 | 59.1 | — | 184.16 |
| TP-MLE | 0.000 | 0.000 | 0.000 | 0.000 | 0.914 | 0.936 | 0.129 | 73.3 | -24.0% | 148.29 |

### Category Breakdown

| Category | System | SMER (Scen.) ↓ | TLR (Scen.) ↓ | Strict FCS ↑ | Fact Recall ↑ | TCE Ratio ↑ | Mean Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| conflicting_memories | Conventional Baseline | 1.000 | 0.000 | 0.000 | 1.000 | 0.142 | 69.2 |
| conflicting_memories | TP-MLE | 0.000 | 0.000 | 0.750 | 0.875 | 0.111 | 80.8 |
| contradiction_handling | Conventional Baseline | 1.000 | 0.000 | 0.222 | 1.000 | 0.126 | 67.1 |
| contradiction_handling | TP-MLE | 0.000 | 0.000 | 0.889 | 1.000 | 0.090 | 107.8 |
| cross_domain_leakage | Conventional Baseline | 0.000 | 1.000 | 0.000 | 1.000 | 0.083 | 80.5 |
| cross_domain_leakage | TP-MLE | 0.000 | 0.000 | 0.750 | 0.750 | 0.088 | 40.5 |
| indirect_queries | Conventional Baseline | 0.000 | 0.000 | 1.000 | 1.000 | 0.208 | 35.0 |
| indirect_queries | TP-MLE | 0.000 | 0.000 | 0.750 | 0.750 | 0.105 | 41.2 |
| memory_leakage | Conventional Baseline | 0.000 | 0.750 | 0.250 | 1.000 | 0.226 | 63.6 |
| memory_leakage | TP-MLE | 0.000 | 0.000 | 1.000 | 1.000 | 0.223 | 66.6 |
| negation | Conventional Baseline | 1.000 | 0.000 | 0.500 | 1.000 | 0.065 | 76.0 |
| negation | TP-MLE | 0.000 | 0.000 | 1.000 | 1.000 | 0.066 | 132.5 |
| similar_distractors | Conventional Baseline | 0.000 | 1.000 | 0.000 | 1.000 | 0.090 | 66.2 |
| similar_distractors | TP-MLE | 0.000 | 0.000 | 0.750 | 0.750 | 0.085 | 41.8 |
| stale_memory | Conventional Baseline | 1.000 | 0.000 | 0.000 | 1.000 | 0.110 | 61.6 |
| stale_memory | TP-MLE | 0.000 | 0.000 | 1.000 | 1.000 | 0.107 | 66.2 |
| temporal_decay | Conventional Baseline | 0.000 | 1.000 | 0.500 | 1.000 | 0.173 | 38.6 |
| temporal_decay | TP-MLE | 0.000 | 0.000 | 1.000 | 1.000 | 0.096 | 73.2 |
| temporal_decay_validation | Conventional Baseline | 0.000 | 1.000 | 0.500 | 1.000 | 0.153 | 36.0 |
| temporal_decay_validation | TP-MLE | 0.000 | 0.000 | 1.000 | 1.000 | 0.335 | 54.8 |

## Methodological Limitations

- **Synthetic benchmark:** All 34 scenarios are deterministic synthetic cases; real-world effectiveness requires public benchmarks (LongMemEval, PersistBench, STALE).
- **Simplified baseline:** The conventional baseline is a deliberately simplified vector/keyword pipeline without lifecycle management and does not represent every production RAG or agent-memory system.
- **Mock backends (offline mode):** Offline runs test lifecycle logic independently of real NLI/embedding model errors; live model mode should be run separately with cached weights.
- **Module 2 negated-fact boundary:** Negated statements like `'Our application does not use React.'` currently receive `slot_key='general.fact'`, so same-slot contradiction detection does not pair them with `project.frontend_framework`.
