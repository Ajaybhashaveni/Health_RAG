# Evaluation Results — `HealthRAG AI` (`healthcare-policy-rag`)

- **Run timestamp:** 2026-12-30 17:41:29 UTC
- **Mode:** Retrieval-only (no LLM API key configured)
- **Retrieval pipeline:** `hybrid_bm25_rrf_rerank`
- **Indexed chunks:** 454
- **Top-K:** 5
- **Dataset:** 25 questions (20 answerable, 5 unanswerable)

## Summary Metrics

| Metric | Value |
| --- | --- |
| **Retrieval Hit Rate@5 (exact file + page)** | 19/20 (95.0%) |
| **Retrieval Hit Rate@5 (document file only)** | 20/20 (100.0%) |
| **Mean Reciprocal Rank (MRR@5)** | 0.8333 |
| **Avg Retrieval Latency** | 2722.24 ms |
| **Citation Accuracy** | Pending (no LLM API key configured) |
| **Unsupported-Answer Rate** | Pending (no LLM API key configured) |
| **Avg End-to-End Latency** | Pending (no LLM API key configured) |

## Per-Question Breakdown

| ID | Answerable | Expected Source & Page | Top-3 Retrieved | Hit@5 (Exact) | RR | Latency (ms) | Citation / Refusal |
| --- | :---: | --- | --- | :---: | :---: | :---: | --- |
| Q01 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.3 | `oig-ma-prior-auth-denials-2022.pdf` p.3, `oig-ma-prior-auth-denials-2022.pdf` p.16, `oig-ma-prior-auth-denials-2022.pdf` p.5 | PASS | 1.00 | 7969.3 | Pending API key |
| Q02 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.4 | `oig-ma-prior-auth-denials-2022.pdf` p.35, `oig-ma-prior-auth-denials-2022.pdf` p.13, `oig-ma-prior-auth-denials-2022.pdf` p.2 | FILE_ONLY | 0.00 | 1786.7 | Pending API key |
| Q03 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.4 | `oig-ma-prior-auth-denials-2022.pdf` p.5, `oig-ma-prior-auth-denials-2022.pdf` p.18, `oig-ma-prior-auth-denials-2022.pdf` p.4 | PASS | 0.33 | 1693.8 | Pending API key |
| Q04 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.8 | `oig-ma-prior-auth-denials-2022.pdf` p.57, `oig-ma-prior-auth-denials-2022.pdf` p.8, `oig-ma-prior-auth-denials-2022.pdf` p.57 | PASS | 0.50 | 1686.1 | Pending API key |
| Q05 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.10 | `oig-ma-prior-auth-denials-2022.pdf` p.10, `oig-ma-prior-auth-denials-2022.pdf` p.28, `oig-ma-prior-auth-denials-2022.pdf` p.31 | PASS | 1.00 | 1684.3 | Pending API key |
| Q06 | Yes | `oig-em-coding-improper-payments-2014.pdf`, p.6 | `oig-em-coding-improper-payments-2014.pdf` p.6, `oig-em-coding-trends-2014.pdf` p.6, `oig-em-coding-trends-2014.pdf` p.6 | PASS | 1.00 | 1705.7 | Pending API key |
| Q07 | Yes | `oig-em-coding-improper-payments-2014.pdf`, p.9 | `oig-em-coding-improper-payments-2014.pdf` p.9, `oig-em-coding-improper-payments-2014.pdf` p.28, `oig-em-coding-improper-payments-2014.pdf` p.12 | PASS | 1.00 | 1725.3 | Pending API key |
| Q08 | Yes | `oig-em-coding-improper-payments-2014.pdf`, p.11 | `oig-em-coding-improper-payments-2014.pdf` p.11, `oig-em-coding-improper-payments-2014.pdf` p.16, `oig-em-coding-improper-payments-2014.pdf` p.13 | PASS | 1.00 | 1718.1 | Pending API key |
| Q09 | Yes | `oig-em-coding-trends-2014.pdf`, p.5 | `oig-em-coding-trends-2014.pdf` p.5, `oig-em-coding-trends-2014.pdf` p.19, `oig-em-coding-trends-2014.pdf` p.2 | PASS | 1.00 | 1981.1 | Pending API key |
| Q10 | Yes | `oig-em-coding-trends-2014.pdf`, p.11 | `oig-em-coding-trends-2014.pdf` p.11, `oig-em-coding-trends-2014.pdf` p.10, `oig-em-coding-trends-2014.pdf` p.15 | PASS | 1.00 | 2605.0 | Pending API key |
| Q11 | Yes | `oig-em-coding-trends-2014.pdf`, p.11 | `oig-em-coding-trends-2014.pdf` p.11, `oig-em-coding-trends-2014.pdf` p.11, `oig-em-coding-trends-2014.pdf` p.16 | PASS | 1.00 | 2788.0 | Pending API key |
| Q12 | Yes | `oig-psychotherapy-telehealth-a092103021.pdf`, p.11 | `oig-psychotherapy-telehealth-a092103021.pdf` p.11, `oig-psychotherapy-telehealth-a092103021.pdf` p.20, `oig-psychotherapy-telehealth-a092103021.pdf` p.21 | PASS | 1.00 | 2929.9 | Pending API key |
| Q13 | Yes | `oig-psychotherapy-telehealth-a092103021.pdf`, p.12 | `oig-psychotherapy-telehealth-a092103021.pdf` p.45, `oig-psychotherapy-telehealth-a092103021.pdf` p.32, `oig-psychotherapy-telehealth-a092103021.pdf` p.12 | PASS | 0.33 | 2699.2 | Pending API key |
| Q14 | Yes | `oig-telehealth-audit-a051600058.pdf`, p.4 | `oig-telehealth-audit-a051600058.pdf` p.4, `oig-telehealth-audit-a051600058.pdf` p.11, `oig-telehealth-audit-a051600058.pdf` p.16 | PASS | 1.00 | 2847.3 | Pending API key |
| Q15 | Yes | `oig-telehealth-audit-a051600058.pdf`, p.9 | `oig-telehealth-audit-a051600058.pdf` p.9, `oig-telehealth-audit-a051600058.pdf` p.4, `oig-telehealth-audit-a051600058.pdf` p.7 | PASS | 1.00 | 2852.3 | Pending API key |
| Q16 | Yes | `oig-telehealth-audit-a051600058.pdf`, p.9 | `oig-telehealth-audit-a051600058.pdf` p.16, `oig-telehealth-audit-a051600058.pdf` p.9, `oig-telehealth-audit-a051600058.pdf` p.19 | PASS | 0.50 | 2750.1 | Pending API key |
| Q17 | Yes | `oig-telehealth-program-integrity-2022.pdf`, p.5 | `oig-telehealth-program-integrity-2022.pdf` p.5, `oig-telehealth-program-integrity-2022.pdf` p.1, `oig-telehealth-program-integrity-2022.pdf` p.1 | PASS | 1.00 | 2812.8 | Pending API key |
| Q18 | Yes | `oig-telehealth-program-integrity-2022.pdf`, p.6 | `oig-telehealth-program-integrity-2022.pdf` p.6, `oig-telehealth-program-integrity-2022.pdf` p.2, `oig-telehealth-program-integrity-2022.pdf` p.15 | PASS | 1.00 | 2957.5 | Pending API key |
| Q19 | Yes | `oig-telehealth-utilization-2022.pdf`, p.2 | `oig-telehealth-utilization-2022.pdf` p.2, `oig-telehealth-utilization-2022.pdf` p.8, `oig-telehealth-utilization-2022.pdf` p.16 | PASS | 1.00 | 2956.8 | Pending API key |
| Q20 | Yes | `oig-telehealth-utilization-2022.pdf`, p.9 | `oig-telehealth-utilization-2022.pdf` p.9, `oig-telehealth-utilization-2022.pdf` p.8, `oig-telehealth-utilization-2022.pdf` p.3 | PASS | 1.00 | 2786.3 | Pending API key |
| Q21 | No | — (unanswerable) | `oig-em-coding-trends-2014.pdf` p.4, `oig-psychotherapy-telehealth-a092103021.pdf` p.27, `oig-telehealth-audit-a051600058.pdf` p.9 | — | — | 2900.5 | Pending API key |
| Q22 | No | — (unanswerable) | `oig-ma-prior-auth-denials-2022.pdf` p.8, `oig-ma-prior-auth-denials-2022.pdf` p.13, `oig-ma-prior-auth-denials-2022.pdf` p.18 | — | — | 3059.2 | Pending API key |
| Q23 | No | — (unanswerable) | `oig-psychotherapy-telehealth-a092103021.pdf` p.32, `oig-em-coding-improper-payments-2014.pdf` p.8, `oig-psychotherapy-telehealth-a092103021.pdf` p.47 | — | — | 2937.8 | Pending API key |
| Q24 | No | — (unanswerable) | `oig-em-coding-trends-2014.pdf` p.14, `oig-telehealth-audit-a051600058.pdf` p.2, `oig-telehealth-program-integrity-2022.pdf` p.31 | — | — | 3083.8 | Pending API key |
| Q25 | No | — (unanswerable) | `oig-psychotherapy-telehealth-a092103021.pdf` p.9, `oig-em-coding-improper-payments-2014.pdf` p.7, `oig-psychotherapy-telehealth-a092103021.pdf` p.54 | — | — | 3138.9 | Pending API key |
