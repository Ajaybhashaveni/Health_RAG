# Evaluation Results — `healthcare-policy-rag`

- **Run timestamp:** 2026-12-02 06:36:32 UTC
- **Mode:** Retrieval-only (`ANTHROPIC_API_KEY` not set)
- **Indexed chunks:** 454
- **Top-K:** 5
- **Dataset:** 25 questions (20 answerable, 5 unanswerable)

## Summary Metrics

| Metric | Value |
| --- | --- |
| **Retrieval Hit Rate@5 (exact file + page)** | 15/20 (75.0%) |
| Retrieval Hit Rate@5 (document file only) | 19/20 (95.0%) |
| **Citation Accuracy** | Pending (`ANTHROPIC_API_KEY` not set) |
| **Unsupported-Answer Rate** | Pending (`ANTHROPIC_API_KEY` not set) |

## Per-Question Breakdown

| ID | Answerable | Expected Source & Page | Top-5 Retrieved (Source, Page) | Hit@5 (Exact) | Citation / Refusal |
| --- | :---: | --- | --- | :---: | --- |
| Q01 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.3 | `oig-ma-prior-auth-denials-2022.pdf` p.2, `oig-ma-prior-auth-denials-2022.pdf` p.35, `oig-ma-prior-auth-denials-2022.pdf` p.16, ... | PASS | Pending API key |
| Q02 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.4 | `oig-ma-prior-auth-denials-2022.pdf` p.35, `oig-ma-prior-auth-denials-2022.pdf` p.59, `oig-ma-prior-auth-denials-2022.pdf` p.34, ... | FILE_ONLY | Pending API key |
| Q03 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.4 | `oig-ma-prior-auth-denials-2022.pdf` p.5, `oig-ma-prior-auth-denials-2022.pdf` p.2, `oig-ma-prior-auth-denials-2022.pdf` p.13, ... | FILE_ONLY | Pending API key |
| Q04 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.8 | `oig-ma-prior-auth-denials-2022.pdf` p.57, `oig-psychotherapy-telehealth-a092103021.pdf` p.9, `oig-ma-prior-auth-denials-2022.pdf` p.57, ... | FILE_ONLY | Pending API key |
| Q05 | Yes | `oig-ma-prior-auth-denials-2022.pdf`, p.10 | `oig-ma-prior-auth-denials-2022.pdf` p.34, `oig-em-coding-trends-2014.pdf` p.39, `oig-ma-prior-auth-denials-2022.pdf` p.30, ... | PASS | Pending API key |
| Q06 | Yes | `oig-em-coding-improper-payments-2014.pdf`, p.6 | `oig-em-coding-trends-2014.pdf` p.6, `oig-em-coding-trends-2014.pdf` p.5, `oig-em-coding-trends-2014.pdf` p.19, ... | MISS | Pending API key |
| Q07 | Yes | `oig-em-coding-improper-payments-2014.pdf`, p.9 | `oig-em-coding-improper-payments-2014.pdf` p.9, `oig-em-coding-improper-payments-2014.pdf` p.28, `oig-em-coding-trends-2014.pdf` p.31, ... | PASS | Pending API key |
| Q08 | Yes | `oig-em-coding-improper-payments-2014.pdf`, p.11 | `oig-em-coding-improper-payments-2014.pdf` p.11, `oig-em-coding-improper-payments-2014.pdf` p.16, `oig-em-coding-improper-payments-2014.pdf` p.12, ... | PASS | Pending API key |
| Q09 | Yes | `oig-em-coding-trends-2014.pdf`, p.5 | `oig-em-coding-trends-2014.pdf` p.30, `oig-em-coding-trends-2014.pdf` p.5, `oig-em-coding-trends-2014.pdf` p.31, ... | PASS | Pending API key |
| Q10 | Yes | `oig-em-coding-trends-2014.pdf`, p.11 | `oig-em-coding-trends-2014.pdf` p.10, `oig-em-coding-trends-2014.pdf` p.9, `oig-em-coding-trends-2014.pdf` p.11, ... | PASS | Pending API key |
| Q11 | Yes | `oig-em-coding-trends-2014.pdf`, p.11 | `oig-em-coding-trends-2014.pdf` p.11, `oig-em-coding-trends-2014.pdf` p.22, `oig-em-coding-trends-2014.pdf` p.11, ... | PASS | Pending API key |
| Q12 | Yes | `oig-psychotherapy-telehealth-a092103021.pdf`, p.11 | `oig-psychotherapy-telehealth-a092103021.pdf` p.11, `oig-psychotherapy-telehealth-a092103021.pdf` p.21, `oig-psychotherapy-telehealth-a092103021.pdf` p.21, ... | PASS | Pending API key |
| Q13 | Yes | `oig-psychotherapy-telehealth-a092103021.pdf`, p.12 | `oig-psychotherapy-telehealth-a092103021.pdf` p.27, `oig-psychotherapy-telehealth-a092103021.pdf` p.21, `oig-psychotherapy-telehealth-a092103021.pdf` p.22, ... | FILE_ONLY | Pending API key |
| Q14 | Yes | `oig-telehealth-audit-a051600058.pdf`, p.4 | `oig-telehealth-audit-a051600058.pdf` p.11, `oig-telehealth-audit-a051600058.pdf` p.19, `oig-telehealth-audit-a051600058.pdf` p.4, ... | PASS | Pending API key |
| Q15 | Yes | `oig-telehealth-audit-a051600058.pdf`, p.9 | `oig-telehealth-audit-a051600058.pdf` p.9, `oig-telehealth-utilization-2022.pdf` p.12, `oig-telehealth-audit-a051600058.pdf` p.19, ... | PASS | Pending API key |
| Q16 | Yes | `oig-telehealth-audit-a051600058.pdf`, p.9 | `oig-telehealth-audit-a051600058.pdf` p.16, `oig-telehealth-audit-a051600058.pdf` p.19, `oig-telehealth-audit-a051600058.pdf` p.23, ... | PASS | Pending API key |
| Q17 | Yes | `oig-telehealth-program-integrity-2022.pdf`, p.5 | `oig-telehealth-program-integrity-2022.pdf` p.12, `oig-telehealth-program-integrity-2022.pdf` p.32, `oig-telehealth-utilization-2022.pdf` p.6, ... | PASS | Pending API key |
| Q18 | Yes | `oig-telehealth-program-integrity-2022.pdf`, p.6 | `oig-telehealth-program-integrity-2022.pdf` p.33, `oig-telehealth-program-integrity-2022.pdf` p.6, `oig-telehealth-program-integrity-2022.pdf` p.15, ... | PASS | Pending API key |
| Q19 | Yes | `oig-telehealth-utilization-2022.pdf`, p.2 | `oig-telehealth-utilization-2022.pdf` p.16, `oig-telehealth-utilization-2022.pdf` p.6, `oig-telehealth-utilization-2022.pdf` p.4, ... | PASS | Pending API key |
| Q20 | Yes | `oig-telehealth-utilization-2022.pdf`, p.9 | `oig-telehealth-utilization-2022.pdf` p.9, `oig-telehealth-utilization-2022.pdf` p.4, `oig-telehealth-utilization-2022.pdf` p.8, ... | PASS | Pending API key |
| Q21 | No | — (unanswerable) | `oig-psychotherapy-telehealth-a092103021.pdf` p.26, `oig-psychotherapy-telehealth-a092103021.pdf` p.22, `oig-em-coding-improper-payments-2014.pdf` p.22, ... | — | Pending API key |
| Q22 | No | — (unanswerable) | `oig-ma-prior-auth-denials-2022.pdf` p.8, `oig-telehealth-audit-a051600058.pdf` p.22, `oig-telehealth-audit-a051600058.pdf` p.23, ... | — | Pending API key |
| Q23 | No | — (unanswerable) | `oig-em-coding-improper-payments-2014.pdf` p.8, `oig-psychotherapy-telehealth-a092103021.pdf` p.12, `oig-psychotherapy-telehealth-a092103021.pdf` p.22, ... | — | Pending API key |
| Q24 | No | — (unanswerable) | `oig-telehealth-program-integrity-2022.pdf` p.31, `oig-em-coding-improper-payments-2014.pdf` p.1, `oig-em-coding-improper-payments-2014.pdf` p.5, ... | — | Pending API key |
| Q25 | No | — (unanswerable) | `oig-em-coding-improper-payments-2014.pdf` p.7, `oig-em-coding-improper-payments-2014.pdf` p.28, `oig-em-coding-improper-payments-2014.pdf` p.7, ... | — | Pending API key |
