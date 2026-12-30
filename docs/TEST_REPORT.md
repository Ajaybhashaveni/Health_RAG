# Test Execution Report — HealthRAG AI

- **Date:** 2026-12-30
- **Runner:** `pytest 9.2.0` (`pytest -v --cov --cov-report=term-missing`)
- **Linter:** `ruff check` -> **All checks passed (0 errors)**
- **Total Tests Executed:** **37**
- **Passed:** **37**
- **Failed:** **0**
- **Duration:** `132.65s`

## Coverage Summary

| Module | Statements | Missed | Coverage |
| --- | :---: | :---: | :---: |
| `api.py` | 194 | 17 | 91% |
| `store.py` | 268 | 36 | 87% |
| `rag.py` | 217 | 32 | 85% |
| `download_corpus.py` | 99 | 15 | 85% |
| `ingest.py` | 122 | 19 | 84% |
| **TOTAL** | **900** | **119** | **87%** |

Target of >= 85% backend coverage **met (87%)**.
