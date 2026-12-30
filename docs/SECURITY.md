# Security & Privacy Policy — HealthRAG AI

## Privacy & PHI Guarantee

- **Public Data Only:** All 7 documents in `data/manifest.json` are public federal reports published by the U.S. Department of Health and Human Services Office of Inspector General (`oig.hhs.gov`).
- **Zero PHI:** The application does not collect, store, or process patient records or Protected Health Information (PHI).
- **Disclaimer:** All outputs include an educational research disclaimer stating that the tool is not medical, billing, or legal advice.

## Application Security Controls

1. **Prompt Injection Defense:** `rag.detect_prompt_injection()` and `AskRequest.strip_and_validate_question()` reject instruction-override and secret-exfiltration patterns (`HTTP 422` / `400`). Retrieved context is isolated inside `<context>...</context>` XML delimiters and treated strictly as untrusted data.
2. **XSS-Safe Frontend Rendering:** `static/index.html` escapes all HTML characters (`&`, `<`, `>`, `"`, `'`) before rendering Markdown formatting or clickable citation pills.
3. **API Rate Limiting & Payload Caps:** `api.py` enforces a sliding-window per-IP rate limit (`RATE_LIMIT_PER_MINUTE=60` -> `429 Too Many Requests` + `Retry-After`) and a `16 KB` request body limit (`413 Content Too Large`).
4. **Security Headers & CORS:** Responses include `X-Content-Type-Options: nosniff` and `X-Frame-Options: SAMEORIGIN`; CORS is restricted to `ALLOWED_ORIGINS` without credentials.
5. **Secret Management & CI Scanning:** `.gitignore` excludes `.env`; `.github/workflows/ci.yml` fails the build if Anthropic, Gemini, or Groq key patterns appear anywhere in tracked files.
