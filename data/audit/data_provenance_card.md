# Amazon Reviews 2023 — Auditable Dataset & Provenance Card

- **Source**: Amazon Reviews 2023 (McAuley Lab, UCSD)
- **Citation**: Hou, Y., Li, J., He, Z., Yan, A., Chen, X. and McAuley, J. (2024) Bridging Language and Items for Retrieval and Recommendation. arXiv:2403.03952.
- **Access Timestamp (UTC)**: `2026-11-02T18:20:11.260141+00:00`
- **Licence & Ethics Governance**: Public academic research dataset hosted by McAuley Lab (UCSD); Amazon retains underlying review copyright; redistributed strictly as de-identified secondary research data without user/product identifiers.
- **Total Clean Balanced Sample**: **40,000** reviews (20,000 Negative / 20,000 Positive)
- **Observed Year Span**: `1999 – 2023`

## Category Streaming & Exclusion Waterfall

| Category | Streamed Raw | Drop: 3★ Neutral | Drop: Short | Drop: Contact PII | Drop: Duplicate | Quota Skipped | Retained Neg | Retained Pos | Year Span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Video Games | 40,136 | 3,223 | 1,194 | 1 | 39 | 25,679 | 5,000 | 5,000 | 1999–2023 |
| Grocery & Gourmet Food | 45,437 | 3,626 | 1,158 | 0 | 71 | 30,582 | 5,000 | 5,000 | 2006–2023 |
| Cell Phones & Accessories | 36,467 | 2,972 | 1,186 | 3 | 41 | 22,265 | 5,000 | 5,000 | 2004–2023 |
| Beauty & Personal Care | 50,404 | 4,685 | 787 | 1 | 33 | 34,898 | 5,000 | 5,000 | 2005–2023 |

## Stratified 70 / 15 / 15 Split Verification

- **Train (70%)**: 28,000 reviews
- **Validation (15%)**: 6,000 reviews
- **Test (15%)**: 6,000 reviews

## Methodological Limitations Recorded

1. Streamed directly over HTTPS without full-file download; shuffled within an in-memory buffer of 25,000 records from the beginning of each category stream (not a global uniform sample of the full multi-million category archive). Year distribution (1999-2023) is explicitly documented as a sampling boundary.
2. Star ratings (1–2★ Negative, 4–5★ Positive, 3★ excluded) act as noisy weak labels for sentiment.
3. Balanced 50/50 sampling facilitates controlled Macro-F1 comparison rather than reflecting raw e-commerce rating skew.
