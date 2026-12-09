# OSHA Corpus Data Audit

## 1. Corpus Overview and Chunks per Section

- **Total chunks:** 701

| Section | Section Title | Chunks |
| :--- | :--- | ---: |
| 1904.0 | § 1904.0 Purpose. | 2 |
| 1904.1 | § 1904.1 Partial exemption for employers with 10 or fewer employees. | 6 |
| 1904.10 | § 1904.10 Recording criteria for cases involving occupational hearing loss. | 12 |
| 1904.11 | § 1904.11 Recording criteria for work-related tuberculosis cases. | 7 |
| 1904.13-1904.28 | §§ 1904.13-1904.28 [Reserved] | 1 |
| 1904.2 | § 1904.2 Partial exemption for establishments in certain industries. | 9 |
| 1904.29 | § 1904.29 Forms. | 21 |
| 1904.3 | § 1904.3 Keeping records for more than one agency. | 1 |
| 1904.30 | § 1904.30 Multiple business establishments. | 8 |
| 1904.31 | § 1904.31 Covered employees. | 6 |
| 1904.32 | § 1904.32 Annual summary. | 19 |
| 1904.33 | § 1904.33 Retention and updating. | 5 |
| 1904.34 | § 1904.34 Change in business ownership. | 1 |
| 1904.35 | § 1904.35 Employee involvement. | 23 |
| 1904.36 | § 1904.36 Prohibition against discrimination. | 1 |
| 1904.37 | § 1904.37 State recordkeeping regulations. | 7 |
| 1904.38 | § 1904.38 Variances from the recordkeeping rule. | 23 |
| 1904.39 | § 1904.39 Reporting fatalities, hospitalizations, amputations, and losses of an eye as a result of work-related incidents to OSHA. | 27 |
| 1904.4 | § 1904.4 Recording criteria. | 11 |
| 1904.40 | § 1904.40 Providing records to government representatives. | 7 |
| 1904.41 | § 1904.41 Electronic submission of Employer Identification Number (EIN) and injury and illness records to OSHA. | 21 |
| 1904.42 | § 1904.42 Requests from the Bureau of Labor Statistics for data. | 6 |
| 1904.43 | § 1904.43 Summary and posting of the 2001 data. | 13 |
| 1904.44 | § 1904.44 Retention and updating of old forms. | 1 |
| 1904.45 | § 1904.45 OMB control numbers under the Paperwork Reduction Act | 1 |
| 1904.46 | § 1904.46 Definitions. | 15 |
| 1904.5 | § 1904.5 Determination of work-relatedness. | 14 |
| 1904.6 | § 1904.6 Determination of new cases. | 7 |
| 1904.7 | § 1904.7 General recording criteria. | 60 |
| 1904.8 | § 1904.8 Recording criteria for needlestick and sharps injuries. | 10 |
| 1904.9 | § 1904.9 Recording criteria for cases involving medical removal under OSHA standards. | 5 |
| 1910.132 | § 1910.132 General requirements. | 36 |
| 1910.147 | § 1910.147 The control of hazardous energy (lockout/tagout). | 134 |
| 1910.178 | § 1910.178 Powered industrial trucks. | 181 |
| **Total** | | **701** |

## 2. Continuation Chunks and Unique Citations

- **Continuation chunks (`is_continuation: true`):** 37
- **Unique citations:** 671

## 3. Text Length Distribution (Characters)

| Metric | Characters |
| :--- | ---: |
| Min | 58 |
| Median | 243 |
| 95th percentile | 650 |
| Max | 1701 |

## 4. Extreme Chunk Lengths

- **Chunks shorter than 60 characters:** 1
  - `29 CFR 1904.29(b)`
- **Chunks longer than 3000 characters:** 0
  - None

## 5. Repeated Citations

- **Citations appearing more than once:** 14
- **First 10 repeated citations:**
  - `29 CFR 1910.132(d)(1)(iii)` (2 chunks)
  - `29 CFR 1910.132(h)(7)` (2 chunks)
  - `29 CFR 1910.147(a)(2)(ii)(B)` (2 chunks)
  - `29 CFR 1910.147(b)` (15 chunks)
  - `29 CFR 1910.147(c)(4)(i)` (2 chunks)
  - `29 CFR 1910.147(f)(4)` (2 chunks)
  - `29 CFR 1910.178(c)(2)(iv)` (3 chunks)
  - `29 CFR 1910.178(m)(11)` (2 chunks)
  - `29 CFR 1904.0` (2 chunks)
  - `29 CFR 1904.5(b)(6)` (2 chunks)

## 6. Effective Dates and Source URL Prefixes

- **Effective date(s):** `2026-12-03`
- **Distinct source URL prefixes:**
  - `https://www.ecfr.gov/current/title-29/`

## 7. How the corpus was built

- **Source:** eCFR (ecfr.gov)
- **Standards covered:** 29 CFR 1910.132, 1910.147, 1910.178 and Part 1904
- **Granularity:** Paragraph-level chunks

## 8. Known issues

- 1 chunk under 60 characters may lack context.
- 14 citations appear more than once across 701 total chunks (671 unique citations), including 37 continuation chunks.
