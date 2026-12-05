# WER report (S1 comparison, C1 breakdown)

> Run 2026-12-05 on evidence/s1-whisper-small-d1.csv (log row s1-whisper-d1). D1 has one accent and one domain, so sections 2-3 have a single row: this shows the C1 limit, it is not a per-accent result.

Runs: whisper-small=evidence/s1-whisper-small-d1.csv. Same 20 clips in every run (checked).
WER from src/evaluation/wer.py with ADR-3 normalisation (numbers are NOT converted: '42' vs 'forty two' counts).
Corpus WER = all errors / all reference words in that group. Failed clips count as empty transcripts.

## 1. Main results

| model | clips | failed | N (words) | S | D | I | WER |
|---|---|---|---|---|---|---|---|
| whisper-small | 20 | 0 | 323 | 46 | 1 | 52 | 0.3065 |

## 2. WER by accent

| accent | clips | N (words) | WER whisper-small | note |
|---|---|---|---|---|
| setswana | 20 | 323 | 0.3065 |  |

## 3. WER by domain

| domain | clips | N (words) | WER whisper-small | note |
|---|---|---|---|---|
| clinical | 20 | 323 | 0.3065 |  |

## 4. Clip by clip

(only shown when exactly two models are compared)

## 5. Hardest clips (top 3 per model)

**whisper-small**

| id | accent | domain | WER | reference | hypothesis |
|---|---|---|---|---|---|
| c652e449-610e-4912-9f3c-5c34ada50661/c7e2f9c2ad413d83aa3d05f49cde0290 | setswana | clinical | 1.04 | Specimen of the uterus, cervixand adnexa shows enlarged ovarian mass arrow on one side which oncut section is solid, grey-white and firm. | The specimen of the uterus, comma, is a big sign. The nexus is used in large variant methods. On the one side, which on the card section is solid, comma, gray, underscore, white, and fem, full stone. |
| f0400f6f-0d74-4d9c-b107-fe08d4ad8cac/f48981b652cd6a154eb758686f23acb0 | setswana | clinical | 0.75 | Com pdf products 1302946g. | on PDF products 1302946G full stock. |
| 5e97e8c8-1fd1-4bc5-a738-1a0a93e6023e/fc239bcd92b2b23d8c3d7f8a2c2aa573 | setswana | clinical | 0.67 | Administer oral medications. | Administer oral medications. Full stop. |
