# Report outline (ACL-style, under 10 pages; check how references and Section A count)

Audience: Ayamra (hospital leaders who want to *understand* it) and the grader. Explain plainly before technically.

Page 1 must carry the GitHub link. Result slots stay "TBD" until a row in experiments/log.md or a file in evidence/ exists.

| Section | Answers | Page budget | Owner | Result slots |
|---|---|---|---|---|
| Abstract + intro (problem, Ayamra, our answer in 3 lines) | all | 0.75 | Nana | TBD headline WER. Skeleton: report/sections/01-abstract-intro.md |
| 2. Background: what RNNs are, RNN/CTC for speech | Q1 | 1.25 | Perfect | none. Draft: report/sections/02-q1-rnns.md |
| 3. RNNs vs other approaches (related work, pros/cons) | Q2 | 1.5 | Opei | Skeleton: report/sections/03-q2-rnn-vs-alternatives.md. TBD comparison table. Argument to use: domain shift, benchmark scores don't transfer (AfriSpeech-200 Table 4; see learnings/models.md) |
| 4. Recommendation and why | Q3 | 1 | Elise | TBD. Skeleton: report/sections/04-q3-recommendation.md |
| 5. Approach and implementation (data, models, demo) | Q4 | 2 | Elise, Perfect, Nana | TBD dataset stats (from card). Skeleton: report/sections/05-approach-implementation.md |
| 6. Evaluation and results (WER, per-accent, errors) | Q2, Q4 | 2 | Opei | TBD WER table, TBD error examples. Skeleton: report/sections/06-evaluation-results.md |
| 7. Limits, failure cases, clinical risk | Q3, Q4 | 0.5 | all | TBD. Skeleton: report/sections/07-limits-clinical-risk.md |
| 8. Conclusion | all | 0.25 | Nana | Skeleton: report/sections/08-conclusion.md |

Page budget above is a draft; the total must be rechecked against the ACL template when the PDF is built.

Integrator checks (every claim vs evidence, per section): report/integrator-checks.md
