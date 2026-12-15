# Final project brief: from Twi and accented-English consultation speech to a faithful clinical note

Status: DRAFT, proposed by Perfect 2026-12-15, team to confirm. Items marked (unverified) are not checked yet.

## 1. Where this started
- Prosit 3 (PLAN.md S1): Whisper-small zero-shot WER 0.3065 vs our own BiLSTM+CTC 1.0217 on the same 20 clips
  (experiments/log.md).
- Lecturer feedback: the RNN-from-scratch vs pretrained comparison was not apples to apples, and Group 1 fine-tuned Whisper.
- Left open in PLAN.md: C2 (fine-tuning) todo; C1 (per-accent and clinical vs general) blocked on a wider test set.
- This project closes both gaps and adds a downstream task.

## 2. Problem
Clinicians spend much of a consultation writing notes. Patients speak Twi, accented English or a mix. A speech-to-note
tool is only useful if the note is faithful: a dropped "no" or a wrong dose is worse than no note.

## 3. Research question
Does fine-tuning ASR on Ghanaian speech reduce the clinical facts lost or invented in an automatically generated note,
compared with zero-shot Whisper?

## 4. Scope
In: audio -> transcript -> structured note; every note line linked to its transcript segment; Whisper-small zero-shot vs
LoRA fine-tuned; a note generator that may only use the transcript; evaluation at ASR level and note-fact level.
Out: diagnosis or advice; translation to the patient and TTS; real patient data; a polished app.

## 5. Data
- Training: Akan/Twi speech and accented English (AfriSpeech-200). Licences and access not yet verified, see
  evidence/f0-feasibility-checks.md.
- Test set: about 15-20 role-played clinic scenarios recorded by the team in Twi, English and mixed, each with a gold
  fact list (symptoms, durations, numbers, negations, medicines). No real patients. No audio committed.

## 6. Method
1. Baseline: Whisper-small zero-shot, using our E1 WER function.
2. Fine-tune: LoRA on a free Colab T4; report hardware and seed.
3. Note generation: one fixed prompt and one LLM (to be chosen in ADR-8).
4. Stretch: flag low-confidence segments for the clinician.

## 7. Evaluation
WER and CER per language and speaker; fact recall (omissions); unsupported facts (inventions); critical errors (flipped
negation, wrong number or unit, wrong body part). Two teammates hand-score a sample and we report their agreement.
Same clips, same prompt, same metric; negative results reported.

## 8. Ethics
Hallucination in medical text; consent and privacy when recording; bias across accents and dialects; over-trust (the note
is a draft for human review). NLP-ethics literature still to find (unverified).

## 9. Literature (what we have and have not read)
- Radford et al. (2022), Whisper; Hu et al. (2021), LoRA: well-known, to be added to knowledge/reading-list.md once opened.
- Named in a teammate's slide, NOT yet read: AfriSpeech-200 (TACL 2023), AfriSpeech-Dialog (NAACL 2025), UGSpeechData
  (Data in Brief 2025).
- Still needed: clinical note generation and hallucination; NLP ethics.

## 10. Rubric mapping
Problem 10%: sections 2-3. Literature 15%: section 9. Solution and evaluation 50%: sections 6-7. Ethics 10%: section 8.
Writing 10%: 4-7 page report incl. each member's contribution. Code 5%: this repo, tests, README.

## 11. Roles (as in PLAN.md)
Data and test scenarios: Elise. Fine-tuning and note generation: Perfect. Evaluation: Opei. Report, integrator, demo: Nana.

## 12. Cut line
Must: test set, zero-shot baseline, fine-tune, note generation, fact scoring, report.
Should: mixed-language split, hand-scored agreement. Could: confidence flags, demo.

## 13. Feasibility checks (2026-12-15, search summaries only; details and sources in evidence/f0-feasibility-checks.md)
1. Twi data: about 100 h transcribed Akan reported; dataset licence NOT found. Unverified.
2. LoRA on a T4: official guide shows it for the much bigger whisper-large-v2; small should fit; untested.
3. Free LLM: official limits are in AI Studio; community numbers only. Undecided.
4. Lecturer approval: team says no longer needed (relayed, not in writing).
Everyone on the team speaks and understands Twi (stated by Perfect, 2026-12-15).
