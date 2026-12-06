# Our journey, A to Z

The story of how we built this, in plain words: what we tried, what went wrong, and what we did about it.
Status lives in PLAN.md and numbers in experiments/log.md; this file is the *why* and the *how it went*.

**How to add an entry** (every teammate's AI does this at the end of a session with real progress):
- Heading: `### YYYY-MM-DD · <Name> (<Role>) · <short title>`. Roles as in PLAN.md: Data, Models, Evaluation, Demo.
- A few sentences, like telling a friend: what we did, what went wrong, what we did about it, what we learned.
- Append at the bottom. Never rewrite someone else's entry.

---

### 2026-11-19 · Perfect (Models) · Understanding the job before touching code
Ayamra, a network of African hospitals, wants doctors to dictate notes. A consultant told them to use RNNs and the
AfriSpeech-200 dataset. Our job is to check that advice, not just follow it. So before any code, we wrote the ask and a
mental model of speech recognition (sound → features → encoder → letters → text) into `knowledge/understanding.md`.
Prosit 2 taught us we lose time keeping status in three places and writing the report last, so this time we set up one
plan file, a decision log, and a report outline with empty "TBD" result slots from day one.

### 2026-11-19 · Perfect (Models) · Splitting the work
We split by area: data (Elise), models (Perfect), evaluation (Opei), demo (Nana), each with a backup. The first draft
put Perfect on the frontend, but this is an NLP course, so she moved to the core models work. Every task got a fallback
input (a fake CSV for the WER code, a stub model for the demo) so nobody is stuck waiting for someone else.

### 2026-11-21 · Perfect (Models) · The brief beats our template
We started from a general prompt used for earlier Prosits. It assumed things this Prosit doesn't have, like a separate
"Section A" topic list. We went back to the PDF and made it the only source of requirements.

### 2026-11-21 · Perfect (Models) · First push, wrong GitHub account
The first push failed with "permission denied": the laptop had a different GitHub account saved. SSH keys for the
right personal account already existed, so we pointed the repo at those and it worked. Lesson: check who git thinks
you are before pushing.

### 2026-11-24 · Opei (Evaluation) · Our own WER scorer
Opei built a word error rate scorer we can explain line by line, with hand-worked tests and a cross-check against the
`jiwer` library. It runs on a fake CSV, so it didn't have to wait for real data. Perfect re-ran the tests: 18 passed.

### 2026-11-24 · Nana (Demo) · Making the demo safe before making it smart
Nana built the demo's input checks before any real model: no file, empty file, not audio, silence, too long, wrong
sample rate, model crash, out of memory. Every transcript carries a warning that a clinician must check it, because a
wrong drug name or dose can hurt a patient. Perfect re-ran the tests: 19 passed.

### 2026-11-24 · Perfect (Models) · Viva questions: from rule to help
We went back and forth: mandatory, then optional. We settled on this: after each task the AI offers 5 viva questions
*with* answers, so teammates who didn't build that part can study them too, marked "AI draft" until a human checks them.

### 2026-11-24 · Elise (Data) · The official dataset needed an application
The official dataset, `intronhealth/afrispeech-200`, requires applying for access and waiting, and we didn't have
that time. In class the lecturer agreed we could use a public copy, `evie-8/afrispeech-200`. Elise listened to clips in
the Hugging Face viewer and picked a pilot: a clinical clip in a Setswana accent starting "rickets in growing children".
*(Written by Perfect's AI from Elise's notes; Elise, add to or correct this.)*

### 2026-12-01 · Perfect (Models) · Choosing the model from evidence, not memory
We read the AfriSpeech-200 paper (Olatunji et al., 2023). Its Table 4 changed our thinking: wav2vec2-large-960h gets
6% of words wrong on American audiobooks but 72% on African accented speech; Whisper-small goes from 17% to 39%. Every
model does worse on clinical than on general speech. A famous benchmark score doesn't tell you how a model will do for
Ayamra's doctors (domain shift). We proposed (ADR-1): Whisper-small used as-is, against our own small RNN (LSTM + CTC),
the consultant's approach, on the same clips with the same WER code.

### 2026-12-01 · Perfect (Models) · Writing Q1: what are RNNs?
We drafted the RNN section with a tiny worked example (a sound at step 1 fades: 0.462 → 0.354 → 0.276), why plain
RNNs forget (vanishing gradients), how LSTMs fix it, and how RNN + CTC turns audio into text. Each source was confirmed
to exist from its abstract; we still have to read the full papers.

### 2026-12-01 · Perfect (Models) · The lecturer asks: what models, what architecture, what strategy?
Our answer: we test the consultant's advice instead of assuming it. A pretrained transformer (Whisper-small) against
our own small RNN, same clips, same scorer, overall and clinical vs general; fine-tune if time allows.

### 2026-12-01 · Perfect (Models) · Getting one clip out of a huge dataset
Harder than expected. The laptop's disk was 98% full, so downloading even the `dev` part (~2.8 GB) was out. The usual
"streaming" loader hung for 6+ minutes, so we stopped it. Hugging Face's online search said its index was "still
loading". What worked: the data is stored as Parquet files, which let you read one column at a time. We read only the
small text columns of the 6 `dev` files (~2.7 minutes), found the clip and its exact ID, and confirmed the real column
names and that no access token is needed. The clip: "rickets in growing children 2.", Setswana, clinical, 4.1 seconds.
Then we wrote `src/models/transcribe.py`, which downloads only the small chunk holding that clip, runs the model and
writes a CSV for Opei's scorer. 42 tests passed.

### 2026-12-01 · Perfect (Models) · Our first real number, and a surprise
Whisper-small heard "Rickets in growing children too, full stop." The reference was "rickets in growing children 2."
That's a WER of 0.60 (3 errors in 5 words), but every medical word was right. The speaker said the number "two" and
said the full stop out loud, the way people dictate. So the errors come from how dictation gets written down, not
from accents or medical words. That's a real requirement for Ayamra: turn spoken punctuation and numbers into
written form. The first run took 5.4 minutes, almost all of it downloading the 927 MB model.

Meanwhile Opei, covering for Nana whose laptop broke, had built the real demo page, a shared Whisper adapter and an
evaluation runner, and ran Whisper on his own voice in Colab. He hit the same number problem. So we threw away our
own copy of the Whisper code and used his adapter, so the demo, M2 and the RNN comparison all use identical
settings. We re-ran the clip with the team's pinned library versions: exactly the same transcript and WER. And once
the model was downloaded, transcribing on the laptop CPU took only 14 seconds. It's one clip, so it proves the
pipeline works, not how good the model is.

### 2026-12-01 · Perfect (Models) · Whisper on 20 real clips: 31%, but a third of that isn't hearing
We ran Whisper-small on the 20 test clips: 44 seconds on the laptop, nothing crashed, WER 0.31. Then we read every
clip side by side with its reference, and the number started telling a story. Some "errors" were the speaker saying
"comma" and "full stop" out loud. Some were the reference being broken ("Ifneeded"), while Whisper wrote the right
"If needed". Taking those out, the hearing error is closer to 21%. But the real mistakes are the scary kind for a
hospital: "suppository" heard as "supervisory", "metastases" as "matters". We kept 0.31 as the official number and
saved the 21% as a labelled diagnostic, because changing the scoring rules is the team's decision (ADR-3), not ours.
### 2026-12-01 · Perfect (Models, covering Data for Elise) · Building the 20-clip test set, and finding cracks in the "answers"
My next task (the RNN vs Whisper comparison) was waiting on Elise's 20-clip test set, so I stepped in and left her a
note to review it. We reused the trick from M2: read only the text of the dataset, pick clips, then download just the
small pieces holding those clips. There were 146 clinical Setswana clips to choose from; we took 20 with a fixed seed
(42) so anyone gets the same 20. It took 3 minutes and 7 MB.

Then we looked closer, and two things worried us. All 20 clips come from only 4 people, so our results will describe
4 speakers, not "Setswana speakers". And the "correct answer" transcripts themselves have mistakes: words glued
together like "Ifneeded" and "andinfiltrates", and one that is just junk ("Com pdf products 1302946g."). That means a
model that hears perfectly can still be marked wrong, for every model we test. It also may explain the strange "2."
in our pilot clip. We didn't quietly fix the answers; we wrote it down and passed the decision to Opei, who owns how we
score.

### 2026-12-04 · Perfect (Models) · Building our own RNN
With report, slides and code due Sunday, we wrote the small RNN the consultant suggested: sound becomes 80 numbers
every 10 ms, a two-way LSTM reads them, and CTC turns its letter guesses into text. We made it impossible for the 20
test clips to slip into training, after finding one of their ids in the training data. The first try on real data
died on a network timeout, so we made downloads retry; the second try went end to end on a handful of clips. That
only proves the plumbing. The real training happens on Colab. We also started a dated lessons file, because
approving work is not the same as understanding it.
### 2026-12-04 · Nana (Demo; Integrator) · Checking the first real numbers, and signing off the test set
With my laptop broken, Opei is covering my demo work, so I took on the report integrator job: checking that every
claim and number has something real behind it. Earlier in the week I set up one empty file per report section and
checked Perfect's Q1 draft. The maths was right, but some sentences had no citation, and one talked about our RNN as if
it already existed.

This session I checked the first real results. I recomputed the scores from the saved files with our own scoring
code, and they matched the log exactly (whisper-small on the 20 test clips: evidence/s1-whisper-small-d1.csv). The
numbers were fine; the risk is in how we describe them. The test set is small and narrow (one accent label, clinical
speech only, four speakers). One clip causes about a quarter of all the errors. And the doctors say punctuation out
loud, which the model sometimes writes as "coma" or "full stone", so the "drop spoken punctuation" check misses some of
it. I wrote all of this up as issues for the owners rather than changing their files.

Elise asked me to review her D1 check. She wrote her own script and got the same 20 clips in the same order as
Perfect's. I confirmed the file fingerprint and the clip list myself, approved her PR and merged it, so the test set is
now officially reviewed. What I learned: matching numbers is the easy part. The hard part is making sure a sentence in
the report claims no more than those numbers can carry.

### 2026-12-05 · Opei (Evaluation, covering Demo) · Demo accepts phone and browser audio formats
When I tried the demo with my own recordings, only some files worked. The reason was simple: the input checks read
audio with soundfile, which knows WAV, FLAC, OGG and MP3 but not M4A (phone voice notes) or WEBM (browser recordings).
We now try soundfile first and, only if it fails, let ffmpeg convert the file to WAV, then run exactly the same checks
as before. The page says when a file was converted, and if ffmpeg is missing it says that instead of a vague error.
What I learned: a "format" is really two things, the container (.m4a) and the codec inside it (AAC), and one free
tool, ffmpeg, handles nearly all of them.

### 2026-12-05 · Perfect (Models) · The RNN's answer
We ran our small RNN on Colab and tested it on the same 20 clips as Whisper. It got more things wrong than there are
words: no transcript was usable, although some words sounded right on the page. Its practice error kept falling while
its error on unseen clips barely moved. Perfect listened to four clips: two of Whisper's medical mistakes were real,
one ("loop" or "lube") we could not tell by ear, so we stopped counting it as proof. The official dataset turned out
to carry a non-commercial licence, which we now state next to the transcripts. Lesson: a very bad result is still a
result, as long as we say exactly what it is a result about.

### 2026-12-05 · Opei (Evaluation, covering Demo) · Slides in the repo
The 10-minute talk deck is now in slides/, so the whole team presents from the same file and the GitHub link on
slide 1 can be checked against the brief. Uploading it to Canvas is still a separate step.

### 2026-12-06 · Nana (Demo; Integrator) · Sources we cite, and a script for the demo video
Reviewing the final report (v7), I found twelve papers we cite that nobody had recorded reading, while a table
caption said each number was "checked against its paper". My AI could not reach the paper websites from its
session, so instead of guessing we listed all twelve in the reading list as "check it exists", with what each one
supports and who should check it. Comparing Elise's Q3 with v7 also showed that a figure she had left out on purpose
(Whisper's 680,000 hours) had come back without her knowing, so that goes into my review.

With the presentation two days away, the bigger worry was the live demo failing. I wrote a step-by-step script for
Opei to record a short video with the real Whisper model: a clean clip, a clip where "suppository" becomes
"supervisory", the DRAFT warning, a phone recording and two bad files. The rule I care most about: we show whatever
the model really writes, and we don't re-record to make it look better.
