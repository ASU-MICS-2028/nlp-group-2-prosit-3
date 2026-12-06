# Demo video script (P1): recorded demo for the presentation on 8 Dec 2026

Recorder: Opei. Script: Nana (AI-assisted draft, 2026-12-06). Target length: about 90 seconds.
Goal: show the REAL whisper-small model working end to end, its safety checks, and why a clinician must check it.

Rules (from AGENTS.md):
- Use the real model (`openai/whisper-small`), never the stub. If it will not load, stop and tell the team.
- Do not edit or re-take until the output "looks better". Whatever the model writes is the result we show.
- No real patient details in any recording. No video or audio file goes into the GitHub repo:
  upload the video to Google Drive or Canvas and put the link in the slides.
- The AfriSpeech clips are dataset audio. Their licence is still unchecked (integrator issue 11): use them in the
  class presentation only, and keep the Drive link private to the course.

---

## 1. Set up in Colab (about 10 minutes, do this BEFORE recording)

Not run by Nana or Claude: these cells follow the README and the S1 notebook. Opei ran the demo in Colab on
1 Dec and 5 Dec; if your earlier cells differ, use those.

1. Colab: **Runtime > Change runtime type > T4 GPU**.
2. Cell 1, get the code and packages:
   ```
   !git clone -q https://github.com/ASU-MICS-2028/nlp-group-2-prosit-3.git /content/repo
   %cd /content/repo
   !pip install -q gradio transformers librosa soundfile pyarrow huggingface_hub
   ```
   If a version clash appears, install the pinned versions instead: `!pip install -q -r requirements-model.txt`.
3. Cell 2, rebuild the 20 test clips (about 3 minutes, no token needed):
   ```
   !PYTHONPATH=src python -m manifest.make_manifest --out data/d1
   ```
4. Cell 3, make the two "bad input" files:
   ```
   !ffmpeg -loglevel error -y -f lavfi -i anullsrc=r=16000:cl=mono -t 3 /content/silent.wav
   !echo "this is not audio" > /content/broken.m4a
   ```
5. Download these files to your laptop (Colab file pane, right-click, Download):
   - `data/d1/clips/44b2c14c-31a6-4664-acfa-c23f2e8935a0__c69972283282696b4333bed2186e1018.wav` (clip A, clean)
   - `data/d1/clips/7a1cdb2a-18d0-49d5-b1f1-5a73b5efd8d7__bdf6437f74d476e4486489925837b9fc.wav` (clip B, suppository)
   - `/content/silent.wav` and `/content/broken.m4a`
   - Also record one short **voice note on your phone** (M4A), reading a made-up note with no patient details,
     for example: "Patient is a forty-two year old with fever for three days. Start paracetamol. Full stop."
6. Cell 4, start the demo with the real model and a public link:
   ```python
   import os, sys
   os.environ["DEMO_MODEL"] = "openai/whisper-small"
   sys.path.insert(0, "src")
   from demo.whisper_model import make_transcriber
   from demo.app import build_app
   build_app(make_transcriber()).launch(share=True)
   ```
   Open the `gradio.live` link in a normal browser tab. Do one practice upload so the model is loaded and warm
   before you start recording.

## 2. Record (about 90 seconds)

Screen recorder with microphone: QuickTime (Mac: File > New Screen Recording), Xbox Game Bar (Windows: Win+G) or OBS.
Record only the browser tab. Zoom the page so the text boxes are readable on a projector.

| Time | On screen | Say (narration, your own words are fine) | Check on screen |
|---|---|---|---|
| 0-10 s | The demo page | "This is our dictation prototype. A doctor uploads or records a note, and Whisper-small writes a draft." | Title says "prototype, not for patient records" |
| 10-25 s | Upload **clip A**, click Transcribe | "This is a real clinical recording from the AfriSpeech dataset, a Setswana-accented speaker." | Transcript close to: "Anxiety, both of which can reduce comfort and aggravate pain." DRAFT warning in Status |
| 25-45 s | Upload **clip B**, click Transcribe | "Here it makes a dangerous mistake. The doctor said 'suppository'; the model wrote 'supervisory'. It reads fluently, so a busy reader could miss it." | Transcript contains "supervisory" (in our test run it read: "If the supervisory of the lexative purposes, it must remain in position for 35 to 45 minutes ...") |
| 45-55 s | Point at the Status box | "That is why every transcript is marked DRAFT: a clinician must check it before it goes into the record." | "DRAFT machine transcript: it can contain wrong words, including drug names and doses. ..." |
| 55-70 s | Upload the **phone voice note** | "Doctors use phones, so the system accepts phone formats and fixes the audio before the model sees it." | Notes box: "Converted the M4A file to WAV with ffmpeg before the checks." and the mono / sample-rate notes |
| 70-80 s | Upload **silent.wav**, then **broken.m4a** | "Bad input gets a clear message, not a crash." | "No sound detected. Please check the microphone and record again." and a "Could not read this file as audio" message |
| 80-90 s | Closing slide or caption | "On 20 clinical Setswana clips, Whisper-small had a word error rate of 0.31; our own small RNN, trained from scratch, scored 1.02. So we recommend a pre-trained transformer, with a clinician checking every draft." | Numbers: experiments/log.md rows s1-whisper-d1 (0.3065) and s1-rnn-d1 (1.0217) |

Notes:
- The expected texts come from our evaluation run (evidence/s1-whisper-small-d1.csv, Apple M4 CPU). Colab's GPU
  may give slightly different words. If clip B does NOT produce "supervisory", do not re-record to force it:
  change the narration to describe the error that does appear, or show the error from the evidence file on a slide.
- Do not say "Whisper is 69% accurate" or "works for African accents": the result is for these 20 clips only.

## 3. After recording

- [ ] Watch it once with sound. Text readable? DRAFT warning visible? No patient details? No tokens or e-mail
      addresses visible on screen (Colab, browser bar)?
- [ ] Trim the start and end only. No cuts inside a transcription (it must be clear the output is real).
- [ ] Upload to Google Drive (course-only link) or Canvas. Put the link and a still screenshot on the demo slide.
- [ ] Fallback for the talk: two screenshots on a slide (clip B with "supervisory", and the "No sound detected"
      message), in case the video will not play.
- [ ] Tell Nana the link so PLAN row P1 can be marked done. Do not commit the video to the repo.

## What this script does NOT cover / has not been tested
- Nobody has run these exact Colab cells end to end; they are assembled from the README, the S1 notebook and
  src/demo/app.py. `launch(share=True)` is the usual Gradio way to get a public link from Colab (check it exists in
  the Gradio docs if it fails).
- Recording from the microphone inside the browser was never tested (PR #25 says so); use the phone voice note instead.
- Gradio's public link expires after a while; record in the same session as setup.
