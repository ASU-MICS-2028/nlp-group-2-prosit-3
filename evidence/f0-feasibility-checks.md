# F0 feasibility checks (2026-12-15)

Method: web search summaries only. We have NOT opened the papers or dataset pages, and have NOT run any code.
Treat every line as "reported, check it" until someone opens the source and writes their name here.

## Check 1: is Twi/Akan training speech usable?
- Source: Wiafe et al., Data in Brief 61 (2025) 111880, "UGSpeechData" (found by search 2026-12-15; paper not read).
- Reported: about 1000 h of validated audio per language, of which about 100 h transcribed (Akan, Ewe, Dagbani, Dagaare, Ikposo).
- NOT found: the dataset's own licence (the CC BY 4.0 notice we saw belongs to the paper, not the data).
- A separate set, UGAkan-ImpairedSpeechData (about 50 h), is a different dataset. Do not mix them up.
- Open: licence (Prosit 3 taught us to read it first), how to download, which Akan variety (Asante Twi vs Fante).
- Status: UNVERIFIED. Blocks F1.

## Check 2: does LoRA fine-tuning of Whisper fit a free Colab T4 (16 GB)?
- Source: Hugging Face PEFT guide "int8 training for automatic speech recognition" (official docs).
- Reported there: LoRA on whisper-large-v2 in under 8 GB on a T4; full fine-tuning runs out of memory.
- Whisper-small is much smaller, so it should fit. That is an inference, not a measurement.
- Open: run a 1-step smoke test on Colab and save the log here. Blocks F2.
- Status: LIKELY, UNTESTED.

## Check 3: which free LLM writes the notes?
- Source: Google AI for Developers, Gemini API "rate limits" page.
- Official page says limits are per project, per model, reset at midnight Pacific; the exact free numbers are shown in AI Studio.
- Community posts (not official) mention about 250 requests/day for a Flash model and about 100/day for a Pro model.
- Our need: about 20 scenarios x 2 ASR variants x a few prompt versions, so a few hundred calls at most.
- Fallback: a small open-weights instruct model on Colab, no quota.
- Open: read the numbers in AI Studio and pick one (ADR-8). Blocks F3.
- Status: UNDECIDED.

## Check 4: lecturer approval
- The team reports the lecturer said approval is no longer needed (relayed by Perfect, 2026-12-15, not in writing).
