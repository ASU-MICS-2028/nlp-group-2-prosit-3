"""Gradio page for the dictation demo (PLAN M3, ADR-4 proposed: Gradio, run locally first).

Run:
  pip install -r requirements.txt -r requirements-model.txt
  DEMO_MODEL=openai/whisper-small python -m demo.app      # PYTHONPATH=src; DEMO_MODEL=stub needs no download

The page: upload or record audio -> transcript, a draft warning, and notes on what the input checks changed.
Every failure (bad file, silence, model error) shows a message instead of crashing (see demo/pipeline.py).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from demo.audio_checks import SUPPORTED_FORMATS, describe, max_seconds
from demo.pipeline import Transcriber, transcribe_file
from demo.whisper_model import make_transcriber

TITLE = "Ayamra dictation demo (prototype, not for patient records)"
INTRO = (
    f"Upload or record a note (up to {describe(max_seconds())}; long recordings take a few minutes). "
    "The machine transcript is a DRAFT: "
    "a clinician must check every word. Do not use real patient details in this prototype."
)


def make_handler(model: Transcriber) -> Callable[[str | Path | None], tuple[str, str, str]]:
    """Returns the function the page calls: audio file path -> (transcript, status message, notes)."""

    def handle(audio_path: str | Path | None) -> tuple[str, str, str]:
        result = transcribe_file(audio_path, model=model)
        status = ("OK. " if result.ok else "Could not transcribe. ") + result.message
        notes = "\n".join(result.notes) if result.notes else "No changes were needed."
        return result.text, status, notes

    return handle


def build_app(model: Transcriber):
    import gradio as gr  # imported here so tests of make_handler do not need gradio

    with gr.Blocks(title=TITLE) as app:
        gr.Markdown(f"# {TITLE}\n\n{INTRO}")
        audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label=f"Dictation ({SUPPORTED_FORMATS})")
        button = gr.Button("Transcribe", variant="primary")
        transcript = gr.Textbox(label="Draft transcript", lines=6)
        status = gr.Textbox(label="Status")
        notes = gr.Textbox(label="What the input checks changed")
        button.click(make_handler(model), inputs=audio, outputs=[transcript, status, notes])
    return app


def main() -> None:
    model = make_transcriber()  # DEMO_MODEL env var, default "stub"
    build_app(model).launch()


if __name__ == "__main__":
    main()
