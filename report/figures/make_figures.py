"""Draw the report's architecture figures (Section B.1) as PNG files.

Figure 1: system architecture (dictation path + evaluation path share input checks and the model slot).
Figure 2: the two recognisers in the model slot (whisper-small vs our BiLSTM + CTC).
Every box mirrors code in the repo; see the claim-to-evidence map in report/full-draft.md.

Usage (from the repo root): python report/figures/make_figures.py
Writes report/figures/fig1_architecture.png and report/figures/fig2_models.png (300 dpi).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
INK = "#1f2933"
MUTED = "#52606d"
BOX = "#f5f7fa"
EDGE = "#9aa5b1"
ACCENT = "#2f6fb0"  # the shared model slot
ACCENT_FILL = "#e3eefa"
SAFE = "#b0412f"  # the clinician warning


def box(ax, x, y, w, h, title, body="", fill=BOX, edge=EDGE, title_color=INK, lw=1.0, size=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=fill, ec=edge, lw=lw))
    if body:
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=size, weight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 4.4, body, ha="center", va="top", fontsize=size - 1.5, color=MUTED, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, weight="bold", color=title_color)


def arrow(ax, x1, y1, x2, y2, color=INK, style="-|>", ls="-", lw=1.1):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10,
                                 color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


def figure1() -> Path:
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    # lane labels
    ax.text(1, 58.5, "DICTATION PATH  (src/demo/)", fontsize=7.5, weight="bold", color=MUTED, va="top")
    ax.text(1, 37.0, "EVALUATION PATH  (src/evaluation/)", fontsize=7.5, weight="bold",
            color=MUTED, va="top")

    top_y, bot_y, h = 42, 21, 12
    # dictation path
    box(ax, 1, top_y, 15, h, "Gradio page", "doctor uploads or\nrecords audio")
    box(ax, 20, top_y, 18, h, "Input checks", "file? readable? ≤ 60 s?\nmono, not silent, 16 kHz")
    box(ax, 63, top_y, 16, h, "Output checks", "empty? crash? out of\nmemory? → plain message")
    box(ax, 83, top_y, 16, h, "Draft note", "DRAFT: a clinician\nmust check it", edge=SAFE, title_color=SAFE)

    # evaluation path
    box(ax, 1, bot_y, 15, h, "D1 test set", "20 clinical Setswana\nclips, seed 42")
    box(ax, 20, bot_y, 18, h, "Input checks", "same code as above\n(load_and_check)")
    box(ax, 63, bot_y, 16, h, "Results CSV", "reference, hypothesis,\naccent, domain, status")
    box(ax, 83, bot_y, 16, h, "WER (ADR-3)", "total and per accent /\ndomain → log + evidence")

    # model slot (shared)
    box(ax, 42, bot_y, 17, top_y + h - bot_y, "MODEL SLOT",
        "(samples, rate) → text\n\n• stub\n• whisper-small\n• our BiLSTM + CTC\n• fine-tuned (future)",
        fill=ACCENT_FILL, edge=ACCENT, title_color=ACCENT, lw=1.6, size=8.5)

    # arrows along both paths
    for y in (top_y + h / 2, bot_y + h / 2):
        arrow(ax, 16.6, y, 19.4, y)
        arrow(ax, 38.6, y, 41.4, y)
        arrow(ax, 59.6, y, 62.4, y)
        arrow(ax, 79.6, y, 82.4, y)
    # same-code link between the two input-check boxes
    arrow(ax, 29, bot_y + h + 0.6, 29, top_y - 0.6, color=ACCENT, style="<|-|>", ls=(0, (3, 2)))
    ax.text(30, (bot_y + h + top_y) / 2, "shared code", fontsize=6.5, color=ACCENT, va="center")

    # data source and RNN training
    box(ax, 1, 2, 15, 12, "AfriSpeech-200", "evie-8 copy on\nHugging Face")
    arrow(ax, 8.5, 14.6, 8.5, bot_y - 0.6)
    ax.text(9.5, 17.2, "dev split", fontsize=6.5, color=MUTED, va="center")
    box(ax, 20, 2, 39, 12, "RNN training (Colab)",
        "train split, minus any clip whose id or transcript\nmatches a test clip → checkpoint → \"rnn:<file>\"")
    arrow(ax, 16.6, 8, 19.4, 8)
    ax.text(16.7, 9.4, "train", fontsize=6, color=MUTED)
    arrow(ax, 50.5, 14.6, 50.5, bot_y - 0.6, color=ACCENT)

    ax.text(63, 8, "Runs on our own machine or Colab;\nno audio goes to an outside service.",
            fontsize=7, color=MUTED, va="center", style="italic")

    path = OUT / "fig1_architecture.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def column(ax, x, title, subtitle, steps, footer, color, fill):
    ax.text(x + 21, 97, title, ha="center", fontsize=10, weight="bold", color=color)
    ax.text(x + 21, 92.5, subtitle, ha="center", fontsize=7.5, color=MUTED)
    y, h, gap = 78, 11.5, 3.0
    for i, (head, body) in enumerate(steps):
        box(ax, x, y, 42, h, head, body, fill=fill if i else BOX, edge=color if i else EDGE)
        if i < len(steps) - 1:
            arrow(ax, x + 21, y - 0.3, x + 21, y - gap + 0.3)
        y -= h + gap
    ax.text(x + 21, y + h - 2.5, footer, ha="center", fontsize=7.2, color=MUTED, style="italic")


def figure2() -> Path:
    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    column(ax, 2, "whisper-small", "pre-trained transformer, 244M parameters", [
        ("16 kHz audio", "after the shared input checks"),
        ("Log-mel features", "80 bands, 30 s windows"),
        ("Transformer ENCODER", "self-attention over all frames at once"),
        ("Transformer DECODER", "cross-attends to the encoder; writes word\npieces one by one (acts as a language model)"),
        ("Punctuated, cased text", ""),
    ], "trained by others on 680,000 h of web audio", ACCENT, ACCENT_FILL)
    ax.plot([50, 50], [8, 95], color=EDGE, lw=0.8)
    column(ax, 56, "Our BiLSTM + CTC", "trained from scratch, 4.33M parameters", [
        ("16 kHz audio", "after the shared input checks"),
        ("Log-mel features", "80 bands, 25 ms window, 10 ms step"),
        ("1-D convolution + 3 BiLSTM layers", "conv halves the frames; LSTMs read\nforwards and backwards, 256 units each"),
        ("CTC output + greedy decoding", "38 characters + blank per frame;\nmerge repeats, drop blanks; no language model"),
        ("Lower-case letters and digits", ""),
    ], "trained by us on AfriSpeech train clips only", "#3e7c4f", "#e6f2e9")
    path = OUT / "fig2_models.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    for p in (figure1(), figure2()):
        print("wrote", p)
