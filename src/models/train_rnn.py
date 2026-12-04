"""Train our small RNN/CTC on clips from the AfriSpeech-200 `train` split (PLAN S1, ADR-5).

Two stages, both safe to restart after a Colab disconnect:
  1. prepare: pick blocks of the train split in a seeded random order (a "row group" is a block of rows inside a
     parquet file), take eligible clips from each block, turn them into features, and save one file per block in
     --cache. Blocks already saved are not downloaded again.
  2. train: train on those features, saving a checkpoint after EVERY epoch in --out. If a checkpoint exists,
     training continues from it.

Not eligible for training (so the 20 test clips stay unseen):
  - the same audio_id as a test clip, or the same transcript as a test clip,
  - shorter than 1 s or longer than --max-seconds, empty transcript, unreadable audio,
  - too much text for the audio length (CTC cannot align it).

Run (on a GPU):
  PYTHONPATH=src python -m models.train_rnn --cache /content/drive/MyDrive/s1/cache --out /content/drive/MyDrive/s1/run1
"""

from __future__ import annotations

import argparse
import csv
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evaluation.wer import evaluate_rows, normalise
from models.rnn_ctc import BLANK, HOP, SAMPLE_RATE, RnnCtc, encode_text, greedy_decode, log_mel
from models.transcribe import DATASET, decode_audio

TEXT_COLUMNS = ["audio_id", "transcript", "accent", "domain", "duration"]
MIN_SECONDS = 1.0


def with_retries(action, what: str, attempts: int = 5, wait: float = 10.0):
    """Run a download; on a network error wait (longer each time) and try again, then give up loudly."""
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as err:
            if attempt == attempts:
                raise RuntimeError(f"{what} failed {attempts} times. Check the network and run the same command "
                                   "again: blocks already saved are kept.") from err
            print(f"  {what}: {type(err).__name__}, retrying ({attempt}/{attempts - 1})", flush=True)
            time.sleep(wait * attempt)


def load_test_exclusions(manifest: str | Path) -> tuple[set[str], set[str]]:
    """ids and normalised transcripts of the test clips (evidence/d1-manifest.csv)."""
    with open(manifest, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{manifest}: no test clips listed, refusing to train without exclusions")
    return {r["id"] for r in rows}, {normalise(r["reference"]) for r in rows}


def skip_reason(row: dict, test_ids: set[str], test_texts: set[str], max_seconds: float) -> str | None:
    """Why a train clip may not be used, or None if it may."""
    if row["audio_id"] in test_ids:
        return "test id"
    if normalise(row["transcript"] or "") in test_texts:
        return "test transcript"
    if not MIN_SECONDS <= float(row["duration"]) <= max_seconds:
        return "duration"
    target = encode_text(row["transcript"] or "")
    if not target:
        return "empty transcript"
    steps = int(float(row["duration"]) * SAMPLE_RATE / HOP) // 2
    repeats = sum(a == b for a, b in zip(target, target[1:]))
    if len(target) + repeats > steps:
        return "text too long for audio"
    return None


def prepare(cache: Path, manifest: str, n: int, per_group: int, max_seconds: float, seed: int) -> list[dict]:
    """Download and featurise up to n clips, one cache file per parquet row group."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    cache.mkdir(parents=True, exist_ok=True)
    test_ids, test_texts = load_test_exclusions(manifest)
    fs = HfFileSystem()
    paths = with_retries(lambda: sorted(fs.glob(f"datasets/{DATASET}/data/train-*.parquet")), "listing files")
    if not paths:
        raise RuntimeError("no train parquet files found (network problem or dataset moved)")
    group_counts = {p: with_retries(lambda p=p: pq.ParquetFile(fs.open(p)).num_row_groups, "reading a file index")
                    for p in paths}
    groups = [(p, g) for p in paths for g in range(group_counts[p])]

    def read(path: str, group: int, columns: list[str]):  # a fresh file handle on every attempt
        return with_retries(lambda: pq.ParquetFile(fs.open(path)).read_row_group(group, columns=columns),
                            f"downloading block {group} of {Path(path).name}")
    random.Random(seed).shuffle(groups)

    clips: list[dict] = []
    skipped: Counter = Counter()
    for path, group in groups:
        if len(clips) >= n:
            break
        shard = cache / f"{Path(path).stem}-g{group}.pt"
        if shard.is_file():
            saved = torch.load(shard, weights_only=True)
        else:
            rows = read(path, group, TEXT_COLUMNS).to_pylist()
            reasons = [skip_reason(r, test_ids, test_texts, max_seconds) for r in rows]
            good = [i for i, reason in enumerate(reasons) if reason is None]
            random.Random(f"{seed}-{path}-{group}").shuffle(good)
            good = sorted(good[:per_group])
            saved = {"clips": [], "skipped": dict(Counter(r for r in reasons if r))}
            if good:
                audio = read(path, group, ["audio"]).column("audio")
                for i in good:
                    try:
                        samples, rate = decode_audio(audio[i].as_py()["bytes"])
                        features = torch.from_numpy(log_mel(samples, rate)).half()
                    except Exception as err:  # one broken clip must not stop hours of work
                        print(f"  unreadable clip skipped: {type(err).__name__}")
                        saved["skipped"]["unreadable"] = saved["skipped"].get("unreadable", 0) + 1
                        continue
                    saved["clips"].append({
                        "features": features, "target": encode_text(rows[i]["transcript"]),
                        "reference": rows[i]["transcript"], "accent": rows[i]["accent"],
                        "domain": rows[i]["domain"], "seconds": float(rows[i]["duration"]),
                    })
            tmp = shard.with_suffix(".tmp")
            torch.save(saved, tmp)
            tmp.replace(shard)  # a half-written file never looks finished
        clips += saved["clips"]
        skipped.update(saved["skipped"])
        print(f"prepared {min(len(clips), n)}/{n} clips", flush=True)

    clips = clips[:n]
    if len(clips) < n:
        print(f"WARNING: only {len(clips)} eligible clips found, wanted {n}")
    info = [
        f"clips: {len(clips)}   hours: {sum(c['seconds'] for c in clips) / 3600:.2f}",
        f"accents (top 6): {Counter(c['accent'] for c in clips).most_common(6)}",
        f"domains: {dict(Counter(c['domain'] for c in clips))}",
        f"skipped in the blocks read: {dict(skipped)}",
    ]
    (cache / "data-summary.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))
    return clips


def make_batches(clips: list[dict], batch_size: int) -> list[list[dict]]:
    """Group clips of similar length so little time is wasted on padding."""
    ordered = sorted(clips, key=lambda c: c["features"].shape[0])
    return [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]


def collate(batch: list[dict], device: str):
    lengths = torch.tensor([c["features"].shape[0] for c in batch])
    features = nn.utils.rnn.pad_sequence([c["features"].float() for c in batch], batch_first=True)
    targets = torch.tensor([i for c in batch for i in c["target"]])
    target_lengths = torch.tensor([len(c["target"]) for c in batch])
    return features.to(device), lengths, targets, target_lengths


def ctc_step(model: RnnCtc, batch: list[dict], device: str) -> torch.Tensor:
    features, lengths, targets, target_lengths = collate(batch, device)
    log_probs, out_lengths = model(features, lengths)
    return nn.functional.ctc_loss(
        log_probs.transpose(0, 1), targets, out_lengths, target_lengths, blank=BLANK, zero_infinity=True
    )


def validation_wer(model: RnnCtc, clips: list[dict], batch_size: int, device: str) -> float:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in make_batches(clips, batch_size):
            features, lengths, _, _ = collate(batch, device)
            texts = greedy_decode(*model(features, lengths))
            rows += [{"id": str(len(rows) + i), "reference": c["reference"], "hypothesis": t}
                     for i, (c, t) in enumerate(zip(batch, texts))]
    return evaluate_rows(rows)["ALL"].wer


def save_checkpoint(path: Path, model: RnnCtc, optimiser, epoch: int) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"config": model.config, "model": model.state_dict(),
                "optimiser": optimiser.state_dict(), "epoch": epoch}, tmp)
    tmp.replace(path)


def train(clips: list[dict], out: Path, epochs: int, batch_size: int, lr: float, seed: int,
          n_val: int, hidden: int = 256) -> Path:
    if len(clips) <= n_val:
        raise ValueError(f"{len(clips)} clips is not more than the {n_val} validation clips")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    clips = clips[:]
    rng.shuffle(clips)
    val, training = clips[:n_val], clips[n_val:]  # validation comes from `train`, never from the 20 test clips

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RnnCtc(hidden=hidden).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, history = out / "rnn_last.pt", out / "history.csv"
    start = 0
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        start = state["epoch"]
        print(f"resuming after epoch {start}")
    else:
        history.write_text("epoch,train_ctc_loss,val_wer,minutes\n", encoding="utf-8")
    parameters = sum(p.numel() for p in model.parameters())
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "no GPU"
    (out / "run-info.txt").write_text(
        f"parameters: {parameters}\ntrain clips: {len(training)}   validation clips: {len(val)}\n"
        f"epochs: {epochs}   batch: {batch_size}   lr: {lr}   seed: {seed}\n"
        f"python {platform.python_version()}   torch {torch.__version__}   {gpu}\n", encoding="utf-8")
    print(f"{parameters:,} parameters on {device} ({gpu})")

    batches = make_batches(training, batch_size)
    for epoch in range(start + 1, epochs + 1):
        began = time.perf_counter()
        model.train()
        order = list(range(len(batches)))
        random.Random(seed + epoch).shuffle(order)
        total = 0.0
        for i in order:
            try:
                loss = ctc_step(model, batches[i], device)
                optimiser.zero_grad()
                loss.backward()
            except torch.cuda.OutOfMemoryError as err:
                raise SystemExit(f"Out of GPU memory. Re-run with a smaller --batch-size than {batch_size}; "
                                 "training resumes from the last checkpoint.") from err
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # stops one bad batch from blowing up the weights
            optimiser.step()
            total += loss.item()
        wer = validation_wer(model, val, batch_size, device)
        minutes = (time.perf_counter() - began) / 60
        save_checkpoint(checkpoint, model, optimiser, epoch)
        with open(history, "a", encoding="utf-8") as handle:
            handle.write(f"{epoch},{total / len(batches):.4f},{wer:.4f},{minutes:.2f}\n")
        print(f"epoch {epoch}/{epochs}  loss {total / len(batches):.3f}  val WER {wer:.3f}  {minutes:.1f} min",
              flush=True)
    return checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the S1 RNN/CTC baseline (ADR-5).")
    parser.add_argument("--cache", required=True, help="folder for prepared features (not in git)")
    parser.add_argument("--out", required=True, help="folder for checkpoint and history (not in git)")
    parser.add_argument("--test-manifest", default="evidence/d1-manifest.csv", help="test clips to exclude")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--per-group", type=int, default=100, help="most clips taken from one block")
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-val", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    clips = prepare(Path(args.cache), args.test_manifest, args.n, args.per_group, args.max_seconds, args.seed)
    train(clips, Path(args.out), args.epochs, args.batch_size, args.lr, args.seed, args.n_val)


if __name__ == "__main__":
    main()
