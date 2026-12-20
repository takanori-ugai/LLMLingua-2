"""Train LLMLingua-2-small from the public MeetingBank distillation pairs."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    set_seed,
)

if __package__:
    from .checkpoint_tokenizer import load_checkpoint_tokenizer
else:
    from checkpoint_tokenizer import load_checkpoint_tokenizer

IGNORE_LABEL = -100
REPOSITORY = Path(__file__).resolve().parents[1]


def tokenizer_file(base_model):
    local = Path(base_model)
    if local.is_dir():
        path = local / "tokenizer.json"
        if not path.is_file():
            raise ValueError(f"Missing mBERT tokenizer: {path}")
        return path.resolve()
    return Path(hf_hub_download(base_model, filename="tokenizer.json"))


def prepare_dataset(args, tokenizer_path, output):
    options = {
        "base-model": tokenizer_path.parent,
        "output": output.resolve(),
        "window-radius": args.window_radius,
        "seed": args.seed,
    }
    if args.input_parquet is not None:
        options["input-parquet"] = args.input_parquet.resolve()
    wrapper = "gradlew.bat" if os.name == "nt" else "gradlew"
    subprocess.run(
        [str(REPOSITORY / wrapper), "prepareKotlin", *(
            f"-Pllmlingua.prepare.{key}={value}" for key, value in options.items()
        )],
        cwd=REPOSITORY,
        check=True,
    )


def read_prepared_dataset(path, tokenizer_bytes):
    splits = {"train": [], "validation": []}
    digest = hashlib.sha256(tokenizer_bytes).hexdigest()
    with path.open(encoding="utf-8") as source:
        header = json.loads(source.readline())
        if header["format"] != 1 or header["tokenizer_sha256"] != digest:
            raise ValueError("Dataset format or tokenizer fingerprint does not match")
        for line_number, line in enumerate(source, start=2):
            row = json.loads(line)
            ids, labels, groups = (row[key] for key in ("input_ids", "labels", "word_groups"))
            if len(ids) != len(labels) or len(ids) != len(groups) or not labels or (
                labels[0] != IGNORE_LABEL or labels[-1] != IGNORE_LABEL
            ):
                raise ValueError(f"Invalid sequence layout on line {line_number}")
            targets = {}
            for label, group in zip(labels, groups):
                if label == IGNORE_LABEL:
                    continue
                if (
                    type(label) is not int or label not in (0, 1)
                    or type(group) is not int or not 0 <= group < len(ids)
                    or targets.setdefault(group, label) != label
                ):
                    raise ValueError(f"Invalid binary word label on line {line_number}")
            if not targets:
                raise ValueError(f"No labeled words on line {line_number}")
            splits[row["split"]].append({key: row[key] for key in ("input_ids", "labels", "word_groups")})
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Training and validation must both contain labeled sequences")
    return splits["train"], splits["validation"]


def collate_words(features, collator):
    token_features = [{k: v for k, v in item.items() if k != "word_groups"} for item in features]
    batch = collator(token_features)
    length = batch["input_ids"].shape[1]
    batch["word_groups"] = torch.tensor([
        item["word_groups"] + [-1] * (length - len(item["word_groups"])) for item in features
    ])
    return batch


def word_loss(logits, labels, groups):
    # Group indices are local to each sequence. Offset by row before pooling.
    valid = labels != IGNORE_LABEL
    width = labels.shape[1]
    groups = groups + torch.arange(labels.shape[0], device=labels.device)[:, None] * width
    _, indices, counts = groups[valid].unique(return_inverse=True, return_counts=True)
    expected = logits[valid].float().softmax(dim=-1).gather(1, labels[valid].unsqueeze(1)).squeeze(1)
    probabilities = expected.new_zeros(counts.shape).scatter_add(0, indices, expected) / counts
    return -probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log().mean(), counts.numel()


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss, total_words = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            groups = batch.pop("word_groups")
            labels = batch.pop("labels")
            loss, word_count = word_loss(model(**batch).logits, labels, groups)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: {loss.item()}")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * word_count
            total_words += word_count
    return total_loss / total_words


def save_checkpoint(output, model, tokenizer, tokenizer_bytes, metrics):
    output.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(dir=output.parent, prefix=".checkpoint-"))
    candidate = workspace / "candidate"
    previous = workspace / "previous"
    try:
        candidate.mkdir()
        model.save_pretrained(candidate)
        tokenizer.save_pretrained(candidate)
        (candidate / "tokenizer.json").write_bytes(tokenizer_bytes)
        (candidate / "training_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists():
            output.rename(previous)
        try:
            candidate.rename(output)
        except BaseException:
            if previous.exists():
                try:
                    previous.rename(output)
                except OSError as rollback_error:
                    raise RuntimeError(f"Previous checkpoint is available at {previous}") from rollback_error
            raise
        if previous.exists():
            shutil.rmtree(previous)
    finally:
        if not previous.exists():
            shutil.rmtree(workspace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input-parquet", type=Path, help="Local paired dataset (defaults to the public release)")
    source.add_argument("--dataset", type=Path, help="Existing JSONL from the Kotlin dataset preparer")
    parser.add_argument("--base-model", default="google-bert/bert-base-multilingual-cased", help="mBERT model ID or directory")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir", type=Path, help="Train with Python and save a checkpoint")
    output.add_argument("--prepare-kotlin", type=Path, help="Write tokenized training and validation data as JSONL")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--window-radius", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.window_radius) < 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error("epochs, batch size, window radius, and learning rate must be positive")
    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
        cwd = Path.cwd().resolve()
        if output_dir == cwd or output_dir in cwd.parents:
            parser.error("output directory must not be the current working directory or one of its ancestors")
        if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
            parser.error("output directory must be empty or absent")
    if args.prepare_kotlin is not None and (args.prepare_kotlin.exists() or args.dataset is not None):
        parser.error("--prepare-kotlin requires an output path that does not already exist and a raw Parquet dataset")
    tokenizer_path = tokenizer_file(args.base_model)
    if args.prepare_kotlin is not None:
        prepare_dataset(args, tokenizer_path, args.prepare_kotlin)
        return
    tokenizer_bytes = tokenizer_path.read_bytes()
    if args.dataset is None:
        with tempfile.TemporaryDirectory(prefix="llmlingua-train-") as scratch:
            dataset = Path(scratch) / "meetingbank.jsonl"
            prepare_dataset(args, tokenizer_path, dataset)
            train, validation = read_prepared_dataset(dataset, tokenizer_bytes)
    else:
        train, validation = read_prepared_dataset(args.dataset, tokenizer_bytes)

    set_seed(args.seed)
    tokenizer = load_checkpoint_tokenizer(args.base_model, tokenizer_bytes)
    if not tokenizer.is_fast or tokenizer.num_special_tokens_to_add() != 2:
        parser.error("the base model must use a fast BERT tokenizer")
    tokenizer.padding_side = "right"
    print(f"Sequences: train={len(train)}, validation={len(validation)}", flush=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label={0: "discard", 1: "preserve"},
        label2id={"discard": 0, "preserve": 1},
    )
    if model.config.model_type != "bert":
        parser.error("the base model must use the BERT model and special-token format")
    collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=IGNORE_LABEL)

    def collate(features):
        return collate_words(features, collator)

    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_loss = math.inf
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        print(f"Epoch {epoch}/{args.epochs}: train loss={train_loss:.6f}, validation loss={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            save_checkpoint(
                output_dir, model, tokenizer, tokenizer_bytes,
                {"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss},
            )
            best_loss = val_loss


if __name__ == "__main__":
    main()
