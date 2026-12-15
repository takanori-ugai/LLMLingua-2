"""Export a trained mBERT or XLM-RoBERTa compressor for the Kotlin CLI."""

import argparse
import ctypes
import errno
import inspect
import os
import sys
import tempfile
from pathlib import Path

import onnx
import torch
from transformers import AutoModelForTokenClassification, set_seed
from transformers.utils.hub import cached_file

if __package__:
    from .checkpoint_tokenizer import load_checkpoint_tokenizer
else:
    from checkpoint_tokenizer import load_checkpoint_tokenizer


class CompressorLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits


def publish_export(staging, output):
    """Atomically move a complete export without replacing a destination."""
    if os.name == "nt":
        staging.rename(output)
        return

    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "linux" and hasattr(libc, "renameat2"):
        at_fdcwd, rename_noreplace = -100, 1
        result = libc.renameat2(
            at_fdcwd, os.fsencode(staging), at_fdcwd, os.fsencode(output), rename_noreplace
        )
    elif sys.platform == "darwin":
        rename_excl = 4
        result = libc.renamex_np(os.fsencode(staging), os.fsencode(output), rename_excl)
    else:
        raise OSError(errno.ENOTSUP, "Atomic directory publication without replacement is unavailable", output)
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained checkpoint directory or Hugging Face model ID")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--official-force-tokens", action="store_true", help="Add the official [NEW0]–[NEW99] placeholders")
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() or output.is_symlink():
        parser.error("output directory must not already exist")

    source_tokenizer = cached_file(args.model, "tokenizer.json", _raise_exceptions_for_missing_entries=False)
    tokenizer_bytes = Path(source_tokenizer).read_bytes() if source_tokenizer is not None else None
    tokenizer = load_checkpoint_tokenizer(args.model, tokenizer_bytes)
    model, loading = AutoModelForTokenClassification.from_pretrained(args.model, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"]:
        parser.error(f"checkpoint has uninitialized weights: {loading['missing_keys'] + loading['mismatched_keys']}")
    model.cpu().eval()
    labels = model.config.id2label
    if (
        labels.get(1, "").strip().casefold() in {"delete", "discard", "drop", "remove"}
        or labels.get(0, "").strip().casefold() in {"keep", "preserve", "retain"}
    ):
        parser.error("class 1 must represent preservation")
    if model.config.model_type not in {"bert", "xlm-roberta"} or model.config.num_labels != 2 or not tokenizer.is_fast:
        parser.error("an mBERT or XLM-RoBERTa token classifier with two labels and a fast tokenizer is required")

    if args.official_force_tokens:
        set_seed(42)
        tokenizer.add_special_tokens({"additional_special_tokens": [f"[NEW{i}]" for i in range(100)]})
        required_embeddings = max(tokenizer.get_vocab().values()) + 1
        if required_embeddings > model.get_input_embeddings().num_embeddings:
            model.resize_token_embeddings(required_embeddings)

    embedding_count = model.get_input_embeddings().num_embeddings
    if any(not 0 <= token_id < embedding_count for token_id in tokenizer.get_vocab().values()):
        parser.error(f"tokenizer contains IDs outside the model's {embedding_count} embedding rows")

    input_names = ["input_ids", "attention_mask"]
    if model.config.model_type == "bert":
        input_names.append("token_type_ids")
    example = tokenizer(
        "a", return_tensors="pt", return_token_type_ids="token_type_ids" in input_names
    )
    dynamic_axes = {name: {0: "batch", 1: "sequence"} for name in [*input_names, "logits"]}
    # Use the same exporter on older PyTorch releases and releases that default to Dynamo.
    exporter_options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".onnx-export-") as temporary:
        staging = Path(temporary) / "model"
        staging.mkdir()
        with torch.inference_mode():
            torch.onnx.export(
                CompressorLogits(model).eval(),
                tuple(example[name] for name in input_names),
                str(staging / "model.onnx"),
                input_names=input_names,
                output_names=["logits"],
                dynamic_axes=dynamic_axes,
                opset_version=17,
                **exporter_options,
            )
        onnx.checker.check_model(str(staging / "model.onnx"))
        tokenizer.save_pretrained(staging)
        if tokenizer_bytes is not None and not args.official_force_tokens:
            (staging / "tokenizer.json").write_bytes(tokenizer_bytes)
        model.config.save_pretrained(staging)
        if not (staging / "tokenizer.json").is_file():
            raise RuntimeError("The exported model requires tokenizer.json")
        publish_export(staging, output)
    print(f"Exported model.onnx and tokenizer files to {output}")


if __name__ == "__main__":
    main()
