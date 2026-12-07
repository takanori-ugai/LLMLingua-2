"""Export a trained mBERT or XLM-RoBERTa compressor for the Kotlin CLI."""

import argparse
import inspect
import shutil
import tempfile
from pathlib import Path

import onnx
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForTokenClassification, AutoTokenizer, set_seed
from transformers.utils.hub import cached_file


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained checkpoint directory or Hugging Face model ID")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--official-force-tokens", action="store_true", help="Add the official [NEW0]–[NEW99] placeholders")
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("output directory must be empty or absent")

    # AutoTokenizer can substitute its default case handling if metadata is absent.
    source_tokenizer = cached_file(args.model, "tokenizer.json", _raise_exceptions_for_missing_entries=False)
    normalizer = Tokenizer.from_file(source_tokenizer).normalizer if source_tokenizer is not None else None
    normalizer_options = {
        option: getattr(normalizer, attribute)
        for attribute, option in (
            ("lowercase", "do_lower_case"),
            ("strip_accents", "strip_accents"),
            ("handle_chinese_chars", "tokenize_chinese_chars"),
        )
        if hasattr(normalizer, attribute)
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, **normalizer_options)
    if normalizer is not None and tokenizer.is_fast:
        tokenizer.backend_tokenizer.normalizer = normalizer
    model, loading = AutoModelForTokenClassification.from_pretrained(args.model, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"]:
        parser.error(f"checkpoint has uninitialized weights: {loading['missing_keys'] + loading['mismatched_keys']}")
    model.cpu().eval()
    class_one = model.config.id2label.get(1, "").lower()
    if class_one in {"discard", "drop", "remove"}:
        parser.error("class 1 must represent preservation")
    if model.config.model_type not in {"bert", "xlm-roberta"} or model.config.num_labels != 2 or not tokenizer.is_fast:
        parser.error("an mBERT or XLM-RoBERTa token classifier with two labels and a fast tokenizer is required")

    if args.official_force_tokens:
        set_seed(42)
        tokenizer.add_special_tokens({"additional_special_tokens": [f"[NEW{i}]" for i in range(100)]})
        model.resize_token_embeddings(len(tokenizer))

    input_names = ["input_ids", "attention_mask"]
    if model.config.model_type == "bert":
        input_names.append("token_type_ids")
    example = tokenizer("Example prompt for export.", return_tensors="pt")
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
        if source_tokenizer is not None and not args.official_force_tokens:
            shutil.copyfile(source_tokenizer, staging / "tokenizer.json")
        model.config.save_pretrained(staging)
        if not (staging / "tokenizer.json").is_file():
            raise RuntimeError("The exported model requires tokenizer.json")
        staging.rename(output)
    print(f"Exported model.onnx and tokenizer files to {output}")


if __name__ == "__main__":
    main()
