"""Load checkpoint tokenizers without changing their serialized normalization."""

import tempfile
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer


def load_checkpoint_tokenizer(model, tokenizer_bytes):
    if tokenizer_bytes is None:
        return AutoTokenizer.from_pretrained(model, use_fast=True)

    # An explicit tokenizer_file overrides fast_tokenizer_files in tokenizer_config.json.
    with tempfile.TemporaryDirectory(prefix="llmlingua-tokenizer-") as scratch:
        snapshot = Path(scratch) / "tokenizer.json"
        snapshot.write_bytes(tokenizer_bytes)
        return _load_snapshot(model, snapshot)


def _load_snapshot(model, snapshot):
    # AutoTokenizer can substitute its default case handling if metadata is absent.
    normalizer = Tokenizer.from_file(str(snapshot)).normalizer
    normalizer_options = {
        option: getattr(normalizer, attribute)
        for attribute, option in (
            ("lowercase", "do_lower_case"),
            ("strip_accents", "strip_accents"),
            ("handle_chinese_chars", "tokenize_chinese_chars"),
        )
        if hasattr(normalizer, attribute)
    }
    tokenizer = AutoTokenizer.from_pretrained(
        model, use_fast=True, tokenizer_file=str(snapshot), **normalizer_options
    )
    if tokenizer.is_fast:
        tokenizer.backend_tokenizer.normalizer = normalizer
    return tokenizer
