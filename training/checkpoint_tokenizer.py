"""Load checkpoint tokenizers without changing their serialized normalization."""

from tokenizers import Tokenizer
from transformers import AutoTokenizer


def load_checkpoint_tokenizer(model, source_tokenizer):
    # AutoTokenizer can substitute its default case handling if metadata is absent.
    normalizer = Tokenizer.from_file(str(source_tokenizer)).normalizer if source_tokenizer is not None else None
    normalizer_options = {
        option: getattr(normalizer, attribute)
        for attribute, option in (
            ("lowercase", "do_lower_case"),
            ("strip_accents", "strip_accents"),
            ("handle_chinese_chars", "tokenize_chinese_chars"),
        )
        if hasattr(normalizer, attribute)
    }
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True, **normalizer_options)
    if normalizer is not None and tokenizer.is_fast:
        tokenizer.backend_tokenizer.normalizer = normalizer
    return tokenizer
