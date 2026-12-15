# LLMLingua-2 and LLMLingua-2-small (DJL)

Kotlin inference for the XLM-RoBERTa-large and multilingual BERT compressors, called LLMLingua-2 and LLMLingua-2-small in the [paper](https://arxiv.org/pdf/2403.12968), respectively. Both use [Deep Java Library (DJL)](https://djl.ai/) with ONNX Runtime or the PyTorch engine. The repository also includes mBERT training from Microsoft's published MeetingBank distillation pairs.

## Overview

LLMLingua-2 is a prompt compression technique proposed by Microsoft that uses a multilingual Transformer encoder to identify and remove less important tokens from prompts while preserving semantic meaning. This implementation provides a JVM-based solution using DJL for inference.

## Requirements

- Java 21 or higher
- Gradle wrapper included in the repository

## Setup

### 1. Prepare the ONNX Model

Export the published LLMLingua-2 checkpoint to ONNX and save the tokenizer files:

Install PyTorch, Transformers, and ONNX in the same Python environment, then run:

```bash
pip install 'numpy<2' 'transformers==4.37.2' 'huggingface-hub>=0.34,<1' 'onnx==1.17.0'
python training/export_onnx.py \
  --model microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank \
  --output-dir ~/llmlingua2_onnx
```

The model directory should contain:
- `model.onnx` - The ONNX model file
- `tokenizer.json` - The HuggingFace tokenizer
- `config.json` and tokenizer metadata generated during export

### 2. Build the Project

```bash
./gradlew build
```

## Usage

### Command Line

```bash
# Basic usage
./gradlew run --args="--text 'Your prompt text here' --rate 0.5"

# With custom model path
./gradlew run --args="--model-path /path/to/model --text 'Your prompt' --rate 0.5"

# Read from stdin
echo "Your long prompt text..." | ./gradlew run --args="--rate 0.5"
```

### Run a checkpoint directly with PyTorch

Set `--engine pytorch` to run a trained mBERT or XLM-RoBERTa checkpoint on CPU. Pass the directory created by `trainKotlin` or a local directory containing a published compressor. It must contain Float32 `model.safetensors`, `config.json`, and `tokenizer.json`. Both engines use the same compression options and cap each model input at 512 positions or the checkpoint’s lower sequence limit when available. The direct path loads the checkpoint in the JVM and does not run Python or export ONNX.

```bash
./gradlew run --args="--engine pytorch --model-path build/kotlin-model --text 'Your prompt here' --rate 0.5"
```

### Run LLMLingua-2 (XLM-RoBERTa-large)

```bash
hf download microsoft/llmlingua-2-xlm-roberta-large-meetingbank --local-dir build/llmlingua2-large
./gradlew run --args="--engine pytorch --model-path build/llmlingua2-large --text 'Your prompt here' --rate 0.5"
```

For ONNX, use `python training/export_onnx.py --model build/llmlingua2-large --output-dir build/llmlingua2-large-onnx`, then pass that output directory to `--model-path` with `--engine onnx`. Keep the ONNX graph and its external weight files in the same directory. The large model uses more memory and disk space than mBERT.

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--engine <onnx\|pytorch>` | Inference engine | `onnx` |
| `--model-path <path>` | ONNX export or trained mBERT checkpoint directory | `~/llmlingua2_onnx` or `~/llmlingua2_pytorch` |
| `--rate <0.0-1.0>` | Fraction of words to remove | `0.5` |
| `--text <prompt>` | Prompt to compress (stdin used if omitted) | - |
| `--force-token <token>` | Literal text to preserve (repeatable). Official mode skips model special tokens. | None |
| `--force-reserve-digits` | Protect words containing digits in word mode. Boost digit subwords in official mode | Off |
| `--official-budget` | Use the GPT-3.5-weighted percentile within each chunk | Off |
| `--help` | Show help message | - |

### Programmatic Usage

```kotlin
import org.example.Llmlingua2Compressor
import java.nio.file.Paths

fun main() {
    val modelPath = Paths.get(System.getProperty("user.home"), "llmlingua2_onnx")
    
    Llmlingua2Compressor(modelPath).use { compressor ->
        val result = compressor.compress(
            text = "Your prompt text here...",
            reduceRate = 0.5,
            forceTokens = setOf("\n", "?", "!", ".", ","),
            forceReserveDigits = true
        )
        
        println(result.compressedText)
        println("Compression ratio: ${result.compressedTokenCount}/${result.originalTokenCount}")
    }
}
```

## How It Works

1. Tokenize the input with the checkpoint tokenizer and divide long inputs at word boundaries. Each model input includes `[CLS]` and `[SEP]` for mBERT or `<s>` and `</s>` for XLM-RoBERTa. The paper-style mode also uses Unicode boundaries for XLM-R text without whitespace.
2. Estimate the probability of retaining each subword and average the probabilities within each word.
3. Keep the highest-scoring `floor((1 - rate) × wordCount)` words across the entire input. Ties favor earlier words. The output preserves the source order and spelling.

A removal rate of `0` returns the input verbatim. Explicit preservation options take priority over the word budget. The CLI and API report counts in the model’s subword tokens.

`--official-budget` uses the Microsoft Python compressor's selection strategy for a single prompt. It splits the subword tokens at the last period within the chunk window when possible, decodes and retokenizes each chunk for scoring, and applies the per-chunk percentile weighted by GPT-3.5 token count. It uses WordPiece cleanup for mBERT and SentencePiece spacing for XLM-RoBERTa, then concatenates the chunks directly. This also normalizes the input at removal rate `0`. The CLI reports GPT-3.5 token retention in this mode. `--rate` still specifies the fraction to remove, so Python `rate=0.8` corresponds to `--rate 0.2 --official-budget`.

To preserve a newline or another literal that does not tokenize to exactly one WordPiece in official mode, the tokenizer and model must include the official `[NEW0]`–`[NEW99]` placeholders. For ONNX, add `--official-force-tokens` when exporting. For direct inference, use a checkpoint that already includes the placeholders and their embeddings. Use the same order of `--force-token` options as the Python `force_tokens` list. If a placeholder collides with the input, the CLI selects another available placeholder. Overlapping forced matches share a single placeholder when the combined literal spans multiple tokens. Each distinct replacement needs one available placeholder, with a maximum of 100.

Official mode follows Python's subword-level digit weighting. Other pieces can lower a word's average score below the selection threshold. In mBERT official mode at positive removal rates, WordPiece cleanup also applies to restored forced literals, so a literal such as `Paris .` may appear as `Paris.`. At a full window, the CLI can omit the final separator as Python does. If retokenizing would also truncate content, the CLI moves that content to the next chunk.

## Training LLMLingua-2-small with Kotlin

The Kotlin preparer labels and filters the public MeetingBank distillation pairs. The Kotlin trainer runs the mBERT encoder, classifier, word-level loss, backpropagation, and Adam using DJL's PyTorch engine. The ONNX export step uses Python.

Download the Float32 base checkpoint and tokenizer, then prepare the data and train. For the final export, install the Python dependencies from the ONNX setup section.

```bash
hf download google-bert/bert-base-multilingual-cased \
  config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt \
  --local-dir build/mbert-base
./gradlew prepareKotlin --args="--base-model build/mbert-base --output build/meetingbank.jsonl"
./gradlew trainKotlin --args="--dataset build/meetingbank.jsonl --base-model build/mbert-base --output-dir build/kotlin-model"
python training/export_onnx.py --model build/kotlin-model --output-dir build/kotlin-model-onnx
```

Preparation uses the Apache OpenNLP English UD EWT models for tokenization, POS tags and lemmatization. It aligns the original and compressed words within a bidirectional window, then removes the highest 5% by Variation Rate followed by the highest 10% by Alignment Gap. Each removal count is rounded down and ties follow dataset order. The OpenNLP models can produce different labels and filtering decisions from the earlier spaCy pipeline. Meetings are assigned to separate training and validation splits using seed 42 by default.

`prepareKotlin` downloads the pinned public MeetingBank release by default. Pass `--input-parquet <path>` for a local file with `prompt_list` and `compressed_prompt_list` columns. The public release has 39,127 chunks across 5,169 meetings. Table 8 of the paper reports 41,746 chunks across the same number of meetings.

Training matches each mBERT word to the annotation with the largest character overlap, breaking ties in source order. Special tokens and padding are excluded from the word-level loss. Both trainers require an empty or absent checkpoint directory outside the working directory’s ancestor chain. The trainer checks the tokenizer fingerprint and saves the lowest-validation-loss checkpoint in Hugging Face format. The defaults are 10 epochs, batch size 10, Adam learning rate `1e-5`, seed 42, and CPU execution. Use `--device gpu:0` for CUDA or `--epochs 1` for a smoke run.

## Training LLMLingua-2-small with Python

Install PyTorch for your CPU or CUDA environment, then install the remaining dependencies in the same Python environment.

```bash
pip install 'numpy<2' 'transformers==4.37.2' 'huggingface-hub>=0.34,<1'
python training/train.py --base-model build/mbert-base --dataset build/meetingbank.jsonl --output-dir build/llmlingua2-small
```

The Python trainer can use the same prepared JSONL as the Kotlin trainer. If `--dataset` is omitted, it invokes Kotlin preparation using the public data or the local `--input-parquet` file. Microsoft's [experiments](https://github.com/microsoft/LLMLingua/tree/main/experiments/llmlingua2) document GPT-4 data collection and benchmark evaluation.

Export the trained checkpoint for the Kotlin CLI using the same script. The ONNX export destination must not already exist.

```bash
python training/export_onnx.py --model build/llmlingua2-small --output-dir build/llmlingua2-small-onnx
./gradlew run --args="--model-path build/llmlingua2-small-onnx --text 'Your prompt here' --rate 0.5"
```

## Dependencies

- [DJL API](https://djl.ai/) (0.40.0) - Deep Java Library
- [ONNX Runtime Engine](https://djl.ai/docs/engines.html#onnx-runtime) - For model inference
- [DJL PyTorch Engine](https://djl.ai/engines/pytorch/pytorch-engine/) - For training and direct checkpoint inference
- [HuggingFace Tokenizers](https://djl.ai/docs/tokenizers.html) - For text tokenization

## References

- [LLMLingua-2 Paper](https://arxiv.org/abs/2403.12968) - Pan et al., 2024
- [Microsoft LLMLingua](https://github.com/microsoft/LLMLingua) - Original Python implementation
- [DJL Documentation](https://djl.ai/docs/)

## License

The pretrained LLMLingua-2 model and related artifacts are subject to the license terms published with the original Microsoft release.

This repository does not currently include a separate `LICENSE` file for the Kotlin implementation code. If you intend to reuse or distribute this implementation, add an explicit repository license (for example, MIT or Apache-2.0) that is distinct from the model usage terms.
