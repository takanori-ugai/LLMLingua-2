package org.example

import ai.djl.ModelException
import ai.djl.huggingface.tokenizers.Encoding
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.EncodingType
import java.io.IOException
import java.math.BigDecimal
import java.math.RoundingMode
import java.nio.file.Path
import java.nio.file.Paths
import kotlin.math.exp
import kotlin.math.max

private const val DEFAULT_MODEL_DIR = "llmlingua2_onnx"
private const val DEFAULT_PYTORCH_DIR = "llmlingua2_pytorch"

/**
 * Runs the LLMLingua-2 prompt compressor as a command-line application.
 *
 * Supported options are documented in the built-in usage output.
 *
 * @param args command-line arguments controlling model location and compression behavior
 * @throws IOException if tokenizer native libraries cannot be prepared
 * @throws ModelException if the ONNX model cannot be loaded
 */
@Throws(IOException::class, ModelException::class)
fun main(args: Array<String>) {
    val cli = CliArgs.parse(args)
    val text = cli.text ?: System.`in`.bufferedReader().readText()

    require(text.isNotBlank()) {
        "Provide input text with --text or via stdin."
    }
    require(cli.rate in 0.0..1.0) {
        "--rate must be between 0.0 and 1.0."
    }

    if (cli.engine == InferenceEngine.ONNX) {
        System.getProperties().putIfAbsent("ai.djl.onnx.disable_alternative", "true")
    }
    Llmlingua2Compressor(cli.modelPath, cli.engine).use { compressor ->
        val result =
            compressor.compress(
                text = text,
                reduceRate = cli.rate,
                forceTokens = cli.forceTokens,
                forceReserveDigits = cli.forceReserveDigits,
                officialBudget = cli.officialBudget,
            )

        println(result.compressedText)
        if (cli.officialBudget) {
            val original = gptTokenizer.countTokensOrdinary(text)
            val compressed = gptTokenizer.countTokensOrdinary(result.compressedText)
            System.err.println("GPT-3.5 token retention: ${formatRatio(compressed, original)} ($compressed/$original tokens kept)")
        }
        val subword = if (compressor.family == TokenizerFamily.BERT) "WordPiece" else "SentencePiece"
        System.err.println(
            "$subword retention: ${formatRatio(result.compressedTokenCount, result.originalTokenCount)} " +
                "(${result.compressedTokenCount}/${result.originalTokenCount} tokens kept)",
        )
    }
}

/**
 * Compresses prompts using an ONNX export or a trained mBERT checkpoint.
 *
 * Both formats require tokenizer.json. PyTorch also requires config.json and model.safetensors.
 */
class Llmlingua2Compressor
    @JvmOverloads
    constructor(
        modelPath: Path,
        engine: InferenceEngine = InferenceEngine.ONNX,
    ) : AutoCloseable {
        private val tokenizer =
            HuggingFaceTokenizer.newInstance(
                modelPath.resolve("tokenizer.json"),
                mapOf("truncation" to "false", "padding" to "false"),
            )
        internal val family =
            if (tokenizer.encode("").tokens.firstOrNull() == "<s>") TokenizerFamily.XLM_ROBERTA else TokenizerFamily.BERT
        private val predictor =
            try {
                when (engine) {
                    InferenceEngine.ONNX -> OnnxLogitModel(modelPath, family)
                    InferenceEngine.PYTORCH -> PyTorchLogitModel(modelPath, family)
                }
            } catch (error: Throwable) {
                tokenizer.use { throw error }
            }

        private val maxContentTokens = predictor.sequenceLimit - 2

        /**
         * Keeps the highest-scoring words across the entire prompt, in input order.
         * The word budget is rounded down. Explicitly protected words count toward
         * the budget and may exceed it if there are more protected words than slots.
         */
        @JvmOverloads
        fun compress(
            text: String,
            reduceRate: Double,
            forceTokens: Set<String>,
            forceReserveDigits: Boolean,
            officialBudget: Boolean = false,
        ): CompressionResult {
            require(reduceRate in 0.0..1.0) { "reduceRate must be between 0.0 and 1.0." }

            // Python takes a keep rate, then subtracts it before computing the integer percentile.
            if (officialBudget) return compressOfficial(text, 1.0 - (1.0 - reduceRate), forceTokens, forceReserveDigits)

            val encoding = tokenizer.encode(text)
            val ids = encoding.ids
            val words = bertWords(text, encoding, family, maxContentTokens)
            val originalTokenCount = words.sumOf { it.tokenCount }
            if (reduceRate == 0.0) {
                return CompressionResult(text, originalTokenCount, originalTokenCount)
            }

            val protectedSpans = forcedSpans(text, forceTokens)
            var spanIndex = 0
            val protectedWords =
                words.indices
                    .filter { index ->
                        val source = words[index].source
                        while (spanIndex < protectedSpans.size && protectedSpans[spanIndex].end <= source.start) {
                            spanIndex++
                        }
                        (forceReserveDigits && text.substring(source.start, source.end).codePoints().anyMatch(Character::isDigit)) ||
                            (spanIndex < protectedSpans.size && protectedSpans[spanIndex].start < source.end)
                    }.toSet()
            val removedWordCount =
                BigDecimal
                    .valueOf(reduceRate)
                    .multiply(BigDecimal.valueOf(words.size.toLong()))
                    .setScale(0, RoundingMode.CEILING)
                    .intValueExact()
            val remainingBudget = words.size - removedWordCount - protectedWords.size
            val selected =
                if (remainingBudget <= 0) {
                    protectedWords
                } else {
                    val scores = scoreWords(text, ids, words)
                    protectedWords +
                        words.indices
                            .filter { it !in protectedWords }
                            .sortedByDescending { scores[it] }
                            .take(remainingBudget)
                }
            val keptWords = words.filterIndexed { index, _ -> index in selected }
            return CompressionResult(
                render(text, keptWords.map { it.source } + protectedSpans),
                originalTokenCount,
                keptWords.sumOf { it.tokenCount },
            )
        }

        private fun scoreWords(
            text: String,
            ids: LongArray,
            words: List<Word>,
        ): DoubleArray {
            val scores = DoubleArray(words.size)
            // Read the model's boundary token IDs from its tokenizer template.
            val cls = ids.first()
            val sep = ids.last()
            for (range in bertChunkRanges(text, words, maxContentTokens)) {
                val firstToken = words[range.first].firstToken
                val content = ids.copyOfRange(firstToken, words[range.last].endToken)
                val logits = predict(longArrayOf(cls) + content + longArrayOf(sep))
                for (index in range) {
                    val word = words[index]
                    scores[index] =
                        (word.firstToken until word.endToken).sumOf { token ->
                            keepProbability(logits, token - firstToken + 1)
                        } / word.tokenCount
                }
            }
            return scores
        }

        private fun compressOfficial(
            text: String,
            reduceRate: Double,
            forceTokens: Set<String>,
            forceReserveDigits: Boolean,
        ): CompressionResult {
            val forceList = forceTokens.filter(String::isNotEmpty)
            require(forceList.size <= 100) { "Official mode supports up to 100 forced literals." }
            val spans = forcedSpans(text, forceList)
            val matchedLiterals = spans.map { text.substring(it.start, it.end) }.toSet()
            val replacements =
                (forceList.filter { it in matchedLiterals } + matchedLiterals)
                    .distinct()
                    .filter { tokenizer.encode(it, false, false).tokens.size != 1 }
            val availablePlaceholders =
                if (replacements.isEmpty()) {
                    mutableSetOf()
                } else {
                    (0 until 100)
                        .map { "[NEW$it]" }
                        .filter { candidate ->
                            candidate !in text && tokenizer.encode(candidate, false, false).tokens.singleOrNull() == candidate
                        }.toMutableSet()
                }
            require(replacements.size <= availablePlaceholders.size) {
                "Official mode needs ${replacements.size} distinct forced replacements, but only " +
                    "${availablePlaceholders.size} [NEW0]–[NEW99] placeholders are available in this model and prompt."
            }
            val placeholders =
                replacements.associateWith { literal ->
                    val preferred = "[NEW${forceList.indexOf(literal)}]"
                    if (availablePlaceholders.remove(preferred)) {
                        preferred
                    } else {
                        availablePlaceholders.first().also { availablePlaceholders.remove(it) }
                    }
                }
            val originals = placeholders.entries.associate { (literal, placeholder) -> placeholder to literal }
            val substituted =
                buildString {
                    var start = 0
                    for (span in spans) {
                        val literal = text.substring(span.start, span.end)
                        append(text, start, span.start)
                        append(placeholders[literal] ?: literal)
                        start = span.end
                    }
                    append(text, start, text.length)
                }
            val tokens = tokenizer.encode(substituted, false, false).tokens
            val chunkEnds = setOf(".", "\n", placeholders["."], placeholders["\n"])
            val forcedWords = forceTokens + matchedLiterals
            val compressed =
                buildString {
                    var start = 0
                    while (start < tokens.size) {
                        var end = minOf(start + maxContentTokens, tokens.lastIndex)
                        // Upstream treats the boundary as inclusive, before its second tokenization pass.
                        if (start + maxContentTokens < tokens.size) {
                            end = (end downTo start + 1).firstOrNull { tokens[it] in chunkEnds } ?: end
                        }
                        val chunk = decodeModelTokens(tokens.slice(start..end))
                        val output =
                            if (reduceRate == 0.0) {
                                originals.entries.fold(chunk) { current, (placeholder, literal) -> current.replace(placeholder, literal) }
                            } else {
                                var encoding = tokenizer.encode(chunk)
                                // Upstream may omit the final separator at a full window. Keep all content pieces.
                                while (encoding.ids.size > predictor.sequenceLimit + 1 && end > start) {
                                    end--
                                    encoding = tokenizer.encode(decodeModelTokens(tokens.slice(start..end)))
                                }
                                require(encoding.ids.size <= predictor.sequenceLimit + 1) {
                                    "A retokenized subword exceeds the checkpoint's input window"
                                }
                                compressOfficialChunk(encoding, reduceRate, forcedWords, forceReserveDigits, originals)
                            }
                        append(output)
                        start = end + 1
                    }
                }
            return CompressionResult(
                compressed,
                tokenizer.encode(text, false, false).ids.size,
                tokenizer.encode(compressed, false, false).ids.size,
            )
        }

        private fun compressOfficialChunk(
            encoding: Encoding,
            reduceRate: Double,
            forceTokens: Set<String>,
            forceReserveDigits: Boolean,
            originals: Map<String, String>,
        ): String {
            val size = minOf(encoding.ids.size, predictor.sequenceLimit)
            val ids = LongArray(predictor.sequenceLimit) { if (it < size) encoding.ids[it] else family.padId }
            val mask = LongArray(ids.size) { if (ids[it] != family.padId) 1L else 0L }
            val logits = predict(ids, mask)
            val words = mutableListOf<OfficialWord>()
            for (index in 0 until size) {
                val token = encoding.tokens[index]
                if (token in family.specialTokens) continue
                val pure = if (family == TokenizerFamily.BERT) token.trimStart('#') else token.trimStart('▁')
                val forced = pure in forceTokens || pure in originals
                val probability =
                    if (forced ||
                        (forceReserveDigits && pure.any(Char::isDigit))
                    ) {
                        1.0
                    } else {
                        keepProbability(logits, index).toFloat().toDouble()
                    }
                val startsWord =
                    if (family == TokenizerFamily.BERT) !token.startsWith("##") else startsSentencePieceWord(token)
                if (words.isEmpty() || forced || startsWord) {
                    words += OfficialWord(originals[token] ?: token, mutableListOf(probability))
                } else {
                    words.last().text += pure
                    words.last().probabilities += probability
                }
            }
            val scores = words.map { it.probabilities.average() }
            val weightedScores =
                buildList {
                    for ((index, word) in words.withIndex()) {
                        repeat(gptTokenizer.countTokensOrdinary(word.text)) { add(scores[index]) }
                    }
                }.sorted()
            if (weightedScores.isEmpty()) return ""

            val percentile = (100.0 * reduceRate + 1.0).toInt().coerceAtMost(100) / 100.0
            val position = percentile * weightedScores.lastIndex
            val lower = position.toInt()
            val upper = kotlin.math.ceil(position).toInt()
            val threshold = weightedScores[lower] + (weightedScores[upper] - weightedScores[lower]) * (position - lower)
            return decodeModelTokens(
                words.mapIndexedNotNull { index, word ->
                    val score = scores[index]
                    word.text.takeIf { score > threshold || (threshold == 1.0 && score == threshold) }
                },
            )
        }

        private fun decodeModelTokens(tokens: List<String>): String {
            if (family == TokenizerFamily.XLM_ROBERTA) {
                return tokens.joinToString("").removePrefix("▁").replace('▁', ' ')
            }
            return buildString {
                for ((index, token) in tokens.withIndex()) {
                    val piece =
                        when {
                            index == 0 -> token
                            token.startsWith("##") -> token.removePrefix("##")
                            else -> " $token"
                        }
                    append(WORDPIECE_CLEANUP.entries.fold(piece) { current, (from, to) -> current.replace(from, to) })
                }
            }
        }

        private fun forcedSpans(
            text: String,
            literals: Iterable<String>,
        ): List<TextSpan> {
            val matches =
                literals
                    .filter(String::isNotEmpty)
                    .flatMap { literal ->
                        sequence {
                            var start = text.indexOf(literal)
                            while (start >= 0) {
                                yield(TextSpan(start, start + literal.length))
                                start = text.indexOf(literal, start + 1)
                            }
                        }.toList()
                    }.sortedBy(TextSpan::start)
            return buildList {
                for (match in matches) {
                    val previous = lastOrNull()
                    if (previous != null && match.start < previous.end) {
                        this[lastIndex] = TextSpan(previous.start, maxOf(previous.end, match.end))
                    } else {
                        add(match)
                    }
                }
            }
        }

        private fun render(
            text: String,
            spans: List<TextSpan>,
        ): String =
            buildString {
                var end = -1
                for (span in spans.sortedBy { it.start }) {
                    if (span.end <= end) continue
                    if (end >= 0 && span.start > end && !last().isWhitespace() && !text[span.start].isWhitespace()) {
                        append(' ')
                    }
                    append(text, maxOf(end, span.start), span.end)
                    end = span.end
                }
            }

        /** Releases tokenizer and model resources held by this compressor instance. */
        override fun close() {
            tokenizer.use { predictor.close() }
        }

        private fun predict(
            ids: LongArray,
            mask: LongArray = LongArray(ids.size) { 1L },
        ): FloatArray = predictor.predict(ids, mask)
    }

/**
 * Result of a prompt compression operation.
 *
 * @property compressedText compressed text reconstructed from the kept tokens
 * @property originalTokenCount number of content tokens before compression
 * @property compressedTokenCount number of content tokens kept after compression
 */
data class CompressionResult(
    val compressedText: String,
    val originalTokenCount: Int,
    val compressedTokenCount: Int,
)

private data class OfficialWord(
    var text: String,
    val probabilities: MutableList<Double>,
)

private data class CliArgs(
    val modelPath: Path,
    val engine: InferenceEngine,
    val rate: Double,
    val text: String?,
    val forceTokens: Set<String>,
    val forceReserveDigits: Boolean,
    val officialBudget: Boolean,
) {
    companion object {
        fun parse(args: Array<String>): CliArgs {
            var modelPath: Path? = null
            var engine = InferenceEngine.ONNX
            var rate = 0.5
            var text: String? = null
            val forceTokens = linkedSetOf<String>()
            var forceReserveDigits = false
            var officialBudget = false

            var index = 0
            while (index < args.size) {
                when (val arg = args[index]) {
                    "--model-path" -> {
                        modelPath = Paths.get(requireValue(args, ++index, arg))
                    }

                    "--engine" -> {
                        engine =
                            when (requireValue(args, ++index, arg).lowercase()) {
                                "onnx" -> InferenceEngine.ONNX
                                "pytorch" -> InferenceEngine.PYTORCH
                                else -> error("--engine must be onnx or pytorch")
                            }
                    }

                    "--rate" -> {
                        rate = requireValue(args, ++index, arg).toDouble()
                    }

                    "--text" -> {
                        text = requireValue(args, ++index, arg)
                    }

                    "--force-token" -> {
                        forceTokens += requireValue(args, ++index, arg)
                    }

                    "--force-reserve-digits" -> {
                        forceReserveDigits = true
                    }

                    "--no-force-reserve-digits" -> {
                        forceReserveDigits = false
                    }

                    "--official-budget" -> {
                        officialBudget = true
                    }

                    "--help", "-h" -> {
                        printUsageAndExit()
                    }

                    else -> {
                        error("Unknown argument: $arg")
                    }
                }
                index++
            }

            return CliArgs(
                modelPath =
                    modelPath ?: Paths.get(
                        System.getProperty("user.home"),
                        if (engine == InferenceEngine.ONNX) DEFAULT_MODEL_DIR else DEFAULT_PYTORCH_DIR,
                    ),
                engine = engine,
                rate = rate,
                text = text,
                forceTokens = forceTokens,
                forceReserveDigits = forceReserveDigits,
                officialBudget = officialBudget,
            )
        }

        private fun requireValue(
            args: Array<String>,
            index: Int,
            option: String,
        ): String {
            require(index < args.size) { "Missing value for $option" }
            return args[index]
        }
    }
}

private fun keepProbability(
    logits: FloatArray,
    tokenIndex: Int,
): Double {
    val offset = tokenIndex * 2
    val dropLogit = logits[offset].toDouble()
    val keepLogit = logits[offset + 1].toDouble()
    val maxLogit = max(dropLogit, keepLogit)
    val drop = exp(dropLogit - maxLogit)
    val keep = exp(keepLogit - maxLogit)
    return keep / (drop + keep)
}

private fun formatRatio(
    kept: Int,
    original: Int,
): String {
    if (original == 0) {
        return "0.0000"
    }
    return "%.4f".format(kept.toDouble() / original.toDouble())
}

private fun printUsageAndExit(): Nothing {
    println(
        """
        Usage: ./gradlew run --args="--text 'your prompt here' [--rate 0.5]"

        Options:
          --model-path <path>              Path to the ONNX export or trained checkpoint directory.
          --engine <onnx|pytorch>          Inference engine. Default: onnx
          --rate <0.0-1.0>                 Fraction of words to remove. Default: 0.5
          --text <prompt>                  Prompt to compress. If omitted, stdin is used.
          --force-token <token>            Literal text to preserve. Repeatable. Official mode skips model special tokens.
          --force-reserve-digits           Protect digit words in word mode. In official mode, boost digit subwords.
          --official-budget                Use the GPT-3.5-weighted per-chunk percentile.
          --help                           Show this message.
        """.trimIndent(),
    )
    kotlin.system.exitProcess(0)
}

private val gptTokenizer by lazy { Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE) }

// Matches the Hugging Face WordPiece decoder used by BertTokenizerFast.
private val WORDPIECE_CLEANUP =
    mapOf(
        " ." to ".",
        " ?" to "?",
        " !" to "!",
        " ," to ",",
        " ' " to "'",
        " n't" to "n't",
        " 'm" to "'m",
        " do not" to " don't",
        " 's" to "'s",
        " 've" to "'ve",
        " 're" to "'re",
    )
