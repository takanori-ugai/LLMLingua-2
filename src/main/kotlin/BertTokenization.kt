package org.example

import ai.djl.huggingface.tokenizers.Encoding
import java.text.BreakIterator
import java.util.Locale

internal const val MAX_SEQUENCE_LENGTH = 512
internal const val MAX_CONTENT_TOKENS = MAX_SEQUENCE_LENGTH - 2

internal enum class TokenizerFamily(
    val specialTokens: Set<String>,
    val padId: Long,
) {
    BERT(setOf("[CLS]", "[SEP]", "[PAD]", "[MASK]", "[UNK]"), 0),
    XLM_ROBERTA(setOf("<s>", "</s>", "<pad>", "<mask>", "<unk>"), 1),
}

private const val ASCII_PUNCTUATION = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"

internal fun startsSentencePieceWord(token: String): Boolean = token.startsWith('▁') || (token.length == 1 && token[0] in ASCII_PUNCTUATION)

internal data class TextSpan(
    val start: Int,
    val end: Int,
)

internal data class Word(
    val firstToken: Int,
    val endToken: Int,
    val source: TextSpan,
) {
    val tokenCount: Int get() = endToken - firstToken
}

internal fun bertWords(
    text: String,
    encoding: Encoding,
    family: TokenizerFamily = TokenizerFamily.BERT,
    maxContentTokens: Int = MAX_CONTENT_TOKENS,
): List<Word> {
    // DJL reports offsets in Unicode code points; String indices use UTF-16.
    val offsets = IntArray(text.codePointCount(0, text.length) + 1)
    for (index in 1..offsets.lastIndex) {
        val previous = offsets[index - 1]
        offsets[index] = previous + Character.charCount(text.codePointAt(previous))
    }
    val words = mutableListOf<Word>()
    // Metaspace marks whitespace. Unicode word boundaries also handle unspaced text.
    val boundaries =
        if (family == TokenizerFamily.XLM_ROBERTA) {
            val iterator = BreakIterator.getWordInstance(Locale.ROOT).apply { setText(text) }
            BooleanArray(text.length + 1).apply {
                var boundary = iterator.first()
                while (boundary != BreakIterator.DONE) {
                    this[boundary] = true
                    boundary = iterator.next()
                }
            }
        } else {
            null
        }
    for (index in encoding.ids.indices) {
        val span = encoding.charTokenSpans[index] ?: continue
        val start = offsets[span.start]
        val end = offsets[span.end]
        val trimmedStart =
            if (family == TokenizerFamily.XLM_ROBERTA) {
                (start until end).firstOrNull { !text[it].isWhitespace() } ?: end
            } else {
                start
            }
        val source = TextSpan(trimmedStart, end)
        val continues =
            when (family) {
                TokenizerFamily.BERT -> {
                    index > 0 && encoding.wordIds[index] == encoding.wordIds[index - 1]
                }

                TokenizerFamily.XLM_ROBERTA -> {
                    (!startsSentencePieceWord(encoding.tokens[index]) && boundaries?.get(source.start) != true) ||
                        (index > 0 && encoding.tokens[index - 1] == "▁")
                }
            }
        if (words.isNotEmpty() && continues && words.last().tokenCount < maxContentTokens) {
            val word = words.last()
            words[words.lastIndex] =
                Word(word.firstToken, index + 1, TextSpan(minOf(word.source.start, source.start), maxOf(word.source.end, source.end)))
        } else {
            words += Word(index, index + 1, source)
        }
    }
    return words
}

internal fun bertChunkRanges(
    text: String,
    words: List<Word>,
    maxContentTokens: Int = MAX_CONTENT_TOKENS,
): Sequence<IntRange> =
    sequence {
        var start = 0
        while (start < words.size) {
            val firstToken = words[start].firstToken
            var end = start
            var sentenceEnd = start
            while (end < words.size && words[end].endToken - firstToken <= maxContentTokens) {
                val previous = words[end++].source
                if (end < words.size) {
                    val next = words[end].source
                    if (
                        (previous.end > previous.start && text[previous.end - 1] in CHUNK_END_TOKENS) ||
                        (next.start > previous.end && '\n' in text.substring(previous.end, next.start))
                    ) {
                        sentenceEnd = end
                    }
                }
            }
            check(end > start) { "A single tokenizer word exceeds the BERT input window" }
            if (end < words.size && sentenceEnd > start) {
                end = sentenceEnd
            }
            yield(start until end)
            start = end
        }
    }

private val CHUNK_END_TOKENS = setOf('.', '!', '?', '。', '！', '？')
