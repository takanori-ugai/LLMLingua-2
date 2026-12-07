package org.example

import ai.djl.huggingface.tokenizers.Encoding

internal const val MAX_SEQUENCE_LENGTH = 512
internal const val MAX_CONTENT_TOKENS = MAX_SEQUENCE_LENGTH - 2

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
): List<Word> {
    // DJL reports offsets in Unicode code points; String indices use UTF-16.
    val offsets = IntArray(text.codePointCount(0, text.length) + 1)
    for (index in 1..offsets.lastIndex) {
        val previous = offsets[index - 1]
        offsets[index] = previous + Character.charCount(text.codePointAt(previous))
    }
    val words = mutableListOf<Word>()
    for (index in encoding.ids.indices) {
        val span = encoding.charTokenSpans[index] ?: continue
        val source = TextSpan(offsets[span.start], offsets[span.end])
        if (words.isNotEmpty() && encoding.wordIds[index] == encoding.wordIds[index - 1]) {
            val word = words.last()
            words[words.lastIndex] = Word(word.firstToken, index + 1, TextSpan(word.source.start, source.end))
        } else {
            words += Word(index, index + 1, source)
        }
    }
    return words
}

internal fun bertChunkRanges(
    text: String,
    words: List<Word>,
): Sequence<IntRange> =
    sequence {
        var start = 0
        while (start < words.size) {
            val firstToken = words[start].firstToken
            var end = start
            var sentenceEnd = start
            while (end < words.size && words[end].endToken - firstToken <= MAX_CONTENT_TOKENS) {
                val previous = words[end++].source
                if (end < words.size) {
                    val next = words[end].source
                    if (text[previous.end - 1] in CHUNK_END_TOKENS || '\n' in text.substring(previous.end, next.start)) {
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
