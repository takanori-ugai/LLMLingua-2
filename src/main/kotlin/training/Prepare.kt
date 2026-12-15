package org.example.training

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import com.google.gson.JsonArray
import com.google.gson.JsonObject
import com.ibm.icu.lang.UCharacter
import opennlp.tools.lemmatizer.LemmatizerME
import opennlp.tools.lemmatizer.LemmatizerModel
import opennlp.tools.postag.POSModel
import opennlp.tools.postag.POSTaggerME
import opennlp.tools.tokenize.TokenizerME
import opennlp.tools.tokenize.TokenizerModel
import org.apache.hadoop.conf.Configuration
import org.apache.parquet.example.data.Group
import org.apache.parquet.hadoop.ParquetReader
import org.apache.parquet.hadoop.example.GroupReadSupport
import org.example.TextSpan
import org.example.bertChunkRanges
import org.example.bertWords
import java.io.IOException
import java.io.InputStream
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.net.http.HttpTimeoutException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption
import java.time.Duration
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.random.Random

private const val DATASET_REVISION = "9b8098be677863e6f8248085d2ba714d2b7845b7"
private const val DATASET_URL =
    "https://huggingface.co/datasets/microsoft/MeetingBank-LLMCompressed/resolve/$DATASET_REVISION/data/train-00000-of-00001.parquet"

fun main(args: Array<String>) {
    if (args.isEmpty() || args.contentEquals(arrayOf("--help"))) {
        println(
            """
            Usage: ./gradlew prepareKotlin --args="--base-model build/mbert-base --output build/meetingbank.jsonl"
            Options: --input-parquet PATH --window-radius 200 --seed 42
            Without --input-parquet, downloads the pinned public MeetingBank release.
            """.trimIndent(),
        )
        return
    }
    val options = PrepareOptions.parse(args)
    val tokenizerPath = options.base.resolve("tokenizer.json")
    require(Files.isRegularFile(tokenizerPath)) { "Missing BERT tokenizer: $tokenizerPath" }
    require(!Files.exists(options.output)) { "Prepared dataset already exists: ${options.output}" }

    val language = EnglishWords()
    val annotated =
        if (options.input == null) {
            withDownloadedDataset { readAnnotations(it, language, options.radius) }
        } else {
            readAnnotations(options.input, language, options.radius)
        }
    val afterVr = removeUpperTail(annotated, 5, AnnotatedChunk::variationRate)
    val kept = removeUpperTail(afterVr, 10, AnnotatedChunk::alignmentGap)
    println("Chunks: annotated=${annotated.size}, after VR=${afterVr.size}, after AG=${kept.size}")

    val meetings =
        kept
            .map { it.meeting }
            .distinct()
            .sorted()
            .shuffled(Random(options.seed))
    require(meetings.size >= 2) { "At least two meetings must remain after filtering" }
    val validationIds = meetings.take(maxOf(1, meetings.size / 5)).toSet()
    val tokenizerBytes = Files.readAllBytes(tokenizerPath)
    HuggingFaceTokenizer
        .newInstance(tokenizerBytes.inputStream(), mapOf("truncation" to "false", "padding" to "false"))
        .use { tokenizer ->
            val empty = tokenizer.encode("")
            require(empty.tokens.contentEquals(arrayOf("[CLS]", "[SEP]"))) { "Expected an mBERT tokenizer with CLS and SEP boundaries" }
            writeDataset(options.output, tokenizerFingerprint(tokenizerBytes), tokenizer, kept, validationIds)
        }
}

private data class PrepareOptions(
    val base: Path,
    val output: Path,
    val input: Path?,
    val radius: Int,
    val seed: Int,
) {
    companion object {
        fun parse(args: Array<String>): PrepareOptions {
            val supported = setOf("--base-model", "--output", "--input-parquet", "--window-radius", "--seed")
            require(args.size % 2 == 0) { "Each option requires a value" }
            val values = args.toList().chunked(2).associate { (option, value) -> option to value }
            require(values.keys.all { it in supported } && values.size * 2 == args.size) { "Unknown or repeated option" }

            fun required(name: String) = Path.of(requireNotNull(values[name]) { "Missing $name" })
            val radius = values["--window-radius"]?.toInt() ?: 200
            require(radius > 0) { "Window radius must be positive" }
            return PrepareOptions(
                required("--base-model"),
                required("--output").toAbsolutePath(),
                values["--input-parquet"]?.let { Path.of(it) },
                radius,
                values["--seed"]?.toInt() ?: 42,
            )
        }
    }
}

private class EnglishWords {
    private val tokenizer = model("tokens") { TokenizerME(TokenizerModel(it)) }
    private val tagger = model("pos") { POSTaggerME(POSModel(it)) }
    private val lemmatizer = model("lemmas") { LemmatizerME(LemmatizerModel(it)) }

    fun tokenize(text: String): List<LemmaSpan> {
        val spans = tokenizer.tokenizePos(text)
        if (spans.isEmpty()) return emptyList()
        val tokens = spans.map { text.substring(it.start, it.end) }.toTypedArray()
        val lemmas = lemmatizer.lemmatize(tokens, tagger.tag(tokens))
        return spans.indices.map { index ->
            val lemma = lemmas[index].takeUnless { it.isNullOrBlank() || it == "O" } ?: tokens[index]
            LemmaSpan(TextSpan(spans[index].start, spans[index].end), UCharacter.foldCase(lemma, true))
        }
    }

    private fun <T> model(
        kind: String,
        load: (InputStream) -> T,
    ): T {
        val path = "/opennlp-en-ud-ewt-$kind-1.3-2.5.4.bin"
        return checkNotNull(javaClass.getResourceAsStream(path)) { "Missing OpenNLP model $path" }.use(load)
    }
}

private data class LemmaSpan(
    val span: TextSpan,
    val lemma: String,
)

private data class AnnotatedChunk(
    val meeting: Int,
    val chunk: Int,
    val text: String,
    val spans: List<TextSpan>,
    val labels: IntArray,
    val variationRate: Double,
    val alignmentGap: Double,
)

private fun annotate(
    meeting: Int,
    chunk: Int,
    text: String,
    source: List<LemmaSpan>,
    target: List<LemmaSpan>,
    radius: Int,
): AnnotatedChunk {
    val positions = source.indices.groupBy { source[it].lemma }
    val targetLemmas = target.map { it.lemma }
    val distinct = targetLemmas.toSet()
    val variationRate =
        if (distinct.isEmpty()) 1.0 else distinct.count { it !in positions }.toDouble() / distinct.size
    val labels = IntArray(source.size)
    var previous = 0
    var hits = 0
    var matches = 0
    for (lemma in targetLemmas) {
        val candidates = positions[lemma] ?: continue
        hits++
        val lowerBound = candidates.binarySearch(previous - radius)
        val firstCandidate = if (lowerBound >= 0) lowerBound else -lowerBound - 1
        val match =
            candidates
                .subList(firstCandidate, candidates.size)
                .asSequence()
                .takeWhile { it - previous <= radius }
                .filter { labels[it] == 0 }
                .minWithOrNull(compareBy<Int> { abs(it - previous) }.thenBy { it < previous })
        if (match != null) {
            labels[match] = 1
            previous = match
            matches++
        }
    }
    val alignmentGap = (hits - matches).toDouble() / source.size
    return AnnotatedChunk(meeting, chunk, text, source.map { it.span }, labels, variationRate, alignmentGap)
}

private fun readAnnotations(
    path: Path,
    language: EnglishWords,
    radius: Int,
): List<AnnotatedChunk> =
    buildList {
        val config =
            Configuration().apply {
                set(
                    "parquet.read.schema",
                    """
                    message schema {
                      optional group prompt_list (LIST) {
                        repeated group list { optional binary element (STRING); }
                      }
                      optional group compressed_prompt_list (LIST) {
                        repeated group list { optional binary element (STRING); }
                      }
                    }
                    """.trimIndent(),
                )
            }
        ParquetReader
            .builder(
                GroupReadSupport(),
                org.apache.hadoop.fs
                    .Path(path.toUri()),
            ).withConf(config)
            .build()
            .use { reader ->
                var meeting = 0
                while (true) {
                    val row = reader.read() ?: break
                    val source = row.strings("prompt_list")
                    val target = row.strings("compressed_prompt_list")
                    require(source.size == target.size) { "Meeting row $meeting has unequal source and compressed chunk counts" }
                    for (index in source.indices) {
                        val words = language.tokenize(source[index])
                        if (words.isNotEmpty()) {
                            add(annotate(meeting, index, source[index], words, language.tokenize(target[index]), radius))
                        }
                    }
                    meeting++
                }
            }
    }

private fun Group.strings(field: String): List<String> {
    require(getFieldRepetitionCount(field) == 1) { "Missing Parquet list $field" }
    val container = getGroup(field, 0)
    return List(container.getFieldRepetitionCount("list")) { index ->
        val element = container.getGroup("list", index)
        require(element.getFieldRepetitionCount("element") == 1) { "Null chunk in Parquet list $field" }
        element.getString("element", 0)
    }
}

private fun removeUpperTail(
    chunks: List<AnnotatedChunk>,
    percent: Int,
    metric: (AnnotatedChunk) -> Double,
): List<AnnotatedChunk> {
    val count = chunks.size * percent / 100
    val excluded =
        chunks.indices
            .sortedByDescending { metric(chunks[it]) }
            .take(count)
            .toSet()
    return chunks.filterIndexed { index, _ -> index !in excluded }
}

private fun labelsForWords(
    chunk: AnnotatedChunk,
    sources: List<TextSpan>,
): IntArray {
    var firstCandidate = 0
    return IntArray(sources.size) { word ->
        val span = sources[word]
        while (firstCandidate < chunk.spans.size && chunk.spans[firstCandidate].end <= span.start) firstCandidate++
        var bestOverlap = 0
        var label = IGNORE_LABEL
        for (index in firstCandidate until chunk.spans.size) {
            val annotation = chunk.spans[index]
            if (annotation.start >= span.end) break
            val overlap = minOf(span.end, annotation.end) - maxOf(span.start, annotation.start)
            if (overlap > bestOverlap) {
                bestOverlap = overlap
                label = chunk.labels[index]
            }
        }
        label
    }
}

private fun writeDataset(
    output: Path,
    tokenizerDigest: String,
    tokenizer: HuggingFaceTokenizer,
    chunks: List<AnnotatedChunk>,
    validationIds: Set<Int>,
) {
    Files.createDirectories(output.parent)
    val staging = Files.createTempFile(output.parent, ".meetingbank-", ".jsonl")
    try {
        var training = 0
        var validation = 0
        Files.newBufferedWriter(staging).use { writer ->
            val header =
                JsonObject().apply {
                    addProperty("format", 1)
                    addProperty("tokenizer_sha256", tokenizerDigest)
                    addProperty("annotation", "OpenNLP English UD EWT 1.3.0")
                }
            writer.appendLine(header.toString())
            for (chunk in chunks) {
                val encoding = tokenizer.encode(chunk.text)
                val words = bertWords(chunk.text, encoding)
                val labels = labelsForWords(chunk, words.map { it.source })
                val isValidation = chunk.meeting in validationIds
                for (range in bertChunkRanges(chunk.text, words)) {
                    if (range.none { labels[it] != IGNORE_LABEL }) continue
                    val inputIds = JsonArray().apply { add(encoding.ids.first()) }
                    val tokenLabels = JsonArray().apply { add(IGNORE_LABEL) }
                    val groups = JsonArray().apply { add(-1) }
                    for ((group, index) in range.withIndex()) {
                        val word = words[index]
                        for (token in word.firstToken until word.endToken) {
                            inputIds.add(encoding.ids[token])
                            tokenLabels.add(labels[index])
                            groups.add(group)
                        }
                    }
                    inputIds.add(encoding.ids.last())
                    tokenLabels.add(IGNORE_LABEL)
                    groups.add(-1)
                    val row =
                        JsonObject().apply {
                            addProperty("split", if (isValidation) "validation" else "train")
                            addProperty("meeting", chunk.meeting)
                            addProperty("chunk", chunk.chunk)
                            add("input_ids", inputIds)
                            add("labels", tokenLabels)
                            add("word_groups", groups)
                        }
                    writer.appendLine(row.toString())
                    if (isValidation) validation++ else training++
                }
            }
        }
        require(training > 0 && validation > 0) { "Training and validation must each contain a labeled sequence" }
        Files.move(staging, output)
        println("Sequences: train=$training, validation=$validation")
        println("Prepared Kotlin training data: $output")
    } finally {
        Files.deleteIfExists(staging)
    }
}

private fun <T> withDownloadedDataset(read: (Path) -> T): T {
    val temporary = Files.createTempFile("meetingbank-", ".parquet")
    try {
        println("Downloading public MeetingBank revision $DATASET_REVISION")
        downloadDataset(URI.create(DATASET_URL), temporary, Duration.ofMinutes(10))
        return read(temporary)
    } finally {
        Files.deleteIfExists(temporary)
    }
}

internal fun downloadDataset(
    uri: URI,
    destination: Path,
    timeout: Duration,
) {
    val deadline = System.nanoTime() + timeout.toNanos()
    HttpClient
        .newBuilder()
        .followRedirects(HttpClient.Redirect.NORMAL)
        .connectTimeout(Duration.ofSeconds(30))
        .build()
        .use { client ->
            val request =
                HttpRequest
                    .newBuilder(uri)
                    .timeout(timeout)
                    .GET()
                    .build()
            val response = client.send(request, HttpResponse.BodyHandlers.ofInputStream())
            response.body().use { body ->
                check(response.statusCode() == 200) { "MeetingBank download failed with HTTP ${response.statusCode()}" }
                Executors.newSingleThreadScheduledExecutor().use { timer ->
                    val expired = AtomicBoolean()
                    val cancellation =
                        timer.schedule({
                            expired.set(true)
                            body.close()
                        }, deadline - System.nanoTime(), TimeUnit.NANOSECONDS)
                    try {
                        Files.newOutputStream(destination, StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING).use {
                            body.transferTo(it)
                        }
                    } catch (error: IOException) {
                        if (expired.get()) throw HttpTimeoutException("MeetingBank download exceeded $timeout").apply { initCause(error) }
                        throw error
                    } finally {
                        cancellation.cancel(false)
                    }
                    if (expired.get() || System.nanoTime() >= deadline) {
                        throw HttpTimeoutException("MeetingBank download exceeded $timeout")
                    }
                }
            }
        }
}
