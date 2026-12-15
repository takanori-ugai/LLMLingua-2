package org.example.training

import ai.djl.Device
import ai.djl.engine.Engine
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import com.google.gson.JsonArray
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.security.MessageDigest
import java.util.HexFormat
import kotlin.io.path.exists
import kotlin.io.path.readText
import kotlin.io.path.writeText
import kotlin.random.Random

internal const val IGNORE_LABEL = -100

fun main(args: Array<String>) {
    if (args.isEmpty() || args.contentEquals(arrayOf("--help"))) {
        println(
            """
            Usage: ./gradlew trainKotlin --args="--dataset data.jsonl --base-model /path/to/mbert --output-dir build/kotlin-model"
            Options: --epochs 10 --batch-size 10 --learning-rate 1e-5 --seed 42 --device cpu
            Use --device gpu:0 to train on a CUDA device.
            """.trimIndent(),
        )
        return
    }
    val options = TrainOptions.parse(args)
    val base = options.base
    val output =
        if (options.output.exists() || Files.isSymbolicLink(options.output)) {
            options.output.toRealPath()
        } else {
            options.output.toAbsolutePath()
        }
    require(!Path.of("").toRealPath().startsWith(output)) {
        "Output directory must not be the current working directory or one of its ancestors"
    }
    require(!output.exists() || (Files.isDirectory(output) && Files.list(output).use { !it.findAny().isPresent })) {
        "Output directory must be empty or absent"
    }
    val config = JsonParser.parseString(base.resolve("config.json").readText()).asJsonObject
    val tokenizerFiles =
        listOf("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
            .filter { it == "tokenizer.json" || base.resolve(it).exists() }
            .associateWith { Files.readAllBytes(base.resolve(it)) }
    val data = readDataset(options.dataset, tokenizerFingerprint(tokenizerFiles.getValue("tokenizer.json")))
    val engine = Engine.getEngine("PyTorch")
    engine.setRandomSeed(options.seed)
    val random = Random(options.seed)
    val optimizer =
        Optimizer
            .adam()
            .optLearningRateTracker(Tracker.fixed(options.learningRate))
            .optEpsilon(1e-8f)
            .build()

    NDManager.newBaseManager(options.device, "PyTorch").use { manager ->
        val model = SafeTensorReader(base.resolve("model.safetensors")).use { Bert(config, manager, it) }
        for (example in data.training + data.validation) {
            require(example.ids.size in 3..model.maxPositions && example.ids.all { it in 0 until model.vocabularySize }) {
                "Dataset sequence length or token ID is outside the model vocabulary or position range"
            }
        }

        println("Sequences: train=${data.training.size}, validation=${data.validation.size}")
        val baseline = runEpoch(model, data.validation, options.batchSize, manager, engine)
        println("Initial validation loss: $baseline")
        var best = Double.POSITIVE_INFINITY
        for (epoch in 1..options.epochs) {
            val trainLoss = runEpoch(model, data.training.shuffled(random), options.batchSize, manager, engine, optimizer)
            val validationLoss = runEpoch(model, data.validation, options.batchSize, manager, engine)
            println("Epoch $epoch/${options.epochs}: train loss=$trainLoss, validation loss=$validationLoss")
            if (validationLoss < best) {
                saveCheckpoint(output, tokenizerFiles, config, model, epoch, trainLoss, validationLoss)
                best = validationLoss
            }
        }
    }
}

private class TrainOptions(
    val dataset: Path,
    val base: Path,
    val output: Path,
    val epochs: Int,
    val batchSize: Int,
    val learningRate: Float,
    val seed: Int,
    val device: Device,
) {
    companion object {
        fun parse(args: Array<String>): TrainOptions {
            val supported =
                setOf("--dataset", "--base-model", "--output-dir", "--epochs", "--batch-size", "--learning-rate", "--seed", "--device")
            require(args.size % 2 == 0) { "Each option requires a value" }
            val values = args.toList().chunked(2).associate { (option, value) -> option to value }
            require(values.keys.all { it in supported } && values.size * 2 == args.size) { "Unknown or repeated option" }

            fun required(name: String) = Path.of(requireNotNull(values[name]) { "Missing $name" })
            val epochs = values["--epochs"]?.toInt() ?: 10
            val batchSize = values["--batch-size"]?.toInt() ?: 10
            val learningRate = values["--learning-rate"]?.toFloat() ?: 1e-5f
            require(epochs > 0 && batchSize > 0 && learningRate.isFinite() && learningRate > 0) {
                "Epochs, batch size, and learning rate must be positive"
            }
            val device = values["--device"] ?: "cpu"
            require(device == "cpu" || device.matches(Regex("gpu:[0-9]+"))) { "Use --device cpu or --device gpu:N" }
            return TrainOptions(
                required("--dataset"),
                required("--base-model"),
                required("--output-dir"),
                epochs,
                batchSize,
                learningRate,
                values["--seed"]?.toInt() ?: 42,
                if (device == "cpu") Device.cpu() else Device.gpu(device.substringAfter(':').toInt()),
            )
        }
    }
}

private data class WordTarget(
    val label: Int,
    val tokenPositions: IntArray,
)

private data class Example(
    val ids: LongArray,
    val targets: List<WordTarget>,
)

private data class TrainingData(
    val training: List<Example>,
    val validation: List<Example>,
)

private fun readDataset(
    dataset: Path,
    tokenizerDigest: String,
): TrainingData =
    Files.newBufferedReader(dataset).use { reader ->
        val header = JsonParser.parseString(requireNotNull(reader.readLine()) { "Empty dataset" }).asJsonObject
        require(header["format"].asInt == 1) { "Unsupported dataset format" }
        require(tokenizerDigest == header["tokenizer_sha256"].asString) { "Dataset was encoded with a different tokenizer" }
        val training = mutableListOf<Example>()
        val validation = mutableListOf<Example>()
        reader.lineSequence().forEachIndexed { line, raw ->
            val row = JsonParser.parseString(raw).asJsonObject
            val ids = row["input_ids"].asJsonArray.map { it.asLong }.toLongArray()
            val labels = row["labels"].asJsonArray.map { it.asInt }
            val groups = row["word_groups"].asJsonArray.map { it.asInt }
            require(ids.size == labels.size && ids.size == groups.size) { "Invalid array lengths on line ${line + 2}" }
            require(labels.firstOrNull() == IGNORE_LABEL && labels.lastOrNull() == IGNORE_LABEL) {
                "Sequence boundaries must be masked on line ${line + 2}"
            }
            val targets =
                labels.indices
                    .filter { labels[it] != IGNORE_LABEL }
                    .groupBy { groups[it] }
                    .map { (group, positions) ->
                        val label = labels[positions.first()]
                        require(group >= 0 && label in 0..1 && positions.all { labels[it] == label }) {
                            "Invalid binary word label on line ${line + 2}"
                        }
                        WordTarget(label, positions.toIntArray())
                    }
            require(targets.isNotEmpty()) { "No labeled words on line ${line + 2}" }
            when (row["split"].asString) {
                "train" -> training.add(Example(ids, targets))
                "validation" -> validation.add(Example(ids, targets))
                else -> error("Invalid split on line ${line + 2}")
            }
        }
        require(training.isNotEmpty() && validation.isNotEmpty()) { "Both dataset splits must contain labeled examples" }
        TrainingData(training, validation)
    }

private fun runEpoch(
    model: Bert,
    data: List<Example>,
    batchSize: Int,
    manager: NDManager,
    engine: Engine,
    optimizer: Optimizer? = null,
): Double {
    var lossSum = 0.0
    var wordCount = 0L
    for (examples in data.chunked(batchSize)) {
        manager.newSubManager().use { scope ->
            val count = examples.sumOf { it.targets.size }
            val loss =
                if (optimizer == null) {
                    batchLoss(model, examples, scope, false).getFloat()
                } else {
                    engine.newGradientCollector().use { collector ->
                        val objective = batchLoss(model, examples, scope, true)
                        val value = objective.getFloat()
                        check(value.isFinite()) { "Non-finite training loss" }
                        collector.backward(objective)
                        value
                    }
                }
            check(loss.isFinite()) { "Non-finite loss" }
            lossSum += loss.toDouble() * count
            wordCount += count
        }
        if (optimizer != null) model.update(optimizer)
    }
    return lossSum / wordCount
}

private fun batchLoss(
    model: Bert,
    examples: List<Example>,
    manager: NDManager,
    training: Boolean,
): NDArray {
    val batch = examples.size
    val width = examples.maxOf { it.ids.size }
    val words = examples.maxOf { it.targets.size }
    val ids = LongArray(batch * width) { model.padId.toLong() }
    val mask = LongArray(batch * width)
    val pooling = FloatArray(batch * words * width)
    val targetClasses = FloatArray(batch * words * 2)
    for ((row, example) in examples.withIndex()) {
        example.ids.copyInto(ids, row * width)
        mask.fill(1L, row * width, row * width + example.ids.size)
        for ((word, target) in example.targets.withIndex()) {
            val index = row * words + word
            val weight = 1f / target.tokenPositions.size
            for (position in target.tokenPositions) pooling[index * width + position] = weight
            targetClasses[index * 2 + target.label] = 1f
        }
    }
    val inputShape = Shape(batch.toLong(), width.toLong())
    val probabilities = model.forward(manager.create(ids, inputShape), manager.create(mask, inputShape), training).softmax(-1)
    val averages = manager.create(pooling, Shape(batch.toLong(), words.toLong(), width.toLong())).batchMatMul(probabilities)
    val oneHot = manager.create(targetClasses, Shape(batch.toLong(), words.toLong(), 2))
    return averages
        .clip(java.lang.Float.MIN_NORMAL, 1f)
        .log()
        .mul(oneHot)
        .sum()
        .neg()
        .div(examples.sumOf { it.targets.size })
}

private fun saveCheckpoint(
    output: Path,
    tokenizerFiles: Map<String, ByteArray>,
    config: JsonObject,
    model: Bert,
    epoch: Int,
    train: Double,
    validation: Double,
) {
    Files.createDirectories(output.parent)
    val workspace = Files.createTempDirectory(output.parent, ".checkpoint-")
    val candidate = workspace.resolve("candidate")
    val previous = workspace.resolve("previous")
    try {
        Files.createDirectory(candidate)
        writeCheckpoint(candidate, tokenizerFiles, config, model, epoch, train, validation)
        if (Files.exists(output)) {
            Files.move(output, previous, ATOMIC_MOVE)
        }
        try {
            Files.move(candidate, output, ATOMIC_MOVE)
        } catch (error: Exception) {
            if (Files.exists(previous)) {
                try {
                    Files.move(previous, output, ATOMIC_MOVE)
                } catch (rollback: Exception) {
                    error.addSuppressed(rollback)
                    throw IllegalStateException("Previous checkpoint is available at $previous", error)
                }
            }
            throw error
        }
        previous.toFile().deleteRecursively()
    } finally {
        // Retain the backup if rollback itself failed.
        if (!Files.exists(previous)) workspace.toFile().deleteRecursively()
    }
}

private fun writeCheckpoint(
    output: Path,
    tokenizerFiles: Map<String, ByteArray>,
    config: JsonObject,
    model: Bert,
    epoch: Int,
    train: Double,
    validation: Double,
) {
    for ((name, contents) in tokenizerFiles) {
        Files.write(output.resolve(name), contents)
    }
    val savedConfig = config.deepCopy()
    savedConfig.add("architectures", JsonArray().apply { add("BertForTokenClassification") })
    savedConfig.add(
        "id2label",
        JsonObject().apply {
            addProperty("0", "discard")
            addProperty("1", "preserve")
        },
    )
    savedConfig.add(
        "label2id",
        JsonObject().apply {
            addProperty("discard", 0)
            addProperty("preserve", 1)
        },
    )
    savedConfig.addProperty("torch_dtype", "float32")
    output.resolve("config.json").writeText(savedConfig.toString() + "\n")
    saveSafeTensors(output.resolve("model.safetensors"), model.weights)
    val metrics =
        JsonObject().apply {
            addProperty("epoch", epoch)
            addProperty("train_loss", train)
            addProperty("validation_loss", validation)
        }
    output.resolve("training_metrics.json").writeText(metrics.toString() + "\n")
}

internal fun tokenizerFingerprint(contents: ByteArray): String =
    HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(contents))
