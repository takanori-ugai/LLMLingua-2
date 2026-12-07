package org.example

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.repository.zoo.Criteria
import ai.djl.translate.NoopTranslator
import com.google.gson.JsonParser
import org.example.training.Bert
import org.example.training.SafeTensorReader
import java.nio.file.Path
import kotlin.io.path.exists
import kotlin.io.path.readText

enum class InferenceEngine {
    ONNX,
    PYTORCH,
}

internal interface LogitModel : AutoCloseable {
    val sequenceLimit: Int

    fun predict(
        ids: LongArray,
        mask: LongArray,
    ): FloatArray
}

internal class OnnxLogitModel
    @JvmOverloads
    constructor(
        path: Path,
        private val family: TokenizerFamily = TokenizerFamily.BERT,
    ) : LogitModel {
        override val sequenceLimit =
            path.resolve("config.json").let { config ->
                if (config.exists()) {
                    val positions = JsonParser.parseString(config.readText()).asJsonObject["max_position_embeddings"]?.asInt
                    sequenceLimit(positions, family)
                } else {
                    MAX_SEQUENCE_LENGTH
                }
            }

        init {
            // ONNX tensors used here do not need DJL's PyTorch fallback.
            System.setProperty("ai.djl.onnx.disable_alternative", "true")
        }

        private val model =
            Criteria
                .builder()
                .setTypes(NDList::class.java, NDList::class.java)
                .optModelPath(path)
                .optEngine("OnnxRuntime")
                .optTranslator(NoopTranslator())
                .build()
                .loadModel()
        private val predictor =
            try {
                model.newPredictor()
            } catch (error: Throwable) {
                model.use { throw error }
            }

        override fun predict(
            ids: LongArray,
            mask: LongArray,
        ): FloatArray =
            model.ndManager.newSubManager().use { scope ->
                val shape = Shape(1, ids.size.toLong())
                NDList(
                    scope.create(ids, shape).apply { name = "input_ids" },
                    scope.create(mask, shape).apply { name = "attention_mask" },
                ).use { inputs ->
                    if (family == TokenizerFamily.BERT) {
                        inputs.add(scope.create(LongArray(ids.size), shape).apply { name = "token_type_ids" })
                    }
                    predictor.predict(inputs).use { outputs -> outputs.singletonOrThrow().toFloatArray() }
                }
            }

        override fun close() {
            model.use { predictor.close() }
        }
    }

internal class PyTorchLogitModel(
    path: Path,
    family: TokenizerFamily,
) : LogitModel {
    override val sequenceLimit: Int
    private val manager = NDManager.newBaseManager(Device.cpu(), "PyTorch")
    private val model =
        try {
            val config = JsonParser.parseString(path.resolve("config.json").readText()).asJsonObject
            val labels = config["id2label"]?.asJsonObject
            val classZero =
                labels
                    ?.get("0")
                    ?.asString
                    ?.trim()
                    ?.lowercase()
            val classOne =
                labels
                    ?.get("1")
                    ?.asString
                    ?.trim()
                    ?.lowercase()
            require(classZero !in setOf("keep", "preserve", "retain") && classOne !in setOf("delete", "discard", "drop", "remove")) {
                "Class 1 must represent preservation"
            }
            sequenceLimit = sequenceLimit(config["max_position_embeddings"].asInt, family)
            SafeTensorReader(path.resolve("model.safetensors")).use { checkpoint ->
                Bert(config, manager, checkpoint, trainable = false)
            }
        } catch (error: Throwable) {
            manager.use { throw error }
        }

    override fun predict(
        ids: LongArray,
        mask: LongArray,
    ): FloatArray {
        require(ids.size <= sequenceLimit && ids.all { it in 0 until model.vocabularySize.toLong() }) {
            "Input exceeds the BERT checkpoint's vocabulary or position limit"
        }
        return manager.newSubManager().use { scope ->
            val shape = Shape(1, ids.size.toLong())
            model.forward(scope.create(ids, shape), scope.create(mask, shape), training = false).toFloatArray()
        }
    }

    override fun close() {
        manager.close()
    }
}

private fun sequenceLimit(
    positions: Int?,
    family: TokenizerFamily,
): Int {
    val reservedPositions = if (family == TokenizerFamily.XLM_ROBERTA) family.padId.toInt() + 1 else 0
    val limit = positions?.minus(reservedPositions)?.coerceAtMost(MAX_SEQUENCE_LENGTH) ?: MAX_SEQUENCE_LENGTH
    require(limit > 2) { "The checkpoint must support at least one content token and two boundary tokens" }
    return limit
}
