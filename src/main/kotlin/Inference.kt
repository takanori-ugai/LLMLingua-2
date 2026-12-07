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
import kotlin.io.path.readText

enum class InferenceEngine {
    ONNX,
    PYTORCH,
}

internal interface LogitModel : AutoCloseable {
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
) : LogitModel {
    private val manager = NDManager.newBaseManager(Device.cpu(), "PyTorch")
    private val model =
        try {
            val config = JsonParser.parseString(path.resolve("config.json").readText()).asJsonObject
            val classOne =
                config["id2label"]
                    ?.asJsonObject
                    ?.get("1")
                    ?.asString
                    ?.lowercase()
            require(classOne !in setOf("discard", "drop", "remove")) { "Class 1 must represent preservation" }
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
        require(ids.size <= model.maxPositions && ids.all { it in 0 until model.vocabularySize.toLong() }) {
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
