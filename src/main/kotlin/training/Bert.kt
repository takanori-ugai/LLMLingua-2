package org.example.training

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.training.optimizer.Optimizer
import com.google.gson.JsonObject
import kotlin.math.sqrt

internal class Bert(
    config: JsonObject,
    manager: NDManager,
    checkpoint: SafeTensorReader,
    trainable: Boolean = true,
) {
    private val roberta = config["model_type"].asString == "xlm-roberta"
    private val prefix = if (roberta) "roberta" else "bert"
    private val hidden = config["hidden_size"].asLong
    private val heads = config["num_attention_heads"].asLong
    private val headSize = hidden / heads
    private val layers = config["num_hidden_layers"].asInt
    private val intermediate = config["intermediate_size"].asLong
    private val epsilon = config["layer_norm_eps"]?.asFloat ?: 1e-12f
    private val hiddenDropout = config["hidden_dropout_prob"].asFloat
    private val attentionDropout = config["attention_probs_dropout_prob"].asFloat
    private val classifierDropout = config["classifier_dropout"]?.takeUnless { it.isJsonNull }?.asFloat ?: hiddenDropout
    val vocabularySize = config["vocab_size"].asInt
    val maxPositions = config["max_position_embeddings"].asInt
    val padId = config["pad_token_id"].asInt
    private val parameters = linkedMapOf<String, NDArray>()
    val weights: Map<String, NDArray> get() = parameters

    init {
        require(
            (config["model_type"].asString == "bert" || (roberta && !trainable)) &&
                config["hidden_act"].asString == "gelu" &&
                (config["position_embedding_type"]?.asString ?: "absolute") == "absolute" &&
                hidden % heads == 0L &&
                config["is_decoder"]?.asBoolean != true,
        ) { "Expected mBERT or an XLM-RoBERTa checkpoint for inference" }

        fun parameter(
            name: String,
            shape: Shape,
            classifier: Boolean = false,
        ) {
            val loaded = checkpoint.load(name, shape, manager)
            val weight =
                loaded ?: when {
                    !trainable || !classifier ||
                        config["architectures"]?.asJsonArray?.any { it.asString == "BertForTokenClassification" } == true -> {
                        error("Missing checkpoint tensor $name")
                    }

                    name.endsWith(".bias") -> {
                        manager.zeros(shape)
                    }

                    else -> {
                        manager.randomNormal(0f, config["initializer_range"].asFloat, shape, DataType.FLOAT32)
                    }
                }
            if (trainable) weight.setRequiresGradient(true)
            parameters[name] = weight
        }

        fun dense(
            name: String,
            input: Long,
            output: Long,
            classifier: Boolean = false,
        ) {
            parameter("$name.weight", Shape(output, input), classifier)
            parameter("$name.bias", Shape(output), classifier)
        }

        fun norm(name: String) {
            parameter("$name.weight", Shape(hidden))
            parameter("$name.bias", Shape(hidden))
        }

        parameter("$prefix.embeddings.word_embeddings.weight", Shape(vocabularySize.toLong(), hidden))
        parameter("$prefix.embeddings.position_embeddings.weight", Shape(maxPositions.toLong(), hidden))
        parameter("$prefix.embeddings.token_type_embeddings.weight", Shape(config["type_vocab_size"].asLong, hidden))
        norm("$prefix.embeddings.LayerNorm")
        for (layer in 0 until layers) {
            val name = "$prefix.encoder.layer.$layer"
            for (projection in listOf("query", "key", "value")) {
                dense("$name.attention.self.$projection", hidden, hidden)
            }
            dense("$name.attention.output.dense", hidden, hidden)
            norm("$name.attention.output.LayerNorm")
            dense("$name.intermediate.dense", hidden, intermediate)
            dense("$name.output.dense", intermediate, hidden)
            norm("$name.output.LayerNorm")
        }
        dense("classifier", hidden, 2, classifier = true)
    }

    fun forward(
        ids: NDArray,
        mask: NDArray,
        training: Boolean,
    ): NDArray {
        val manager = ids.manager
        manager.tempAttachAll(*parameters.values.toTypedArray())
        val batch = ids.shape[0]
        val length = ids.shape[1]
        val position =
            if (roberta) {
                val valid = ids.neq(padId).toType(DataType.INT64, false)
                valid.cumSum(1).mul(valid).add(padId)
            } else {
                manager.arange(0, length.toInt(), 1, DataType.INT64)
            }
        val tokenTypes = manager.zeros(Shape(1, 1), DataType.INT64)
        val embeddings =
            embedding("word", ids, Shape(batch, length, hidden))
                .add(embedding("position", position, Shape(if (roberta) batch else 1, length, hidden)))
                .add(embedding("token_type", tokenTypes, Shape(1, 1, hidden)))
        var states = dropout(norm(embeddings, "$prefix.embeddings.LayerNorm"), hiddenDropout, training)
        val attentionMask =
            mask
                .toType(DataType.FLOAT32, false)
                .sub(1f)
                .mul(10000f)
                .reshape(batch, 1, 1, length)
        for (layer in 0 until layers) {
            val name = "$prefix.encoder.layer.$layer"
            val query = projection(states, "$name.attention.self.query", batch, length)
            val key = projection(states, "$name.attention.self.key", batch, length)
            val value = projection(states, "$name.attention.self.value", batch, length)
            val attention =
                query
                    .batchMatMul(key.transpose(0, 2, 1))
                    .div(sqrt(headSize.toDouble()).toFloat())
                    .reshape(batch, heads, length, length)
                    .add(attentionMask)
                    .softmax(-1)
            val context =
                dropout(attention, attentionDropout, training)
                    .reshape(batch * heads, length, length)
                    .batchMatMul(value)
                    .reshape(batch, heads, length, headSize)
                    .transpose(0, 2, 1, 3)
                    .reshape(batch, length, hidden)
            val projected = dropout(dense(context, "$name.attention.output.dense"), hiddenDropout, training)
            val attended = norm(states.add(projected), "$name.attention.output.LayerNorm")
            val feedForward = Activation.gelu(dense(attended, "$name.intermediate.dense"))
            val output = dropout(dense(feedForward, "$name.output.dense"), hiddenDropout, training)
            states = norm(attended.add(output), "$name.output.LayerNorm")
        }
        return dense(dropout(states, classifierDropout, training), "classifier")
    }

    fun update(optimizer: Optimizer) {
        for ((name, parameter) in parameters) {
            check(parameter.hasGradient()) { "Missing gradient for $name" }
            parameter.gradient.use { gradient ->
                parameter.stopGradient().use { weight ->
                    optimizer.update(name, weight, gradient)
                }
                gradient.muli(0f)
            }
        }
    }

    private fun embedding(
        name: String,
        ids: NDArray,
        shape: Shape,
    ): NDArray =
        parameters
            .getValue("$prefix.embeddings.${name}_embeddings.weight")
            .gatherNd(ids.reshape(1, ids.shape.size()))
            .reshape(shape)

    private fun projection(
        input: NDArray,
        name: String,
        batch: Long,
        length: Long,
    ): NDArray =
        dense(input, name)
            .reshape(batch, length, heads, headSize)
            .transpose(0, 2, 1, 3)
            .reshape(batch * heads, length, headSize)

    private fun dense(
        input: NDArray,
        name: String,
    ): NDArray = input.matMul(parameters.getValue("$name.weight").transpose()).add(parameters.getValue("$name.bias"))

    private fun norm(
        input: NDArray,
        name: String,
    ): NDArray =
        input.ndArrayInternal
            .layerNorm(input, Shape(hidden), parameters.getValue("$name.weight"), parameters.getValue("$name.bias"), epsilon)
            .singletonOrThrow()

    private fun dropout(
        input: NDArray,
        probability: Float,
        training: Boolean,
    ): NDArray =
        if (training && probability > 0f) {
            input.ndArrayInternal.dropout(input, probability, true).singletonOrThrow()
        } else {
            input
        }
}
