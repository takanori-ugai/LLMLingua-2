package org.example.training

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import com.google.gson.JsonArray
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption

internal class SafeTensorReader(
    path: Path,
) : AutoCloseable {
    private val file = FileChannel.open(path, StandardOpenOption.READ)
    private val offset: Long
    private val header: JsonObject

    init {
        try {
            val length = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            readFully(length)
            val size = length.getLong(0)
            require(size in 2..100_000_000 && size <= file.size() - 8) { "Invalid safetensors header length" }
            val bytes = ByteBuffer.allocate(size.toInt())
            readFully(bytes)
            header = JsonParser.parseString(bytes.array().toString(Charsets.UTF_8)).asJsonObject
            offset = 8 + size
        } catch (error: Throwable) {
            file.close()
            throw error
        }
    }

    fun load(
        name: String,
        shape: Shape,
        manager: NDManager,
    ): NDArray? {
        val alternate = name.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta")
        val info = (header[name] ?: header[alternate])?.asJsonObject ?: return null
        require(info["dtype"].asString == "F32") { "Expected Float32 weights for $name" }
        require(
            info["shape"]
                .asJsonArray
                .map { it.asLong }
                .toLongArray()
                .contentEquals(shape.shape),
        ) {
            "Unexpected shape for $name"
        }
        val (start, end) = info["data_offsets"].asJsonArray.map { it.asLong }
        require(start >= 0 && end <= file.size() - offset && end - start == shape.size() * 4L) {
            "Invalid tensor range for $name"
        }
        val mapped = file.map(FileChannel.MapMode.READ_ONLY, offset + start, end - start)
        return manager.create(mapped.order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(), shape)
    }

    private fun readFully(buffer: ByteBuffer) {
        while (buffer.hasRemaining()) {
            check(file.read(buffer) >= 0) { "Unexpected end of safetensors file" }
        }
    }

    override fun close() {
        file.close()
    }
}

internal fun saveSafeTensors(
    destination: Path,
    weights: Map<String, NDArray>,
) {
    val header = JsonObject()
    header.add("__metadata__", JsonObject().apply { addProperty("format", "pt") })
    var offset = 0L
    for ((name, tensor) in weights) {
        val end = offset + tensor.shape.size() * 4L
        header.add(
            name,
            JsonObject().apply {
                addProperty("dtype", "F32")
                add("shape", JsonArray().apply { tensor.shape.shape.forEach { add(it) } })
                add(
                    "data_offsets",
                    JsonArray().apply {
                        add(offset)
                        add(end)
                    },
                )
            },
        )
        offset = end
    }
    val description = header.toString().toByteArray(Charsets.UTF_8)
    val length = (description.size + 7) / 8 * 8
    val payload = ByteBuffer.allocate(8 + length).order(ByteOrder.LITTLE_ENDIAN)
    payload.putLong(length.toLong()).put(description)
    while (payload.hasRemaining()) payload.put(' '.code.toByte())
    payload.flip()

    val staging = Files.createTempFile(destination.parent, ".weights-", ".tmp")
    try {
        FileChannel.open(staging, StandardOpenOption.WRITE).use { channel ->
            channel.writeFully(payload)
            val buffer = ByteBuffer.allocateDirect(1024 * 1024).order(ByteOrder.LITTLE_ENDIAN)
            for (tensor in weights.values) {
                val values = tensor.toFloatArray()
                var index = 0
                while (index < values.size) {
                    val count = minOf(buffer.capacity() / 4, values.size - index)
                    buffer.clear()
                    buffer.asFloatBuffer().put(values, index, count)
                    buffer.limit(count * 4)
                    channel.writeFully(buffer)
                    index += count
                }
            }
        }
        Files.move(staging, destination, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } finally {
        Files.deleteIfExists(staging)
    }
}

private fun FileChannel.writeFully(buffer: ByteBuffer) {
    while (buffer.hasRemaining()) write(buffer)
}
