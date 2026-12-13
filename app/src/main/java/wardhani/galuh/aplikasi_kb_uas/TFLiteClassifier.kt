package wardhani.galuh.aplikasi_kb_uas

import android.content.Context
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.BufferedReader
import java.io.FileInputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.Locale

data class ClassificationResult(
    val label: String,
    val confidence: Float
)

class TFLiteClassifier(
    private val context: Context,
    private val modelFileName: String = "model_kematangan_buah.tflite",
    private val labelFileName: String = "labels.txt"
) {
    private var interpreter: Interpreter? = null
    private val labels = mutableListOf<String>()
    var isModelLoaded: Boolean = false
        private set
    private var loadErrorMessage: String = "Model belum dimuat di assets"

    private var inputWidth: Int = 224
    private var inputHeight: Int = 224
    private var isQuantized: Boolean = false

    init {
        loadModelAndLabels()
    }

    private fun loadModelAndLabels() {
        try {
            loadLabels()
            loadModel()
            isModelLoaded = true
        } catch (e: Exception) {
            e.printStackTrace()
            isModelLoaded = false
            loadErrorMessage = "Gagal muat model: ${e.message}"
        }
    }

    private fun loadLabels() {
        labels.clear()
        context.assets.open(labelFileName).use { inputStream ->
            BufferedReader(InputStreamReader(inputStream)).use { reader ->
                var line: String? = reader.readLine()
                while (line != null) {
                    val trimmed = line.trim()
                    if (trimmed.isNotEmpty()) {
                        val cleanLabel = trimmed.replaceFirst(Regex("^\\d+\\s+"), "")
                        labels.add(cleanLabel)
                    }
                    line = reader.readLine()
                }
            }
        }
    }

    private fun loadModel() {
        val fileDescriptor = context.assets.openFd(modelFileName)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val modelByteBuffer = fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )

        val options = Interpreter.Options().apply {
            setNumThreads(4)
        }
        val tflite = Interpreter(modelByteBuffer, options)
        interpreter = tflite

        val inputTensor = tflite.getInputTensor(0)
        val inputShape = inputTensor.shape()
        if (inputShape.size >= 4) {
            inputHeight = inputShape[1]
            inputWidth = inputShape[2]
        }
        isQuantized = inputTensor.dataType() == DataType.UINT8
    }

    suspend fun classify(bitmap: Bitmap): ClassificationResult = withContext(Dispatchers.Default) {
        val tflite = interpreter
        if (tflite == null || !isModelLoaded) {
            return@withContext ClassificationResult(loadErrorMessage, 0f)
        }

        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, inputWidth, inputHeight, true)
        val bytesPerChannel = if (isQuantized) 1 else 4
        val byteBuffer = ByteBuffer.allocateDirect(bytesPerChannel * inputWidth * inputHeight * 3).apply {
            order(ByteOrder.nativeOrder())
        }

        val intValues = IntArray(inputWidth * inputHeight)
        resizedBitmap.getPixels(intValues, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        for (pixel in intValues) {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF

            if (isQuantized) {
                byteBuffer.put(r.toByte())
                byteBuffer.put(g.toByte())
                byteBuffer.put(b.toByte())
            } else {
                byteBuffer.putFloat(r / 255.0f)
                byteBuffer.putFloat(g / 255.0f)
                byteBuffer.putFloat(b / 255.0f)
            }
        }

        val outputTensor = tflite.getOutputTensor(0)
        val numClasses = outputTensor.shape()[1]
        val outputScores = Array(1) { FloatArray(numClasses) }

        tflite.run(byteBuffer, outputScores)

        var maxIndex = 0
        var maxConfidence = -1f
        for (i in 0 until numClasses) {
            if (outputScores[0][i] > maxConfidence) {
                maxConfidence = outputScores[0][i]
                maxIndex = i
            }
        }

        val rawLabel = if (maxIndex in labels.indices) labels[maxIndex] else "Kelas #$maxIndex"
        ClassificationResult(translateToIndonesian(rawLabel), maxConfidence)
    }

    // Menerjemahkan label dataset Inggris ke Bahasa Indonesia (Nama Buah + Status Kematangan)
    private fun translateToIndonesian(raw: String): String {
        val normalized = raw
            .replace("_", " ")
            .replace("-", " ")
            .replace(Regex("([a-z])([A-Z])"), "$1 $2")
            .lowercase(Locale.ROOT)
            .trim()

        val words = normalized.split(Regex("\\s+")).filter { it.isNotBlank() }

        var statusKematangan = ""
        val fruitWords = mutableListOf<String>()

        for (word in words) {
            when (word) {
                "unripe", "raw", "immature", "green", "mentah" -> statusKematangan = "Mentah"
                "overripe", "rotten", "spoiled", "decayed", "bad", "busuk" -> statusKematangan = "Busuk"
                "ripe", "fresh", "mature", "matang", "segar" -> statusKematangan = "Matang"
                else -> fruitWords.add(word)
            }
        }

        val rawFruitName = fruitWords.joinToString(" ")
        val fruitDictionary = mapOf(
            "strawberry" to "Stroberi",
            "banana" to "Pisang",
            "orange" to "Jeruk",
            "apple" to "Apel",
            "mango" to "Mangga",
            "tomato" to "Tomat",
            "grape" to "Anggur",
            "grapes" to "Anggur",
            "papaya" to "Pepaya",
            "guava" to "Jambu Biji",
            "dragon fruit" to "Buah Naga",
            "dragonfruit" to "Buah Naga",
            "watermelon" to "Semangka",
            "pineapple" to "Nanas",
            "melon" to "Melon",
            "avocado" to "Alpukat",
            "lemon" to "Lemon",
            "lime" to "Jeruk Nipis",
            "pear" to "Pir",
            "peach" to "Persik",
            "kiwi" to "Kiwi",
            "pomegranate" to "Delima",
            "cucumber" to "Timun",
            "bell pepper" to "Paprika",
            "capsicum" to "Paprika",
            "potato" to "Kentang",
            "carrot" to "Wortel"
        )

        val indonesianFruit = fruitDictionary[rawFruitName]
            ?: rawFruitName.split(" ").joinToString(" ") { w ->
                w.replaceFirstChar { it.titlecase(Locale.getDefault()) }
            }

        return listOf(indonesianFruit, statusKematangan)
            .filter { it.isNotBlank() }
            .joinToString(" ")
    }

    // Mengambil daftar buah & status kematangan yang tersedia di labels.txt
    fun getDetectableFruitsSummary(): String {
        if (labels.isEmpty()) {
            return "Daftar buah belum dimuat. Pastikan file labels.txt tersedia di folder assets."
        }

        val groupedFruits = sortedMapOf<String, MutableSet<String>>()
        for (raw in labels) {
            val translated = translateToIndonesian(raw)
            val parts = translated.split(" ")
            if (parts.size >= 2) {
                val status = parts.last()
                val fruitName = parts.dropLast(1).joinToString(" ")
                groupedFruits.getOrPut(fruitName) { sortedSetOf() }.add(status)
            } else if (translated.isNotBlank()) {
                groupedFruits.getOrPut(translated) { sortedSetOf() }
            }
        }

        val builder = StringBuilder()
        builder.append("Total ${groupedFruits.size} jenis buah (${labels.size} kelas deteksi):\n\n")
        var number = 1
        for ((fruit, statuses) in groupedFruits) {
            val statusText = if (statuses.isNotEmpty()) statuses.joinToString(", ") else "Semua kondisi"
            builder.append("$number. $fruit\n    Kondisi: $statusText\n")
            number++
        }
        return builder.toString().trim()
    }

    fun close() {
        interpreter?.close()
        interpreter = null
    }
}