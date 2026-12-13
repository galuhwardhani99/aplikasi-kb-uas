package wardhani.galuh.aplikasi_kb_uas

import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.MediaStore
import android.speech.tts.TextToSpeech
import android.view.View
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.concurrent.futures.await
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asExecutor
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import wardhani.galuh.aplikasi_kb_uas.databinding.ActivityMainBinding
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var b: ActivityMainBinding
    private lateinit var tfClassifier: TFLiteClassifier
    private var tts: TextToSpeech? = null
    private var isTtsReady: Boolean = false

    // Default suara nonaktif agar tidak berbunyi saat kamera belum diarahkan ke buah
    private var isVoiceEnabled: Boolean = false

    private var cameraProvider: ProcessCameraProvider? = null
    private var cameraSelector: CameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
    private var isCameraMode: Boolean = true
    private val isAnalyzingFrame = AtomicBoolean(false)

    // Menyimpan frame kamera terakhir untuk fitur Simpan Foto ke Galeri
    @Volatile
    private var latestCameraFrame: Bitmap? = null
    @Volatile
    private var latestDetectedLabel: String = ""
    @Volatile
    private var latestDetectedConfidence: Float = 0f

    companion object {
        private const val CONFIDENCE_THRESHOLD = 0.70f  // Minimal yakin 70% baru dianggap kena buah
        private const val SPEECH_COOLDOWN_MS = 4500L    // Jeda 4.5 detik jika buah masih sama
    }

    private var lastSpokenLabel: String = ""
    private var lastSpokenTime: Long = 0L
    private var candidateLabel: String = ""
    private var consecutiveMatchCount: Int = 0
    private var lowConfidenceStreak: Int = 0

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            activateCameraMode()
        } else {
            Toast.makeText(this, "Izin kamera ditolak", Toast.LENGTH_LONG).show()
        }
    }

    private val pickGalleryImage = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            processUploadedImage(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        b = ActivityMainBinding.inflate(layoutInflater)
        setContentView(b.root)

        ViewCompat.setOnApplyWindowInsetsListener(b.main) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        tfClassifier = TFLiteClassifier(this)
        tts = TextToSpeech(this, this)

        updateVoiceButtonsUI()

        // Klik Logo / Header Atas -> Tampilkan Daftar Buah yang Bisa Dideteksi
        b.cardHeaderLogo.setOnClickListener {
            showSupportedFruitsDialog()
        }

        // Tombol Simpan Foto ke Galeri (saat Mode Kamera)
        b.btnSavePhoto.setOnClickListener {
            saveCurrentCameraPhotoToGallery()
        }

        // Tombol Start Suara (Kanan - Hijau)
        b.btnStartVoice.setOnClickListener {
            startVoiceMode()
        }

        // Tombol Stop Suara (Kiri - Merah)
        b.btnStopVoice.setOnClickListener {
            stopVoiceMode()
        }

        // Tombol Upload Foto dari Galeri
        b.btnUploadFoto.setOnClickListener {
            pickGalleryImage.launch("image/*")
        }

        // Tombol Kamera Real-Time
        b.btnModeKamera.setOnClickListener {
            checkPermissionAndStartCamera()
        }

        // Tombol Putar Kamera
        b.btnSwitchCamera.setOnClickListener {
            cameraSelector = if (cameraSelector == CameraSelector.DEFAULT_BACK_CAMERA) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }
            startCamera()
        }

        checkPermissionAndStartCamera()
    }

    private fun showSupportedFruitsDialog() {
        val fruitListMessage = tfClassifier.getDetectableFruitsSummary()
        AlertDialog.Builder(this)
            .setTitle("Daftar Buah yang Dapat Dideteksi")
            .setMessage(fruitListMessage)
            .setPositiveButton("Tutup") { dialog, _ ->
                dialog.dismiss()
            }
            .show()
    }

    private fun saveCurrentCameraPhotoToGallery() {
        if (!isCameraMode) {
            Toast.makeText(this, "Fitur ini hanya tersedia pada mode kamera", Toast.LENGTH_SHORT).show()
            return
        }

        val frame = latestCameraFrame
        if (frame == null) {
            Toast.makeText(this, "Kamera belum siap, coba sesaat lagi", Toast.LENGTH_SHORT).show()
            return
        }

        val labelSnapshot = latestDetectedLabel
        val confidenceSnapshot = latestDetectedConfidence
        b.btnSavePhoto.isEnabled = false

        lifecycleScope.launch(Dispatchers.IO) {
            try {
                // Sertakan label hasil deteksi pada foto jika skor >= threshold
                val bitmapToSave = if (confidenceSnapshot >= CONFIDENCE_THRESHOLD && labelSnapshot.isNotBlank()) {
                    ImageUtils.drawRecognitionOnBitmap(frame, labelSnapshot, confidenceSnapshot)
                } else {
                    frame
                }

                val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                val fileName = "DeteksiBuah_$timestamp.jpg"

                val contentValues = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/DeteksiBuah")
                        put(MediaStore.Images.Media.IS_PENDING, 1)
                    }
                }

                val resolver = contentResolver
                val imageUri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, contentValues)
                    ?: throw IllegalStateException("Gagal membuat file di Galeri")

                resolver.openOutputStream(imageUri)?.use { outStream ->
                    if (!bitmapToSave.compress(Bitmap.CompressFormat.JPEG, 95, outStream)) {
                        throw IllegalStateException("Gagal menyimpan gambar JPEG")
                    }
                } ?: throw IllegalStateException("Tidak dapat membuka penyimpanan Galeri")

                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    contentValues.clear()
                    contentValues.put(MediaStore.Images.Media.IS_PENDING, 0)
                    resolver.update(imageUri, contentValues, null, null)
                }

                withContext(Dispatchers.Main) {
                    vibrateFeedback()
                    Toast.makeText(
                        this@MainActivity,
                        "Foto tersimpan ke Galeri (Pictures/DeteksiBuah)",
                        Toast.LENGTH_SHORT
                    ).show()
                    if (isVoiceEnabled) {
                        speakIfEnabled("Foto disimpan ke galeri", interrupt = true)
                    }
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    Toast.makeText(
                        this@MainActivity,
                        "Gagal menyimpan foto: ${e.message}",
                        Toast.LENGTH_SHORT
                    ).show()
                }
            } finally {
                withContext(Dispatchers.Main) {
                    b.btnSavePhoto.isEnabled = true
                }
            }
        }
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val indoLocale = Locale.forLanguageTag("id-ID")
            val result = tts?.setLanguage(indoLocale)
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                tts?.setLanguage(Locale.getDefault())
            }
            tts?.setSpeechRate(0.95f)
            isTtsReady = true
        }
    }

    private fun startVoiceMode() {
        if (!isVoiceEnabled) {
            isVoiceEnabled = true
            lastSpokenLabel = ""
            consecutiveMatchCount = 0
            updateVoiceButtonsUI()
            speakForce("Suara aktif. Arahkan kamera ke buah.")
        }
    }

    private fun stopVoiceMode() {
        isVoiceEnabled = false
        tts?.stop()
        updateVoiceButtonsUI()
        speakForce("Suara dihentikan.")
    }

    private fun updateVoiceButtonsUI() {
        val modePrefix = if (isCameraMode) "MODE: KAMERA REAL-TIME" else "MODE: HASIL UPLOAD FOTO"
        if (isVoiceEnabled) {
            b.tvModeStatus.text = "$modePrefix (SUARA AKTIF)"
            b.btnStartVoice.alpha = 1.0f
            b.btnStopVoice.alpha = 0.85f
        } else {
            b.tvModeStatus.text = "$modePrefix (SUARA NONAKTIF)"
            b.btnStartVoice.alpha = 0.85f
            b.btnStopVoice.alpha = 1.0f
        }
    }

    private fun speakIfEnabled(text: String, interrupt: Boolean = false) {
        if (!isTtsReady || !isVoiceEnabled) return
        val queueMode = if (interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        tts?.speak(text, queueMode, null, "fruit_tts_${System.currentTimeMillis()}")
    }

    private fun speakForce(text: String) {
        if (!isTtsReady) return
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "toggle_tts_${System.currentTimeMillis()}")
    }

    private fun vibrateFeedback() {
        try {
            val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val manager = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
                manager.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
            }
            if (vibrator.hasVibrator()) {
                vibrator.vibrate(VibrationEffect.createOneShot(85L, VibrationEffect.DEFAULT_AMPLITUDE))
            }
        } catch (_: Exception) {
        }
    }

    private fun checkPermissionAndStartCamera() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            activateCameraMode()
        } else {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun activateCameraMode() {
        isCameraMode = true
        lastSpokenLabel = ""
        consecutiveMatchCount = 0
        b.previewView.visibility = View.VISIBLE
        b.cardLiveBadge.visibility = View.VISIBLE
        b.btnSwitchCamera.visibility = View.VISIBLE
        b.btnSavePhoto.visibility = View.VISIBLE
        b.ivUploadedResult.visibility = View.GONE
        updateVoiceButtonsUI()
        startCamera()
    }

    private fun startCamera() {
        lifecycleScope.launch {
            try {
                val provider = cameraProvider ?: ProcessCameraProvider.getInstance(this@MainActivity).await().also {
                    cameraProvider = it
                }

                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = b.previewView.surfaceProvider
                }

                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()

                analysis.setAnalyzer(Dispatchers.Default.asExecutor()) { imageProxy ->
                    if (!isCameraMode || !isAnalyzingFrame.compareAndSet(false, true)) {
                        imageProxy.close()
                        return@setAnalyzer
                    }
                    lifecycleScope.launch(Dispatchers.Default) {
                        processCameraFrame(imageProxy)
                    }
                }

                provider.unbindAll()
                provider.bindToLifecycle(this@MainActivity, cameraSelector, preview, analysis)
            } catch (e: Exception) {
                b.tvResultLabel.text = "Kamera error: ${e.message}"
                Toast.makeText(this@MainActivity, "Gagal membuka kamera: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private suspend fun processCameraFrame(imageProxy: ImageProxy) {
        try {
            if (!isCameraMode) return

            val rawBitmap = imageProxy.toBitmap()
            val rotation = imageProxy.imageInfo.rotationDegrees.toFloat()
            val isFront = cameraSelector == CameraSelector.DEFAULT_FRONT_CAMERA

            val rotated = ImageUtils.rotateBitmap(rawBitmap, rotation, isMirrored = isFront)
            val square = ImageUtils.cropToSquare(rotated)
            val result = tfClassifier.classify(square)

            // Simpan frame utuh dan hasil deteksi terakhir untuk disimpan ke galeri
            latestCameraFrame = rotated
            latestDetectedLabel = result.label
            latestDetectedConfidence = result.confidence

            withContext(Dispatchers.Main) {
                if (isCameraMode) {
                    updateCameraResultUI(result.label, result.confidence)
                }
            }
        } catch (e: Exception) {
            withContext(Dispatchers.Main) {
                b.tvResultLabel.text = "Error frame: ${e.message}"
            }
        } finally {
            imageProxy.close()
            isAnalyzingFrame.set(false)
        }
    }

    private fun updateCameraResultUI(label: String, confidence: Float) {
        if (!tfClassifier.isModelLoaded) {
            b.tvLiveOverlay.text = "Model Gagal Dimuat"
            b.tvResultLabel.text = label
            b.tvResultConfidence.text = "0.0%"
            return
        }

        val percentFloat = confidence * 100f
        val percentText = String.format(Locale.US, "%.1f%%", percentFloat)
        val percentInt = percentFloat.roundToInt()

        b.tvResultConfidence.text = percentText
        b.progressConfidence.progress = percentInt

        if (confidence >= CONFIDENCE_THRESHOLD) {
            lowConfidenceStreak = 0
            b.tvLiveOverlay.text = "$label ($percentText)"
            b.tvResultLabel.text = label

            if (label == candidateLabel) {
                consecutiveMatchCount++
            } else {
                candidateLabel = label
                consecutiveMatchCount = 1
            }

            if (isVoiceEnabled && consecutiveMatchCount >= 2) {
                val sentence = "Terdeteksi $label, akurasi $percentInt persen"
                val now = System.currentTimeMillis()
                val isNewFruit = label != lastSpokenLabel
                val isCooldownPassed = (now - lastSpokenTime) >= SPEECH_COOLDOWN_MS && (tts?.isSpeaking != true)

                if (isNewFruit || isCooldownPassed) {
                    if (isNewFruit) {
                        vibrateFeedback()
                    }
                    lastSpokenLabel = label
                    lastSpokenTime = now
                    speakIfEnabled(sentence, interrupt = isNewFruit)
                }
            }
        } else {
            b.tvLiveOverlay.text = "$label ($percentText)"
            b.tvResultLabel.text = "Arahkan lebih dekat ($label)"
            consecutiveMatchCount = 0
            candidateLabel = ""
            lowConfidenceStreak++
            if (lowConfidenceStreak >= 6) {
                lastSpokenLabel = ""
            }
        }
    }

    private fun processUploadedImage(uri: Uri) {
        isCameraMode = false
        cameraProvider?.unbindAll()

        b.previewView.visibility = View.GONE
        b.cardLiveBadge.visibility = View.GONE
        b.btnSwitchCamera.visibility = View.GONE
        b.btnSavePhoto.visibility = View.GONE
        b.ivUploadedResult.visibility = View.VISIBLE
        b.tvResultLabel.text = "Menganalisis gambar..."
        updateVoiceButtonsUI()

        lifecycleScope.launch {
            try {
                val bitmap = ImageUtils.uriToBitmap(this@MainActivity, uri)
                val result = tfClassifier.classify(bitmap)
                val annotatedBitmap = ImageUtils.drawRecognitionOnBitmap(
                    bitmap,
                    result.label,
                    result.confidence
                )

                val percentFloat = result.confidence * 100f
                val percentText = String.format(Locale.US, "%.1f%%", percentFloat)
                val percentInt = percentFloat.roundToInt()

                b.ivUploadedResult.setImageBitmap(annotatedBitmap)
                b.tvResultLabel.text = result.label
                b.tvResultConfidence.text = percentText
                b.progressConfidence.progress = percentInt

                if (isVoiceEnabled) {
                    vibrateFeedback()
                    val sentence = if (result.confidence >= CONFIDENCE_THRESHOLD) {
                        "Hasil foto: ${result.label}, akurasi $percentInt persen"
                    } else {
                        "Objek kurang jelas, kemungkinan ${result.label}, akurasi $percentInt persen"
                    }
                    speakIfEnabled(sentence, interrupt = true)
                }
            } catch (e: Exception) {
                Toast.makeText(this@MainActivity, "Gagal memproses foto: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }
    }

    override fun onDestroy() {
        tts?.stop()
        tts?.shutdown()
        super.onDestroy()
        tfClassifier.close()
    }
}