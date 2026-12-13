package wardhani.galuh.aplikasi_kb_uas

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.Locale

object ImageUtils {

    suspend fun uriToBitmap(context: Context, uri: Uri): Bitmap = withContext(Dispatchers.IO) {
        val rawBitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.isMutableRequired = true
            }
        } else {
            @Suppress("DEPRECATION")
            MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
        }
        val argbBitmap = rawBitmap.copy(Bitmap.Config.ARGB_8888, true)
        scaleDownIfNeeded(argbBitmap, 1280)
    }

    private fun scaleDownIfNeeded(bitmap: Bitmap, maxDimension: Int): Bitmap {
        val width = bitmap.width
        val height = bitmap.height
        if (width <= maxDimension && height <= maxDimension) return bitmap

        val ratio = width.toFloat() / height.toFloat()
        val newWidth: Int
        val newHeight: Int
        if (width > height) {
            newWidth = maxDimension
            newHeight = (maxDimension / ratio).toInt()
        } else {
            newHeight = maxDimension
            newWidth = (maxDimension * ratio).toInt()
        }
        return Bitmap.createScaledBitmap(bitmap, newWidth, newHeight, true)
    }

    suspend fun rotateBitmap(bitmap: Bitmap, degrees: Float, isMirrored: Boolean = false): Bitmap =
        withContext(Dispatchers.Default) {
            if (degrees == 0f && !isMirrored) return@withContext bitmap
            val matrix = Matrix().apply {
                postRotate(degrees)
                if (isMirrored) postScale(-1f, 1f)
            }
            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        }

    suspend fun cropToSquare(bitmap: Bitmap): Bitmap = withContext(Dispatchers.Default) {
        val width = bitmap.width
        val height = bitmap.height
        if (width == height) return@withContext bitmap
        val dim = minOf(width, height)
        val x = (width - dim) / 2
        val y = (height - dim) / 2
        Bitmap.createBitmap(bitmap, x, y, dim, dim)
    }

    suspend fun drawRecognitionOnBitmap(
        source: Bitmap,
        label: String,
        confidence: Float
    ): Bitmap = withContext(Dispatchers.Default) {
        val bitmap = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(bitmap)

        val percentText = String.format(Locale.US, "%.1f%%", confidence * 100f)
        val displayText = "$label ($percentText)"

        val textSize = (bitmap.width * 0.045f).coerceAtLeast(28f)
        val padH = textSize * 0.7f
        val padV = textSize * 0.5f

        val textPaint = Paint().apply {
            color = Color.WHITE
            this.textSize = textSize
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            isAntiAlias = true
        }

        val textBounds = Rect()
        textPaint.getTextBounds(displayText, 0, displayText.length, textBounds)

        val margin = bitmap.width * 0.04f
        val dotRadius = textSize * 0.25f
        val left = margin
        val top = margin
        val right = (left + padH + (dotRadius * 2) + (padH * 0.6f) + textBounds.width() + padH)
            .coerceAtMost(bitmap.width - margin)
        val bottom = top + textBounds.height() + (padV * 2)

        val bgPaint = Paint().apply {
            color = Color.parseColor("#E60D47A1")
            style = Paint.Style.FILL
            isAntiAlias = true
        }
        val borderPaint = Paint().apply {
            color = Color.parseColor("#FFC107")
            style = Paint.Style.STROKE
            strokeWidth = (textSize * 0.1f).coerceAtLeast(3f)
            isAntiAlias = true
        }

        val rectF = RectF(left, top, right, bottom)
        canvas.drawRoundRect(rectF, 18f, 18f, bgPaint)
        canvas.drawRoundRect(rectF, 18f, 18f, borderPaint)

        val dotPaint = Paint().apply {
            color = Color.parseColor("#FFC107")
            style = Paint.Style.FILL
            isAntiAlias = true
        }
        val dotCenterX = left + padH + dotRadius
        val dotCenterY = top + (bottom - top) / 2f
        canvas.drawCircle(dotCenterX, dotCenterY, dotRadius, dotPaint)

        val textStartX = dotCenterX + dotRadius + (padH * 0.6f)
        val textStartY = top + padV + textBounds.height()
        canvas.drawText(displayText, textStartX, textStartY, textPaint)

        bitmap
    }
}