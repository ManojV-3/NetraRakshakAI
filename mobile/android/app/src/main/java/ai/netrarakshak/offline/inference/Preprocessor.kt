package ai.netrarakshak.offline.inference

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import java.nio.FloatBuffer

object Preprocessor {
    private val IMAGENET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val IMAGENET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)

    /**
     * Crop black borders (`max(R,G,B) > 10`) and pad symmetrically to square before resizing,
     * matching `_crop_fundus_square_rgb` in `src/netrarakshak/preprocessing.py`.
     */
    fun cropFundusSquare(bitmap: Bitmap, tol: Int = 10): Bitmap {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        var minX = w
        var minY = h
        var maxX = -1
        var maxY = -1
        var fgCount = 0

        for (y in 0 until h) {
            val rowOff = y * w
            for (x in 0 until w) {
                val px = pixels[rowOff + x]
                val r = Color.red(px)
                val g = Color.green(px)
                val b = Color.blue(px)
                if (maxOf(r, g, b) > tol) {
                    fgCount++
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }

        val cropped = if (fgCount > 0 && fgCount.toFloat() / maxOf(1, w * h) >= 0.08f) {
            Bitmap.createBitmap(bitmap, minX, minY, (maxX - minX) + 1, (maxY - minY) + 1)
        } else {
            bitmap
        }

        val cw = cropped.width
        val ch = cropped.height
        if (cw == ch) return cropped

        val side = maxOf(cw, ch)
        val padded = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(padded)
        canvas.drawColor(Color.BLACK)
        val left = (side - cw) / 2f
        val top = (side - ch) / 2f
        canvas.drawBitmap(cropped, left, top, null)
        return padded
    }

    /**
     * Resize to (targetWidth, targetHeight) and write NCHW RGB ImageNet-normalized float32 values.
     */
    fun toNormalizedNchwBuffer(
        bitmap: Bitmap,
        targetWidth: Int,
        targetHeight: Int,
        squareCrop: Boolean
    ): FloatBuffer {
        val source = if (squareCrop) cropFundusSquare(bitmap) else bitmap
        val resized = Bitmap.createScaledBitmap(source, targetWidth, targetHeight, true)
        val hw = targetWidth * targetHeight
        val pixels = IntArray(hw)
        resized.getPixels(pixels, 0, targetWidth, 0, 0, targetWidth, targetHeight)

        val buffer = FloatBuffer.allocate(3 * hw)
        for (i in 0 until hw) {
            val px = pixels[i]
            val r = (Color.red(px) / 255.0f - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
            val g = (Color.green(px) / 255.0f - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
            val b = (Color.blue(px) / 255.0f - IMAGENET_MEAN[2]) / IMAGENET_STD[2]
            buffer.put(i, r)
            buffer.put(hw + i, g)
            buffer.put(2 * hw + i, b)
        }
        buffer.rewind()
        return buffer
    }
}
