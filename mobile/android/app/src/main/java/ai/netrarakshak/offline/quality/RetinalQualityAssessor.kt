package ai.netrarakshak.offline.quality

import android.graphics.Bitmap
import android.graphics.Color
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.sqrt

/**
 * Heuristic technical retinal image-quality checks matching `src/netrarakshak/quality_assessment.py`.
 * Checks focus, brightness, contrast, FOV border ratio, and dimensions only —
 * NOT a clinical retinal gradability assessment.
 */
object RetinalQualityAssessor {
    private const val MIN_DIM = 32
    private const val REC_MIN_DIM = 224
    private const val LAPLACIAN_MIN = 25.0
    private const val UNDEREXPOSED_MAX = 50.0
    private const val OVEREXPOSED_MIN = 205.0
    private const val MIN_STD = 22.0
    private const val MIN_FG_RATIO = 0.22

    fun assess(bitmap: Bitmap): JSONObject {
        val t0 = System.nanoTime()
        val origW = bitmap.width
        val origH = bitmap.height
        val issues = mutableListOf<String>()
        val recs = mutableListOf<String>()

        if (origW < MIN_DIM || origH < MIN_DIM) {
            issues.add("Image dimensions (${origW}x$origH) are below minimum supported size.")
            recs.add("Capture a valid fundus photograph at higher resolution.")
            return buildJson("UNSUITABLE", false, origW, origH, 0.0, 0.0, 0.0, 100.0, issues, recs, t0)
        }

        if (origW < REC_MIN_DIM || origH < REC_MIN_DIM) {
            issues.add("Low image resolution (${origW}x$origH px); upscaling may reduce fine detail.")
            recs.add("Capture at >= ${REC_MIN_DIM}x$REC_MIN_DIM resolution if possible.")
        }

        val maxDim = 320
        val scale = if (maxOf(origW, origH) > maxDim) maxDim.toFloat() / maxOf(origW, origH) else 1f
        val w = maxOf(1, (origW * scale).toInt())
        val h = maxOf(1, (origH * scale).toInt())
        val scaled = if (scale < 1f) Bitmap.createScaledBitmap(bitmap, w, h, true) else bitmap

        val pixels = IntArray(w * h)
        scaled.getPixels(pixels, 0, w, 0, 0, w, h)
        val gray = DoubleArray(w * h)
        var fgCount = 0
        var sumRoi = 0.0

        for (i in pixels.indices) {
            val px = pixels[i]
            val luma = 0.299 * Color.red(px) + 0.587 * Color.green(px) + 0.114 * Color.blue(px)
            gray[i] = luma
            if (luma >= 15.0) {
                fgCount++
                sumRoi += luma
            }
        }

        val fgRatio = fgCount.toDouble() / maxOf(1, gray.size)
        val darkBorderPct = (1.0 - fgRatio) * 100.0
        val meanBrightness = if (fgCount > 0) sumRoi / fgCount else 0.0

        var varSum = 0.0
        if (fgCount > 0) {
            for (g in gray) {
                if (g >= 15.0) {
                    val d = g - meanBrightness
                    varSum += d * d
                }
            }
        }
        val std = if (fgCount > 0) sqrt(varSum / fgCount) else 0.0

        // 4-neighbor Laplacian variance inside foreground ROI
        var lapSum = 0.0
        var lapSqSum = 0.0
        var lapCount = 0
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val idx = y * w + x
                if (gray[idx] >= 15.0) {
                    val lap = gray[idx - w] + gray[idx + w] + gray[idx - 1] + gray[idx + 1] - 4.0 * gray[idx]
                    lapSum += lap
                    lapSqSum += lap * lap
                    lapCount++
                }
            }
        }
        val lapVar = if (lapCount > 1) {
            val meanLap = lapSum / lapCount
            (lapSqSum / lapCount) - (meanLap * meanLap)
        } else 0.0

        if (fgRatio < MIN_FG_RATIO) {
            issues.add("Excessive dark border or incomplete retinal field of view (${String.format("%.1f", darkBorderPct)}% dark).")
            recs.add("Center the retinal disc inside the fundus camera frame.")
        }
        if (lapVar < LAPLACIAN_MIN) {
            issues.add("Low focus sharpness detected (Laplacian var=${String.format("%.1f", lapVar)}).")
            recs.add("Refocus on the retina and steady the camera before capturing.")
        }
        if (meanBrightness < UNDEREXPOSED_MAX) {
            issues.add("Image appears underexposed (ROI mean=${String.format("%.1f", meanBrightness)}).")
            recs.add("Increase illumination or flash level slightly.")
        } else if (meanBrightness > OVEREXPOSED_MIN) {
            issues.add("Image appears overexposed (ROI mean=${String.format("%.1f", meanBrightness)}).")
            recs.add("Reduce flash brightness to avoid highlight washout.")
        }
        if (std < MIN_STD) {
            issues.add("Low contrast (grayscale std=${String.format("%.1f", std)}).")
            recs.add("Ensure clean optical path and dim ambient glare.")
        }

        val status = when {
            fgRatio < 0.05 -> "UNSUITABLE"
            issues.isEmpty() -> "GOOD"
            else -> "WARNING"
        }
        return buildJson(status, status != "UNSUITABLE", origW, origH, lapVar, meanBrightness, std, darkBorderPct, issues, recs, t0)
    }

    private fun buildJson(
        status: String,
        processable: Boolean,
        width: Int,
        height: Int,
        lapVar: Double,
        brightness: Double,
        std: Double,
        darkBorderPct: Double,
        issues: List<String>,
        recs: List<String>,
        startNs: Long
    ): JSONObject {
        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
        val params = JSONArray().apply {
            put(JSONObject().put("parameter", "Focus / Blur").put("status_label", if (lapVar >= LAPLACIAN_MIN) "Sharp" else "Blur warning"))
            put(JSONObject().put("parameter", "Brightness").put("status_label", if (brightness in UNDEREXPOSED_MAX..OVEREXPOSED_MIN) "Balanced" else "Exposure warning"))
            put(JSONObject().put("parameter", "Contrast").put("status_label", if (std >= MIN_STD) "Adequate" else "Low contrast"))
            put(JSONObject().put("parameter", "Field of view").put("status_label", if (darkBorderPct <= 78.0) "Adequate" else "Restricted FOV"))
            put(JSONObject().put("parameter", "Image validity").put("status_label", if (processable) "Valid" else "Unsuitable"))
        }

        return JSONObject().apply {
            put("status", status)
            put("processable", processable)
            put("processing_time_ms", elapsedMs)
            put("summary_note", if (issues.isEmpty()) "All technical image-quality heuristics passed." else issues.joinToString(" "))
            put("detected_issues", JSONArray(issues))
            put("recommendations", JSONArray(recs))
            put("assistant", JSONObject().apply {
                put("overall_status", status)
                put("ready_for_analysis", processable)
                put("parameters", params)
                put("explanations", JSONArray(issues))
                put("retake_suggestions", JSONArray(recs))
            })
            put("measurements", JSONObject().apply {
                put("dimensions", JSONObject().put("width", width).put("height", height).put("channels", 3))
            })
            put("disclaimer", "Technical image quality assessment != clinical image gradability.")
        }
    }
}
