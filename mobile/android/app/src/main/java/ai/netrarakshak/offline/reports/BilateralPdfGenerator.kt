package ai.netrarakshak.offline.reports

import android.content.Context
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.pdf.PdfDocument
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import android.util.Base64
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File

/**
 * Native Android offline A4 PDF bilateral screening report generator using `PdfDocument` + `StaticLayout`
 * (supports Unicode Kannada & English text rendering without cloud server access).
 */
object BilateralPdfGenerator {

    fun generate(context: Context, bilateralJson: JSONObject, language: String = "en"): ByteArray {
        val isKn = language.lowercase().startsWith("kn")
        val doc = PdfDocument()
        val pageWidth = 595
        val pageHeight = 842
        val margin = 36f
        val contentWidth = (pageWidth - 2 * margin).toInt()

        val titlePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#0F3D5E")
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
        }
        val bodyPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#1E293B")
            textSize = 9.5f
            typeface = Typeface.DEFAULT
        }
        val warnPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#7F1D1D")
            textSize = 9.2f
            typeface = Typeface.DEFAULT_BOLD
        }

        val pageInfo = PdfDocument.PageInfo.Builder(pageWidth, pageHeight, 1).create()
        val page = doc.startPage(pageInfo)
        val canvas = page.canvas
        var y = margin

        val headerTitle = if (isKn) "ನೇತ್ರರಕ್ಷಕ್ AI — ದ್ವಿಪಕ್ಷೀಯ ರೆಟಿನಾ ತಪಾಸಣಾ ವರದಿ (ಆಫ್‌ಲೈನ್)" else "NetraRakshak AI — Offline Bilateral Retinal Screening Report"
        y = drawWrappedText(canvas, headerTitle, margin, y, contentWidth, titlePaint) + 8f

        val notice = if (isKn) {
            "ವೈದ್ಯಕೀಯ ಸೂಚನೆ: ಈ ವರದಿಯು AI ತಪಾಸಣಾ ಸಹಾಯಕ ಮಾತ್ರವಾಗಿದ್ದು, ಅಂತಿಮ ವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯವಲ್ಲ. (Android ಆಫ್‌ಲೈನ್)"
        } else {
            "IMPORTANT NOTICE: AI screening output only — NOT a confirmed medical diagnosis. (Android Local Offline Runtime)"
        }
        y = drawWrappedText(canvas, notice, margin, y, contentWidth, warnPaint) + 10f

        val pinfo = bilateralJson.optJSONObject("patient_info") ?: JSONObject()
        val sid = bilateralJson.optString("screening_id", "N/A")
        val overallRaw = bilateralJson.optString("overall_status", "N/A")
        val overall = if (isKn) localizeValueKn(overallRaw) else overallRaw
        val runtime = bilateralJson.optJSONObject("runtime_info")?.optString("runtime", "Android Local") ?: "Android Local"

        val metaLines = listOf(
            (if (isKn) "ತಪಾಸಣೆ ಉಲ್ಲೇಖ ಸಂಖ್ಯೆ: " else "Screening ID: ") + sid,
            (if (isKn) "ರೋಗಿ ಸಂಖ್ಯೆ: " else "Patient ID: ") + pinfo.optString("patient_id", "N/A"),
            (if (isKn) "ಒಟ್ಟಾರೆ ತಪಾಸಣೆಯ ಸ್ಥಿತಿ: " else "Overall Status: ") + overall,
            (if (isKn) "ತಾಂತ್ರಿಕ ವಿವರಗಳು: " else "Inference Runtime: ") + runtime
        )
        for (line in metaLines) {
            y = drawWrappedText(canvas, line, margin, y, contentWidth, bodyPaint) + 4f
        }
        y += 8f

        y = drawEyeSection(canvas, margin, y, contentWidth, isKn, if (isKn) "ಎಡ ಕಣ್ಣಿನ ಫಲಿತಾಂಶ (OS)" else "Left Eye (OS)", bilateralJson.optJSONObject("left_eye"), titlePaint, bodyPaint)
        drawEyeSection(canvas, margin, y + 10f, contentWidth, isKn, if (isKn) "ಬಲ ಕಣ್ಣಿನ ಫಲಿತಾಂಶ (OD)" else "Right Eye (OD)", bilateralJson.optJSONObject("right_eye"), titlePaint, bodyPaint)

        doc.finishPage(page)

        val baos = ByteArrayOutputStream()
        doc.writeTo(baos)
        doc.close()

        val outBytes = baos.toByteArray()
        val reportsDir = File(context.filesDir, "offline_reports").apply { mkdirs() }
        File(reportsDir, "NetraRakshak_Offline_${sid}_${if (isKn) "kn" else "en"}.pdf").writeBytes(outBytes)
        return outBytes
    }

    private fun drawEyeSection(
        canvas: Canvas,
        margin: Float,
        startY: Float,
        contentWidth: Int,
        isKn: Boolean,
        heading: String,
        eye: JSONObject?,
        titlePaint: TextPaint,
        bodyPaint: TextPaint
    ): Float {
        var y = drawWrappedText(canvas, heading, margin, startY, contentWidth, titlePaint) + 4f
        if (eye == null || !eye.optBoolean("provided", false) || eye.optString("status") == "NOT_PROVIDED") {
            val txt = if (isKn) "ಚಿತ್ರ ಒದಗಿಸಲಾಗಿಲ್ಲ (Not Provided)" else "Status: Not Provided — No retinal image uploaded."
            return drawWrappedText(canvas, txt, margin, y, contentWidth, bodyPaint) + 8f
        }
        if (eye.optString("status") == "FAILED") {
            val err = eye.optString("error", "Analysis failed")
            return drawWrappedText(canvas, "Failed: $err", margin, y, contentWidth, bodyPaint) + 8f
        }

        val res = eye.optJSONObject("result") ?: return y
        val dr = res.optJSONObject("dr_screening") ?: JSONObject()
        val conf = res.optJSONObject("confidence_analysis") ?: JSONObject()
        val rel = res.optJSONObject("reliability_assessment") ?: JSONObject()
        val summary = listOf(
            "${if (isKn) "ರೋಗದ ಸಾಧ್ಯತೆಯ ಅಂದಾಜು (DR)" else "Outcome"}: ${if (isKn) localizeValueKn(dr.optString("status")) else dr.optString("status")} (Binary DR: ${dr.optDouble("binary_dr_percentage", 0.0)}%)",
            "${if (isKn) "ಅಂದಾಜು DR ಹಂತ" else "Severity"}: Class ${res.optInt("predicted_class")} — ${if (isKn) localizeValueKn(res.optString("predicted_label")) else res.optString("predicted_label")} (${res.optDouble("confidence_percentage", 0.0)}%)",
            "${if (isKn) "ವಿಶ್ವಾಸಾರ್ಹತೆ ಮತ್ತು ಅನಿಶ್ಚಿತತೆ" else "Reliability"}: ${if (isKn) localizeValueKn(rel.optString("status")) else rel.optString("status")} · ${if (isKn) localizeValueKn(conf.optString("confidence_category")) else conf.optString("confidence_category")}"
        )
        for (line in summary) {
            y = drawWrappedText(canvas, line, margin, y, contentWidth, bodyPaint) + 3f
        }

        // Draw Original + Grad-CAM Overlay side by side if available
        val vis = res.optJSONObject("explainability")?.optJSONObject("visualizations")
        if (vis != null) {
            val imgSize = 110f
            drawDataUrlBitmap(canvas, vis.optString("original_image"), RectF(margin, y + 4f, margin + imgSize, y + 4f + imgSize))
            drawDataUrlBitmap(canvas, vis.optString("overlay"), RectF(margin + imgSize + 14f, y + 4f, margin + 2 * imgSize + 14f, y + 4f + imgSize))
            y += imgSize + 12f
        }
        return y
    }

    private fun drawDataUrlBitmap(canvas: Canvas, dataUrl: String?, rect: RectF) {
        if (dataUrl.isNullOrBlank() || !dataUrl.contains(",")) return
        val b64 = dataUrl.substringAfter(",")
        val bytes = Base64.decode(b64, Base64.DEFAULT)
        val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return
        canvas.drawBitmap(bmp, null, rect, null)
    }

    private fun drawWrappedText(
        canvas: Canvas,
        text: String,
        x: Float,
        y: Float,
        width: Int,
        paint: TextPaint
    ): Float {
        val layout = StaticLayout.Builder.obtain(text, 0, text.length, paint, width)
            .setAlignment(Layout.Alignment.ALIGN_NORMAL)
            .build()
        canvas.save()
        canvas.translate(x, y)
        layout.draw(canvas)
        canvas.restore()
        return y + layout.height
    }

    private fun localizeValueKn(raw: String): String {
        return when (raw.trim()) {
            "DR Detected" -> "DR ಪತ್ತೆಯಾಗಿದೆ"
            "No DR" -> "DR ಇಲ್ಲ (No DR)"
            "Mild" -> "ಸೌಮ್ಯ NPDR (Mild)"
            "Moderate" -> "ಮಧ್ಯಮ NPDR (Moderate)"
            "Severe" -> "ತೀವ್ರ NPDR (Severe)"
            "Proliferative DR" -> "ಪ್ರೊಲಿಫೆರೇಟಿವ್ DR"
            "Uncertain" -> "ಅನಿಶ್ಚಿತ — ಪರಿಶೀಲನೆ ಅಗತ್ಯ"
            "Higher confidence" -> "ಹೆಚ್ಚಿನ ವಿಶ್ವಾಸ"
            "Moderate confidence" -> "ಮಧ್ಯಮ ವಿಶ್ವಾಸ"
            "Low confidence" -> "ಕಡಿಮೆ ವಿಶ್ವಾಸ"
            "Reliable" -> "ವಿಶ್ವಾಸಾರ್ಹ"
            "Use with Caution" -> "ಎಚ್ಚರಿಕೆಯಿಂದ ಬಳಸಿ"
            "Low Reliability — Review Recommended" -> "ಕಡಿಮೆ ವಿಶ್ವಾಸಾರ್ಹತೆ — ಪರಿಶೀಲನೆ ಅಗತ್ಯ"
            "Review Required — DR Suspected" -> "ಪರಿಶೀಲನೆ ಅಗತ್ಯ — DR ಶಂಕೆ"
            "Completed — No DR Detected (Screening Only)" -> "ಪೂರ್ಣಗೊಂಡಿದೆ — DR ಪತ್ತೆಯಾಗಿಲ್ಲ"
            else -> raw
        }
    }
}
