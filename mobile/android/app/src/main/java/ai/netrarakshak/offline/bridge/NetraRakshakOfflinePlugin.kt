package ai.netrarakshak.offline.bridge

import ai.netrarakshak.offline.inference.OnnxRetinalClassifier
import ai.netrarakshak.offline.model.ModelManifestValidator
import ai.netrarakshak.offline.quality.RetinalQualityAssessor
import ai.netrarakshak.offline.reports.BilateralPdfGenerator
import ai.netrarakshak.offline.storage.OfflineScreeningStore
import ai.netrarakshak.offline.sync.CloudSyncWorker
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import com.getcapacitor.JSObject
import com.getcapacitor.Plugin
import com.getcapacitor.PluginCall
import com.getcapacitor.PluginMethod
import com.getcapacitor.annotation.CapacitorPlugin
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

@CapacitorPlugin(name = "NetraRakshakOffline")
class NetraRakshakOfflinePlugin : Plugin() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private lateinit var classifier: OnnxRetinalClassifier
    private lateinit var store: OfflineScreeningStore

    override fun load() {
        classifier = OnnxRetinalClassifier(context)
        store = OfflineScreeningStore(context)
        scope.launch {
            runCatching { classifier.ensureLoaded() }
        }
    }

    @PluginMethod
    fun getRuntimeStatus(call: PluginCall) {
        scope.launch {
            val check = ModelManifestValidator.validate(context)
            if (check.valid && !classifier.loaded) {
                runCatching { classifier.ensureLoaded() }
            }
            val ret = JSObject().apply {
                put("service_running", true)
                put("manifest_valid", check.valid)
                put("model_loaded", classifier.loaded)
                put("gradcam_available", classifier.loaded)
                put("model_version", "aptos2019-efficientnet_b0-baseline-ep17")
                put("runtime", "Android Local")
                put("load_error", classifier.loadError ?: check.errors.joinToString("; ").ifBlank { null })
            }
            call.resolve(ret)
        }
    }

    @PluginMethod
    fun assessQuality(call: PluginCall) {
        val b64 = call.getString("image_base64") ?: return call.reject("Missing image_base64")
        scope.launch {
            try {
                val bmp = decodeBase64Bitmap(b64)
                val qa = RetinalQualityAssessor.assess(bmp)
                call.resolve(JSObject.fromJSONObject(qa))
            } catch (e: Exception) {
                call.reject("Quality check failed: ${e.message}")
            }
        }
    }

    @PluginMethod
    fun predictBilateral(call: PluginCall) {
        val leftB64 = call.getString("left_image_base64")
        val rightB64 = call.getString("right_image_base64")
        if (leftB64.isNullOrBlank() && rightB64.isNullOrBlank()) {
            call.reject("Upload at least one eye image.")
            return
        }

        scope.launch {
            try {
                classifier.ensureLoaded()
                val leftEye = runEye("OS", "Left Eye (OS)", leftB64, call.getString("left_filename"))
                val rightEye = runEye("OD", "Right Eye (OD)", rightB64, call.getString("right_filename"))
                val patientInfo = call.getObject("patient_info") ?: JSObject()
                val screeningId = "NRS-AND-${UUID.randomUUID().toString().take(8).uppercase()}"

                val payload = JSONObject().apply {
                    put("screening_id", screeningId)
                    put("local_screening_id", call.getString("local_screening_id") ?: screeningId)
                    put("patient_info", JSONObject(patientInfo.toString()))
                    put("left_eye", leftEye)
                    put("right_eye", rightEye)
                    put("comparison", JSONArray())
                    put("overall_status", deriveOverallStatus(leftEye, rightEye))
                    put("runtime_info", JSONObject().apply {
                        put("runtime", "Android Local")
                        put("model_version", "aptos2019-efficientnet_b0-baseline-ep17")
                        put("offline_mode", true)
                    })
                    put("disclaimer", "AI-generated research screening result — not a confirmed diagnosis.")
                }
                store.saveScreeningMetadata(screeningId, payload)
                CloudSyncWorker.enqueueWhenConnected(context)
                call.resolve(JSObject.fromJSONObject(payload))
            } catch (e: Exception) {
                call.reject("Android offline AI inference failed: ${e.message}")
            }
        }
    }

    @PluginMethod
    fun generateBilateralPdf(call: PluginCall) {
        val rawJson = call.getString("bilateral_json") ?: return call.reject("Missing bilateral_json")
        val lang = call.getString("language") ?: "en"
        scope.launch {
            try {
                val pdfBytes = BilateralPdfGenerator.generate(context, JSONObject(rawJson), lang)
                val b64 = Base64.encodeToString(pdfBytes, Base64.NO_WRAP)
                call.resolve(JSObject().put("pdf_base64", b64))
            } catch (e: Exception) {
                call.reject("Android offline PDF generation failed: ${e.message}")
            }
        }
    }

    private fun runEye(code: String, label: String, b64: String?, filename: String?): JSONObject {
        if (b64.isNullOrBlank()) {
            return JSONObject().apply {
                put("eye", code)
                put("eye_label", label)
                put("provided", false)
                put("status", "NOT_PROVIDED")
                put("label", "Not Provided")
            }
        }
        return try {
            val bmp = decodeBase64Bitmap(b64)
            val qa = RetinalQualityAssessor.assess(bmp)
            if (qa.optString("status") == "UNSUITABLE" || !qa.optBoolean("processable", true)) {
                return JSONObject().apply {
                    put("eye", code)
                    put("eye_label", label)
                    put("provided", true)
                    put("status", "FAILED")
                    put("filename", filename ?: "${code.lowercase()}.png")
                    put("error", qa.optString("summary_note", "Image unsuitable"))
                    put("quality_assessment", qa)
                }
            }
            val result = classifier.predictSingleEye(bmp, qa)
            JSONObject().apply {
                put("eye", code)
                put("eye_label", label)
                put("provided", true)
                put("status", "COMPLETED")
                put("filename", filename ?: "${code.lowercase()}.png")
                put("result", result)
            }
        } catch (e: Exception) {
            JSONObject().apply {
                put("eye", code)
                put("eye_label", label)
                put("provided", true)
                put("status", "FAILED")
                put("error", e.message ?: "Eye inference failed")
            }
        }
    }

    private fun deriveOverallStatus(left: JSONObject, right: JSONObject): String {
        val eyes = listOf(left, right).filter { it.optBoolean("provided", false) }
        val completed = eyes.filter { it.optString("status") == "COMPLETED" }
        val failed = eyes.filter { it.optString("status") == "FAILED" }
        val hasDr = completed.any {
            it.optJSONObject("result")?.optJSONObject("dr_screening")?.optString("status_code") == "DR_DETECTED"
        }
        val hasUncertain = completed.any {
            it.optJSONObject("result")?.optJSONObject("dr_screening")?.optString("status_code") == "UNCERTAIN"
        }
        return when {
            failed.isNotEmpty() && completed.isNotEmpty() -> "Review Required — Partial Analysis (One Eye Failed)"
            failed.isNotEmpty() -> "Review Required — Image Quality / Analysis Failed"
            hasDr -> "Review Required — DR Suspected"
            hasUncertain -> "Awaiting Clinical Review — Uncertain / Caution"
            eyes.size == 1 -> "Incomplete Bilateral Screening (One Eye Not Provided)"
            else -> "Completed — No DR Detected (Screening Only)"
        }
    }

    private fun decodeBase64Bitmap(b64: String): Bitmap {
        val clean = if (b64.contains(",")) b64.substringAfter(",") else b64
        val bytes = Base64.decode(clean, Base64.DEFAULT)
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            ?: throw IllegalArgumentException("Unable to decode retinal image bytes.")
    }
}
