package ai.netrarakshak.offline.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.netrarakshak.offline.gradcam.EfficientNetGradCam
import ai.netrarakshak.offline.model.ManifestValidationResult
import ai.netrarakshak.offline.model.ModelManifestValidator
import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.util.Collections
import java.util.UUID
import kotlin.math.exp
import kotlin.math.ln

class OnnxRetinalClassifier(private val context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var stage2Session: OrtSession? = null
    private var stage1Session: OrtSession? = null
    private var headWeights: Array<FloatArray>? = null
    private var manifest: ManifestValidationResult? = null
    var loaded: Boolean = false
        private set
    var loadError: String? = null
        private set

    companion object {
        private val DR_CLASS_LABELS = arrayOf(
            "No DR",
            "Mild NPDR",
            "Moderate NPDR",
            "Severe NPDR",
            "Proliferative DR"
        )
    }

    @Synchronized
    fun ensureLoaded(): ManifestValidationResult {
        val current = manifest
        if (loaded && current != null && current.valid) return current

        val check = ModelManifestValidator.validate(context)
        manifest = check
        if (!check.valid) {
            loaded = false
            loadError = "Model manifest invalid: ${check.errors.joinToString("; ")}"
            throw IllegalStateException(loadError)
        }

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setInterOpNumThreads(1)
        }

        val s2Bytes = context.assets.open(check.stage2AssetName).use { it.readBytes() }
        stage2Session = env.createSession(s2Bytes, opts)

        val s1Bytes = context.assets.open(check.stage1AssetName).use { it.readBytes() }
        stage1Session = env.createSession(s1Bytes, opts)

        val headText = context.assets.open(check.headWeightsAssetName).bufferedReader().use { it.readText() }
        val headJson = JSONObject(headText)
        val wArr = headJson.getJSONArray("weights")
        headWeights = Array(wArr.length()) { r ->
            val row = wArr.getJSONArray(r)
            FloatArray(row.length()) { c -> row.getDouble(c).toFloat() }
        }
        loaded = true
        loadError = null
        return check
    }

    fun predictSingleEye(bitmap: Bitmap, qaResult: JSONObject): JSONObject {
        val cfg = ensureLoaded()
        val s2 = stage2Session ?: throw IllegalStateException("Stage-2 session unavailable.")
        val s1 = stage1Session
        val weights = headWeights ?: throw IllegalStateException("Classifier head weights unavailable.")

        val buf2 = Preprocessor.toNormalizedNchwBuffer(bitmap, 224, 224, squareCrop = false)
        val t2 = OnnxTensor.createTensor(env, buf2, longArrayOf(1, 3, 224, 224))
        val logits: FloatArray
        val featuresLast: Array<Array<Array<FloatArray>>>
        t2.use { tensor ->
            s2.run(Collections.singletonMap("input", tensor)).use { outputs ->
                @Suppress("UNCHECKED_CAST")
                val outLogits = outputs.get("logits").get().value as Array<FloatArray>
                logits = outLogits[0]
                @Suppress("UNCHECKED_CAST")
                featuresLast = outputs.get("features_last").get().value as Array<Array<Array<FloatArray>>>
            }
        }

        val probs = softmax(logits, 1.0f)
        val calProbs = softmax(logits, cfg.temperature)
        var predIdx = 0
        for (i in 1 until 5) {
            if (probs[i] > probs[predIdx]) predIdx = i
        }

        var binaryProb = (probs[1] + probs[2] + probs[3] + probs[4]).toDouble()
        if (s1 != null) {
            val buf1 = Preprocessor.toNormalizedNchwBuffer(bitmap, 300, 300, squareCrop = true)
            val t1 = OnnxTensor.createTensor(env, buf1, longArrayOf(1, 3, 300, 300))
            t1.use { tensor ->
                s1.run(Collections.singletonMap("input", tensor)).use { out1 ->
                    @Suppress("UNCHECKED_CAST")
                    val binRaw = out1.get("logit").get().value as Array<FloatArray>
                    val rawLogit = binRaw[0][0].toDouble()
                    binaryProb = 1.0 / (1.0 + exp(-rawLogit))
                }
            }
        }

        val cam = EfficientNetGradCam.generate(bitmap, featuresLast, weights, predIdx, 0.40f)
        val sorted = calProbs.sortedDescending()
        val maxScore = sorted[0]
        val margin = maxScore - sorted[1]
        val entropy = -calProbs.sumOf { p ->
            val cp = p.coerceAtLeast(1e-12f).toDouble()
            cp * ln(cp)
        }
        val normEntropy = (entropy / ln(5.0)).coerceIn(0.0, 1.0)

        val confCategory = when {
            maxScore >= 0.75f && normEntropy <= 0.45 && margin >= 0.40f -> "Higher model confidence"
            maxScore >= 0.50f && normEntropy <= 0.75 -> "Moderate model confidence"
            else -> "Lower model confidence"
        }
        val uncLevel = when {
            confCategory == "Higher model confidence" -> "Low uncertainty"
            confCategory == "Moderate model confidence" -> "Moderate uncertainty"
            else -> "High uncertainty"
        }

        val multiclassDrMass = (probs[1] + probs[2] + probs[3] + probs[4]).toDouble()
        val qaStatus = qaResult.optString("status", "UNKNOWN").uppercase()
        val severeQaRisk = qaStatus == "UNSUITABLE"
        val drCode = when {
            binaryProb >= cfg.drDetectedLowerThreshold -> "DR_DETECTED"
            severeQaRisk || binaryProb >= cfg.noDrUpperThreshold || multiclassDrMass >= cfg.multiclassMassCautionThreshold || predIdx > 0 -> "UNCERTAIN"
            else -> "NO_DR_DETECTED"
        }
        val drStatus = when (drCode) {
            "DR_DETECTED" -> "DR detected"
            "UNCERTAIN" -> "Uncertain – further professional evaluation required"
            else -> "No DR detected"
        }

        val relStatus = when {
            qaStatus == "UNSUITABLE" -> "Insufficient prediction reliability"
            qaStatus == "WARNING" || confCategory != "Higher model confidence" || !cam.camValid -> "Prediction available with caution"
            else -> "Prediction available"
        }
        val relCode = when (relStatus) {
            "Insufficient prediction reliability" -> "INSUFFICIENT"
            "Prediction available with caution" -> "CAUTION"
            else -> "AVAILABLE"
        }

        val scoresArr = JSONArray()
        for (c in 0 until 5) {
            scoresArr.put(JSONObject().apply {
                put("class_id", c)
                put("label", DR_CLASS_LABELS[c])
                put("score", probs[c].toDouble())
                put("percentage", (probs[c] * 10000.0).toInt() / 100.0)
                put("calibrated_score", calProbs[c].toDouble())
                put("calibrated_percentage", (calProbs[c] * 10000.0).toInt() / 100.0)
            })
        }

        return JSONObject().apply {
            put("prediction_id", "NR-AND-${UUID.randomUUID().toString().take(8).uppercase()}")
            put("predicted_class", predIdx)
            put("predicted_label", DR_CLASS_LABELS[predIdx])
            put("confidence", probs[predIdx].toDouble())
            put("confidence_percentage", (probs[predIdx] * 10000.0).toInt() / 100.0)
            put("no_dr_probability", probs[0].toDouble())
            put("no_dr_percentage", (probs[0] * 10000.0).toInt() / 100.0)
            put("quality_assessment", qaResult)
            put("class_scores", scoresArr)
            put("dr_screening", JSONObject().apply {
                put("status", drStatus)
                put("status_code", drCode)
                put("binary_dr_probability", binaryProb)
                put("binary_dr_percentage", (binaryProb * 10000.0).toInt() / 100.0)
                put("multiclass_dr_probability", multiclassDrMass)
                put("multiclass_dr_percentage", (multiclassDrMass * 10000.0).toInt() / 100.0)
            })
            put("confidence_analysis", JSONObject().apply {
                put("confidence_category", confCategory)
                put("uncertainty_level", uncLevel)
                put("max_score", maxScore.toDouble())
                put("top_two_margin", margin.toDouble())
                put("normalized_entropy", normEntropy)
                put("calibration_info", JSONObject().apply {
                    put("calibrated", true)
                    put("temperature", cfg.temperature.toDouble())
                })
            })
            put("reliability_assessment", JSONObject().apply {
                put("status", relStatus)
                put("status_code", relCode)
                put("gradcam_valid", cam.camValid)
            })
            put("explainability", JSONObject().apply {
                put("method", "Grad-CAM")
                put("target_layer", "features[-1]")
                put("target_class", predIdx)
                put("target_label", DR_CLASS_LABELS[predIdx])
                put("cam_valid", cam.camValid)
                put("reason", cam.reason)
                put("visualizations", JSONObject().apply {
                    put("original_image", cam.originalDataUrl)
                    put("heatmap", cam.heatmapDataUrl)
                    put("overlay", cam.overlayDataUrl)
                })
            })
            put("model_info", JSONObject().apply {
                put("architecture", "efficientnet_b0")
                put("model_version", "aptos2019-efficientnet_b0-baseline-ep17")
                put("runtime", "Android Local")
                put("device", "Android CPU (${Build.MODEL})")
                put("manifest_version", cfg.manifestVersion)
            })
            put("disclaimer", "AI-generated research screening result — not a confirmed diagnosis.")
        }
    }

    private fun softmax(logits: FloatArray, temperature: Float): FloatArray {
        val t = if (temperature > 0f) temperature else 1.0f
        val maxL = logits.maxOrNull() ?: 0f
        val exps = FloatArray(logits.size)
        var sum = 0.0f
        for (i in logits.indices) {
            val v = exp(((logits[i] - maxL) / t).toDouble()).toFloat()
            exps[i] = v
            sum += v
        }
        return FloatArray(logits.size) { i -> exps[i] / maxOf(sum, 1e-12f) }
    }
}
