package ai.netrarakshak.offline.model

import android.content.Context
import org.json.JSONObject
import java.security.MessageDigest

data class ManifestValidationResult(
    val valid: Boolean,
    val manifestVersion: String,
    val exportVersion: String,
    val stage2AssetName: String,
    val stage1AssetName: String,
    val headWeightsAssetName: String,
    val temperature: Float,
    val noDrUpperThreshold: Float,
    val drDetectedLowerThreshold: Float,
    val multiclassMassCautionThreshold: Float,
    val errors: List<String>,
    val rawManifest: JSONObject?
)

object ModelManifestValidator {
    private const val MANIFEST_ASSET = "models/offline_model_manifest.json"
    private val EXPECTED_CLASSES = mapOf(
        "0" to "No DR",
        "1" to "Mild NPDR",
        "2" to "Moderate NPDR",
        "3" to "Severe NPDR",
        "4" to "Proliferative DR"
    )

    fun validate(context: Context): ManifestValidationResult {
        val errors = mutableListOf<String>()
        val manifestText = try {
            context.assets.open(MANIFEST_ASSET).bufferedReader(Charsets.UTF_8).use { it.readText() }
        } catch (e: Exception) {
            return ManifestValidationResult(
                valid = false,
                manifestVersion = "unknown",
                exportVersion = "unknown",
                stage2AssetName = "",
                stage1AssetName = "",
                headWeightsAssetName = "",
                temperature = 1.0f,
                noDrUpperThreshold = 0.25f,
                drDetectedLowerThreshold = 0.48f,
                multiclassMassCautionThreshold = 0.60f,
                errors = listOf("Missing $MANIFEST_ASSET: ${e.message}"),
                rawManifest = null
            )
        }

        val json = JSONObject(manifestText)
        val classMap = json.optJSONObject("class_mapping")
        if (classMap == null) {
            errors.add("Manifest missing class_mapping.")
        } else {
            for ((k, expected) in EXPECTED_CLASSES) {
                if (classMap.optString(k) != expected) {
                    errors.add("Class mapping mismatch for index $k.")
                }
            }
        }

        val gradcamSpec = json.optJSONObject("gradcam")
        if (gradcamSpec?.optString("target_layer") != "features[-1]") {
            errors.add("Manifest gradcam.target_layer must be features[-1].")
        }

        val models = json.optJSONObject("models")
        val s2 = models?.optJSONObject("stage2_multiclass")
        val s1 = models?.optJSONObject("stage1_binary")

        val s2Asset = "models/netrarakshak_effb0_stage2.onnx"
        val s1Asset = "models/netrarakshak_effb2_stage1_binary.onnx"
        val headAsset = "models/netrarakshak_effb0_head_weights.json"

        verifyAssetSha(context, s2Asset, s2?.optString("onnx_sha256") ?: "", "Stage-2 ONNX", errors)
        verifyAssetSha(context, headAsset, s2?.optString("head_weights_sha256") ?: "", "Stage-2 Head Weights", errors)
        if (s1 != null) {
            verifyAssetSha(context, s1Asset, s1.optString("onnx_sha256"), "Stage-1 Binary ONNX", errors)
        }

        val cal = json.optJSONObject("calibration")
        val temperature = cal?.optDouble("temperature", 1.0)?.toFloat() ?: 1.0f

        val bin = json.optJSONObject("binary_classification")?.optJSONObject("validated_thresholds")
        val noDrUpper = bin?.optDouble("no_dr_upper", 0.25)?.toFloat() ?: 0.25f
        val drLower = bin?.optDouble("dr_detected_lower", 0.48)?.toFloat() ?: 0.48f
        val m5Caution = bin?.optDouble("multiclass_dr_mass_caution_threshold", 0.60)?.toFloat() ?: 0.60f

        return ManifestValidationResult(
            valid = errors.isEmpty(),
            manifestVersion = json.optString("manifest_version", "1.0.0"),
            exportVersion = json.optString("export_version", "unknown"),
            stage2AssetName = s2Asset,
            stage1AssetName = s1Asset,
            headWeightsAssetName = headAsset,
            temperature = temperature,
            noDrUpperThreshold = noDrUpper,
            drDetectedLowerThreshold = drLower,
            multiclassMassCautionThreshold = m5Caution,
            errors = errors,
            rawManifest = json
        )
    }

    private fun verifyAssetSha(
        context: Context,
        assetPath: String,
        expectedSha: String,
        label: String,
        errors: MutableList<String>
    ) {
        if (expectedSha.isBlank()) {
            errors.add("$label expected SHA-256 missing in manifest.")
            return
        }
        try {
            val digest = MessageDigest.getInstance("SHA-256")
            context.assets.open(assetPath).use { input ->
                val buf = ByteArray(65536)
                var read = input.read(buf)
                while (read > 0) {
                    digest.update(buf, 0, read)
                    read = input.read(buf)
                }
            }
            val actual = digest.digest().joinToString("") { "%02x".format(it) }
            if (!actual.equals(expectedSha, ignoreCase = true)) {
                errors.add("$label SHA-256 mismatch (expected $expectedSha, got $actual).")
            }
        } catch (e: Exception) {
            errors.add("$label unreadable ($assetPath): ${e.message}")
        }
    }
}
